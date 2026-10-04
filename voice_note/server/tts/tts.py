import asyncio
import logging
from pathlib import Path
from typing import Optional
import torch
import typing as tp

from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import ConditionAttributes, Entry, LMGen, TTSModel

from server.base_server import BaseServer
from server.utils.misc import BASE_DIR
from server.utils.streaming_connection import StreamReset

logger = logging.getLogger(__name__)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cuda':
    torch.backends.cudnn.benchmark = True
MODEL_DIR = BASE_DIR / 'models/tts-1.6b-en_fr'
VOICE_PATH = BASE_DIR / 'models/tts-voices/expresso/ex01-ex02_fast_001_channel2_73s.wav.1e68beda@240.safetensors'


class AsyncTTSGenerator:
    """
    A class to handle TTS generation asynchronously.

    It manages the model state and runs the generation loop in a background task,
    allowing for streaming of text input and audio output.
    """

    def __init__(self, tts_model: TTSModel, condition_attributes: ConditionAttributes):
        self.tts_model = tts_model
        self.condition_attributes = condition_attributes
        self.device = tts_model.lm.device

        # Condition tensors are constant for a fixed voice; compute once and reuse.
        assert tts_model.lm.condition_provider is not None
        prepared = tts_model.lm.condition_provider.prepare([condition_attributes])
        self.condition_tensors = tts_model.lm.condition_provider(prepared)

        # Queues for communication with the generation loop
        self.text_queue: asyncio.Queue[tp.Optional[Entry]] = asyncio.Queue()
        self.audio_queue: asyncio.Queue[tp.Optional[torch.Tensor]] = asyncio.Queue()

        # State for the generation loop
        self.lm_gen: tp.Optional[LMGen] = None
        self.state: tp.Optional[tp.Any] = None
        self.offset = 0
        self.generation_task: tp.Optional[asyncio.Task] = None
        self.finished = False
        self.first_chunk_processed = False
        # Step at which the text supply ran out (None while text is pending). Used to keep
        # stepping past text exhaustion long enough to flush the delayed audio stream.
        self.text_starved_step: tp.Optional[int] = None

    @property
    def _flush_frames(self) -> int:
        """Frames to step past the last text token for the delayed audio stream to fully flush."""
        return self.tts_model.delay_steps + self.tts_model.final_padding

    def _on_text_hook(self, text_tokens: torch.Tensor):
        """Hook to inject our text tokens into the generation process."""
        predicted_token = text_tokens.item()
        assert self.state is not None

        # If we are out of entries but more text might be coming,
        # prevent the model from ending the generation prematurely.
        if not self.state.entries and not self.state.queued and not self.finished:
            if predicted_token == self.tts_model.machine.token_ids.new_word:
                predicted_token = self.tts_model.machine.token_ids.pad

        output_token, consumed_new_word = self.tts_model.machine.process(self.offset, self.state, predicted_token)
        if consumed_new_word:
            word, step = self.state.transcript[-1]
            logger.debug("Step %s: Model consumed word -> '%s'", step, word)
        text_tokens[0] = output_token

    def _on_audio_hook(self, audio_tokens: torch.Tensor):
        """Hook to handle initial audio delay."""
        lm = self.tts_model.lm
        machine = self.tts_model.machine
        audio_offset = lm.audio_offset
        delays = lm.delays
        for q in range(audio_tokens.shape[1]):
            delay = delays[q + audio_offset]
            if self.offset < delay + self.tts_model.delay_steps:
                audio_tokens[:, q] = machine.token_ids.zero

    def _create_lm_gen(self) -> LMGen:
        """Creates and configures the LMGen instance."""
        return LMGen(
            self.tts_model.lm,
            temp=self.tts_model.temp,
            temp_text=self.tts_model.temp,
            cfg_coef=self.tts_model.cfg_coef,
            condition_tensors=self.condition_tensors,
            on_text_hook=self._on_text_hook,
            on_audio_hook=self._on_audio_hook,
        )

    async def _generation_loop(self):
        """The main background task for generating audio."""
        self.lm_gen = self._create_lm_gen()
        self.state = self.tts_model.machine.new_state([])
        self.offset = 0
        mimi = self.tts_model.mimi
        lm = self.tts_model.lm
        machine = self.tts_model.machine
        input_tokens = torch.full((1, lm.n_q - lm.dep_q, 1), machine.token_ids.zero, dtype=torch.long,
                                  device=self.device)

        try:
            with self.lm_gen.streaming(batch_size=1), mimi.streaming(batch_size=1):
                while True:
                    no_pending_text = (
                        self.text_queue.empty()
                        and not self.state.entries
                        and not self.state.queued
                    )
                    if no_pending_text:
                        if self.text_starved_step is None:
                            self.text_starved_step = self.offset
                        # Audio lags text by `_flush_frames`. Keep stepping past the text-exhaustion
                        # point until everything already spoken has been flushed (the text hook pads
                        # the model with silence in the meantime); only then idle while waiting for
                        # more text.
                        flushed = self.offset >= self.text_starved_step + self._flush_frames
                        if flushed and not self.finished:
                            await asyncio.sleep(0.005)
                            continue
                    else:
                        self.text_starved_step = None

                    # Check for new text entries to add to the state machine
                    added_text = False
                    while not self.text_queue.empty():
                        entry = self.text_queue.get_nowait()
                        if entry is None:
                            # Sentinel from finish(); self.finished is the source of truth.
                            continue
                        self.state.entries.append(entry)
                        added_text = True

                    if added_text and not self.finished:
                        # A mid-response text gap can make the machine set `end_step` prematurely
                        # (it forces a new word after max_padding silent frames). New text revokes
                        # that marker, so it can only stand for the actual end of the response.
                        self.state.end_step = None

                    # Check for termination conditions
                    if (self.finished
                            and not self.state.entries
                            and not self.state.queued
                            and self.state.end_step is not None
                            and self.offset >= self.state.end_step + self._flush_frames):
                        break

                    # Generate one step
                    with torch.inference_mode():
                        input_tokens.fill_(machine.token_ids.zero)
                        frame = self.lm_gen.step(input_tokens)

                        if frame is not None:
                            audio_codes = frame[:, 1:, :]
                            if (audio_codes < 0).any():
                                pcm = torch.zeros(mimi.frame_size, device=self.device)
                            else:
                                pcm = mimi.decode(audio_codes)
                                pcm = torch.clip(pcm.squeeze(0).squeeze(0), -1, 1)
                            await self.audio_queue.put(pcm)

                    self.offset += 1
                    await asyncio.sleep(0)  # Yield control without adding latency
        except asyncio.CancelledError:
            logger.debug('Generation loop cancelled.')
        finally:
            await self.audio_queue.put(None)  # Sentinel to signal end of audio

    async def start(self):
        """Starts the generation background task."""
        if self.generation_task and not self.generation_task.done():
            return
        self.generation_task = asyncio.create_task(self._generation_loop())

    async def add_text(self, text: str):
        """Adds a piece of text to be synthesized."""
        logger.debug("Streaming in text: '%s'", text)
        entries = self.tts_model.prepare_script([text], padding_between=1)

        if not self.first_chunk_processed:
            if entries:
                self.first_chunk_processed = True
        else:
            # This is a subsequent chunk, remove the speaker token that was added by prepare_script.
            if entries and entries[0].tokens:
                token_ids = self.tts_model.machine.token_ids
                if entries[0].tokens[0] in [token_ids.main, token_ids.other]:
                    entries[0].tokens.pop(0)

        for entry in entries:
            await self.text_queue.put(entry)

    async def finish(self):
        """Signals that no more text will be added."""
        self.finished = True
        await self.text_queue.put(None)

    async def get_audio_chunk(self) -> tp.Optional[torch.Tensor]:
        """Retrieves the next available chunk of audio (None signals the end of the stream)."""
        return await self.audio_queue.get()

    async def restart(self):
        """Stops the current generation and resets the state for a new one."""
        logger.debug('Restarting generator...')
        if self.generation_task:
            self.generation_task.cancel()
            try:
                await self.generation_task
            except asyncio.CancelledError:
                pass
            self.generation_task = None

        # Clear queues
        self.audio_queue = asyncio.Queue()
        self.text_queue = asyncio.Queue()
        self.finished = False
        self.first_chunk_processed = False
        self.text_starved_step = None
        await self.start()


class TTSServer(BaseServer):
    def __init__(self, host: str, port: int):
        super().__init__('tts', host, port)
        checkpoint_info = CheckpointInfo.from_hf_repo(
            'DUMMY_REPO',  # Repo name is not used when all paths are local
            moshi_weights=MODEL_DIR / 'dsm_tts_1e68beda@240.safetensors',
            mimi_weights=MODEL_DIR / 'tokenizer-e351c8d8-checkpoint125.safetensors',
            tokenizer=MODEL_DIR / 'tokenizer_spm_8k_en_fr_audio.model',
            config_path=MODEL_DIR / 'config.json',
        )
        tts_model = TTSModel.from_checkpoint_info(checkpoint_info, n_q=32, temp=0.6, device=DEVICE)
        condition_attributes = tts_model.make_condition_attributes([VOICE_PATH], cfg_coef=2.0)
        self.generator = AsyncTTSGenerator(tts_model, condition_attributes)

        self.audio_config = {
            'format': 1,  # pyaudio.PA_FLOAT32; see server.utils.audio
            'channels': 1,
            'rate': tts_model.mimi.sample_rate
        }

    async def warmup(self) -> None:
        """Runs a short dummy generation to prime CUDA kernels and first-call paths."""
        logger.info('Warming up TTS...')
        await self.generator.start()
        await self.generator.add_text('Warmup.')
        await self.generator.finish()
        while await self.generator.get_audio_chunk() is not None:
            pass
        await self.generator.restart()
        logger.info('TTS warmup complete.')

    async def _handle_workload(self) -> None:
        """Serves one client connection: feeds text into the generator and streams audio out.

        Three things can happen at any time: a text message arrives, the generator produced a
        chunk of audio, or the stream was reset (client interrupted). Each is awaited as a task
        and respawned after being handled.
        """
        await self.generator.start()
        text_task: Optional[asyncio.Task] = None
        audio_task: Optional[asyncio.Task] = None
        reset_waiter: Optional[asyncio.Task] = None
        try:
            request_id = None
            finished = False
            text_buffer = ''

            text_task = asyncio.create_task(self.streams['client'].get())
            audio_task = asyncio.create_task(self.generator.get_audio_chunk())
            reset_waiter = asyncio.create_task(self.streams['client'].reset_event.wait())

            while True:
                try:
                    done, _ = await asyncio.wait({text_task, audio_task, reset_waiter},
                                                 return_when=asyncio.FIRST_COMPLETED)
                    if reset_waiter in done:
                        # The client interrupted: handled by the unified reset dance below.
                        raise StreamReset('Client stream was reset', None)

                    if audio_task in done:
                        chunk = audio_task.result()
                        if request_id is not None:
                            if chunk is None:
                                if finished:
                                    await self.streams['client'].send({'audio': b'', 'status': 'FINISHED',
                                                                       'id': request_id, 'config': self.audio_config})
                                await self.generator.restart()
                                request_id = None
                                finished = False
                            else:
                                await self.streams['client'].send({'audio': chunk.cpu().numpy().tobytes(),
                                                                   'status': 'GENERATING', 'id': request_id,
                                                                   'config': self.audio_config})
                        audio_task = asyncio.create_task(self.generator.get_audio_chunk())

                    if text_task in done:
                        msg = text_task.result()  # ConnectionError propagates and ends the workload.
                        if request_id != msg['id']:
                            # A reset does not necessarily reach us via a failed send (e.g. when
                            # the generator was idle). Restart on every id change, so text of a
                            # new request cannot leak into stale generation state.
                            # Cancel the audio pump first: the restart makes the cancelled
                            # generation task emit its end-of-stream sentinel into the old queue,
                            # and a pump waiting on that queue must not mistake it for the real
                            # end of the stream.
                            audio_task.cancel()
                            if audio_task.done() and not audio_task.cancelled():
                                audio_task.exception()
                            await self.generator.restart()
                            audio_task = asyncio.create_task(self.generator.get_audio_chunk())
                            request_id = msg['id']
                            finished = False
                            text_buffer = ''

                        text_buffer += msg.get('text', '')
                        if msg['status'] == 'FINISHED':
                            finished = True
                        if text_buffer and (len(text_buffer.split()) >= 2 or finished):
                            # Only add whole words or the end of the text.
                            await self.generator.add_text(text_buffer)
                            text_buffer = ''
                        if finished and not self.generator.finished:
                            # finish() queues a sentinel; calling it repeatedly would pile them up.
                            await self.generator.finish()
                        text_task = asyncio.create_task(self.streams['client'].get())
                except StreamReset:
                    # Unified reset dance: reached via the reset event or via a stale send that
                    # raced it. Drop everything in flight and start fresh; keep serving.
                    text_task.cancel()
                    audio_task.cancel()
                    reset_waiter.cancel()
                    # Consume outcomes of tasks that finished before the reset, so finished
                    # tasks never carry unretrieved exceptions. Their results are always stale
                    # (the pump only queues id-valid messages), so they are dropped.
                    for task in (text_task, audio_task):
                        if task.done() and not task.cancelled():
                            task.exception()
                    await self.generator.restart()
                    request_id = None
                    finished = False
                    text_buffer = ''
                    text_task = asyncio.create_task(self.streams['client'].get())
                    audio_task = asyncio.create_task(self.generator.get_audio_chunk())
                    reset_waiter = asyncio.create_task(self.streams['client'].reset_event.wait())
        except ConnectionError:
            return
        finally:
            pending = [task for task in (text_task, audio_task, reset_waiter) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


async def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s [%(name)s] %(message)s',
                        datefmt='%H:%M:%S')
    server = TTSServer('0.0.0.0', 12347)
    await server.warmup()
    await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main())
