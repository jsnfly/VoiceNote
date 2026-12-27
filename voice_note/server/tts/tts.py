import asyncio
import logging
from typing import Optional

import torch
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import ConditionAttributes, LMGen, State, TTSModel, script_to_entries

from server.base_server import BaseServer
from server.utils.misc import BASE_DIR
from server.utils.streaming_connection import StreamReset

logger = logging.getLogger(__name__)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cuda':
    torch.backends.cudnn.benchmark = True
MODEL_DIR = BASE_DIR / 'models/tts-1.6b-en_fr'
VOICE_PATH = BASE_DIR / 'models/tts-voices/expresso/ex01-ex02_fast_001_channel2_73s.wav.1e68beda@240.safetensors'


def _ends_segment(word: str, seconds: float) -> bool:
    """Prefer a sentence ending, then a clause, then any complete word."""
    word = word.rstrip('"”’\'»)]}')
    return (
        (seconds >= 18 and word.endswith(('.', '!', '?', '…')))
        or (seconds >= 23 and word.endswith((',', ';', ':', '—')))
        or seconds >= 27
    )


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
        self.text_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        self.partial_word = ''
        self.audio_queue: asyncio.Queue[Optional[torch.Tensor]] = asyncio.Queue()

        # State for the generation loop
        self.state: Optional[State] = None
        self.offset = 0
        self.generation_task: Optional[asyncio.Task] = None
        self.segment_closed = False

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
        if not self.state.entries and not self.state.queued and not self.segment_closed:
            if predicted_token == self.tts_model.machine.token_ids.new_word:
                predicted_token = self.tts_model.machine.token_ids.pad

        output_token, consumed_new_word = self.tts_model.machine.process(self.offset, self.state, predicted_token)
        if consumed_new_word and self.state.transcript:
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
        """One response can span several independent model streams."""
        try:
            while (word := await self.text_queue.get()) is not None:
                if await self._generate_segment(word):
                    break
        except asyncio.CancelledError:
            logger.debug('Generation loop cancelled.')
        finally:
            await self.audio_queue.put(None)  # Only the response has an end-of-audio sentinel.

    async def _generate_segment(self, first_word: str) -> bool:
        """Flush this segment's delayed audio. Return True if we consumed the end of the response."""
        lm_gen = self._create_lm_gen()
        self.offset = 0
        self.segment_closed = False
        end_of_response = False
        mimi = self.tts_model.mimi
        lm = self.tts_model.lm
        machine = self.tts_model.machine
        self.state = machine.new_state(self.tts_model.prepare_script([first_word], padding_between=1))
        input_tokens = torch.full((1, lm.n_q - lm.dep_q, 1), machine.token_ids.zero, dtype=torch.long,
                                  device=self.device)

        with lm_gen.streaming(batch_size=1), mimi.streaming(batch_size=1):
            while True:
                flushed = (self.state.end_step is not None
                           and self.offset >= self.state.end_step + self._flush_frames)
                # Only commit the next word and the model's required lookahead. Even if
                # the whole reply is queued, the split follows actual generation time.
                while not self.segment_closed and len(self.state.entries) <= machine.second_stream_ahead:
                    if self.text_queue.empty() and not flushed:
                        break  # Keep generating until the delayed audio has caught up.
                    word = await self.text_queue.get()
                    if word is None:
                        end_of_response = True
                        self.segment_closed = True
                        break

                    # Only the first word of each segment gets the speaker prefix and its padding.
                    self.state.entries.extend(script_to_entries(
                        self.tts_model.tokenizer, machine.token_ids, mimi.frame_rate, [word],
                        multi_speaker=False, padding_between=1))
                    self.state.end_step = None  # Revoke any tentative end caused by a text gap.
                    flushed = False
                    self.segment_closed = _ends_segment(word, self.offset / mimi.frame_rate)

                if flushed:
                    return end_of_response

                with torch.inference_mode():
                    frame = lm_gen.step(input_tokens)
                    if frame is not None:
                        audio_codes = frame[:, 1:, :]
                        # Negative codes are delay placeholders. Only send decoded audio.
                        if not (audio_codes < 0).any():
                            pcm = mimi.decode(audio_codes)
                            self.audio_queue.put_nowait(torch.clip(pcm.squeeze(0).squeeze(0), -1, 1))

                self.offset += 1
                await asyncio.sleep(0)  # Yield control without adding latency

    async def start(self):
        """Starts the generation background task."""
        if self.generation_task and not self.generation_task.done():
            return
        self.generation_task = asyncio.create_task(self._generation_loop())

    async def add_text(self, text: str):
        """Hold the last word until whitespace confirms that it is complete."""
        text = self.partial_word + text
        words = text.split()
        self.partial_word = words.pop() if text and not text[-1].isspace() else ''
        for word in words:
            await self.text_queue.put(word)

    async def finish(self):
        """Signals that no more text will be added."""
        await self.add_text(' ')
        await self.text_queue.put(None)

    async def get_audio_chunk(self) -> Optional[torch.Tensor]:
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
        self.partial_word = ''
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

                        if not finished:
                            await self.generator.add_text(msg.get('text', ''))
                            if msg['status'] == 'FINISHED':
                                finished = True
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
