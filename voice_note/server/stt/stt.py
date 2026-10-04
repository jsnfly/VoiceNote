import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any, List, Optional, Union

import torch
from transformers import StoppingCriteria, StoppingCriteriaList, WhisperForConditionalGeneration, WhisperProcessor

from server.base_server import BaseServer
from server.utils.audio import AudioConfig, PA_INT16
from server.utils.conversation import Conversation
from server.utils.message import Message
from server.utils.misc import BASE_DIR
from server.utils.sample import Sample
from websockets.asyncio.server import ServerConnection

logger = logging.getLogger(__name__)

MODEL_DIR = BASE_DIR / 'models/whisper-large-v3-turbo'

DEVICE, DTYPE = ('cuda:0', torch.float16) if torch.cuda.is_available() else ('cpu', torch.float32)

CHAT_URI = os.getenv('CHAT_URI', 'ws://localhost:12346')


class CancelledGenerationCriteria(StoppingCriteria):
    """Stops the whisper generation loop when the workload the transcription belongs to is cancelled."""

    def __init__(self, cancel_event: threading.Event):
        self.cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.cancel_event.is_set()


class ThreadExecutor:
    """Runs a blocking function in a thread. If the awaiting task is cancelled, `cancel_event`
    is set, so the blocking code can exit early."""

    def __init__(self):
        self.cancel_event = threading.Event()

    async def run(self, *fn_args) -> Any:
        self.cancel_event.clear()
        try:
            result = await asyncio.to_thread(self.blocking_fn, *fn_args)
            return result
        except asyncio.CancelledError:
            self.cancel_event.set()
            raise

    def blocking_fn(self) -> Any:
        raise NotImplementedError


class Transcription(ThreadExecutor):
    def __init__(self):
        super().__init__()
        self.processor = WhisperProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR, local_files_only=True, dtype=DTYPE)
        self.model.to(DEVICE)

    def blocking_fn(self, sample: Sample) -> str:
        sample.transcribe(self.model, self.processor, StoppingCriteriaList([CancelledGenerationCriteria(
            self.cancel_event)]))
        return sample.result

    def warmup(self) -> None:
        """Runs a short dummy transcription to prime CUDA kernels and first-call paths."""
        if DEVICE == 'cpu':
            return
        logger.info('Warming up STT...')
        sample = Sample([b'\x00\x00' * 16_000], AudioConfig(PA_INT16, 1, 16_000))
        self.blocking_fn(sample)
        logger.info('STT warmup complete.')


class STTServer(BaseServer):
    def __init__(self, host: str, port: int, chat_uri: Optional[str] = None):
        super().__init__('stt', host, port)
        self.transcription = Transcription()
        self.conversation: Optional[Conversation] = None

        if chat_uri is not None:
            self.connections = {'chat': chat_uri}

    def _new_conversation(self) -> None:
        self.conversation = Conversation()

    async def handle_connection(self, client_connection: ServerConnection) -> None:
        if self.conversation is None:
            # Do not start a new conversation for each new connection.
            self._new_conversation()
        await super().handle_connection(client_connection)

    async def _on_client_message(self, msg: Message.DataDict) -> bool:
        action = msg.get('action')
        if action not in ('DELETE CONVERSATION', 'NEW CONVERSATION'):
            return False

        if action == 'DELETE CONVERSATION':
            self.delete_entry(msg['save_path'])
        self._new_conversation()

        if 'chat' in self.streams:
            msg = {**msg, 'action': 'NEW CONVERSATION'}
            await self.streams['chat'].reset(msg['id'])
            await self.streams['chat'].send(msg)
        return True

    def _get_cutoff_idx(self, received: List[Message.DataDict]) -> int:
        return next((idx for idx, msg in enumerate(received) if msg['status'] == 'FINISHED'), -1) + 1

    async def _run_workload(self, messages: List[Message.DataDict]) -> None:
        assert messages[0]['status'] == 'INITIALIZING'

        audio_config = AudioConfig(**messages[0]['audio_config'])
        sample = Sample(fragments=[msg.get('audio', b'') for msg in messages], audio_config=audio_config)

        transcription = await self.transcription.run(sample)

        self.conversation.add_turn(
            user_text=transcription,
            user_audio_bytes=sample.get_audio_bytes(),
            user_audio_config=audio_config,
        )

        await self.get_chat_response({'text': transcription, 'id': messages[0]['id']})

    @staticmethod
    def delete_entry(save_path: str) -> None:
        save_path = Path(save_path)
        if not save_path.exists():
            return

        for file in save_path.iterdir():
            file.unlink()
        save_path.rmdir()
        logger.info('Deleted %s.', save_path)

    async def get_chat_response(self, transcription_result: Message.DataDict) -> None:
        await self.streams['chat'].send(transcription_result)

        assistant_audio_config = None
        try:
            while True:
                msg = await self.streams['chat'].get()
                await self.streams['client'].send(msg | {'save_path': self.conversation.get_save_path()})

                if 'config' in msg and assistant_audio_config is None:
                    assistant_audio_config = AudioConfig(**msg['config'])

                self.conversation.update_assistant_response(
                    text_chunk=msg.get('text', ''),
                    audio_chunk=msg.get('audio', b''),
                )

                if msg.get('status') == 'FINISHED':
                    return
        finally:
            self.conversation.finalize_assistant_audio(assistant_audio_config)


async def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s [%(name)s] %(message)s',
                        datefmt='%H:%M:%S')
    server = STTServer('0.0.0.0', 12345, CHAT_URI)
    server.transcription.warmup()
    await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main())
