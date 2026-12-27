import asyncio
import json
import logging
import os
import random
import shlex
import time
from collections import deque
from pathlib import Path
from typing import AsyncIterator, List, Union
from uuid import uuid4

from server.base_server import BaseServer
from server.utils.misc import BASE_DIR
from server.utils.message import Message
from server.utils.streaming_connection import StreamReset


logger = logging.getLogger(__name__)

TTS_URI = os.getenv('TTS_URI', 'ws://localhost:12347')
CHAT_AGENT_CWD = os.getenv('CHAT_AGENT_CWD', str(BASE_DIR.parent / 'workspace'))
PI_AGENT_DIR = BASE_DIR / 'pi-agent'
PI_MODELS_TEMPLATE = PI_AGENT_DIR / 'models.template.json'
LLAMACPP_BASE_URL = os.getenv('LLAMACPP_BASE_URL', 'http://localhost:8080/v1')
CHAT_TOOLS = os.getenv('CHAT_TOOLS', 'read-only')
LOCAL_PI_COMMAND = BASE_DIR / 'server' / 'node_modules' / '.bin' / 'pi'

READ_ONLY_TOOLS = 'read,grep,find,ls,set_thinking'
ALL_TOOLS = 'read,write,edit,bash,grep,find,ls,set_thinking'

_THINKING_DELAY = 2.0
_THINKING_PLACEHOLDERS = [
    "Let me think about that...",
    "Let me think...",
    "Give me a moment...",
    "Thinking about this...",
]


def write_pi_models_config(agent_dir: Path = PI_AGENT_DIR) -> str:
    """Write Pi's provider config and return the model ID used by the CLI."""
    template = json.loads(PI_MODELS_TEMPLATE.read_text())
    provider = template['providers']['llamacpp']
    provider['baseUrl'] = LLAMACPP_BASE_URL
    (agent_dir / 'models.json').write_text(json.dumps(template, indent=2) + '\n')
    return provider['models'][0]['id']


def pi_command(model: str, tools: str = CHAT_TOOLS, thinking: str = 'off') -> List[str]:
    executable = str(LOCAL_PI_COMMAND) if LOCAL_PI_COMMAND.exists() else 'pi'
    command = [executable, '--mode', 'rpc', '--provider', 'llamacpp', '--model', model,
               '--thinking', thinking, '--tools', ALL_TOOLS if tools == 'all' else READ_ONLY_TOOLS]
    system_prompt = PI_AGENT_DIR / 'SYSTEM.md'
    if system_prompt.exists():
        command += ['--system-prompt', str(system_prompt)]
    return command


class PiRpcClient:
    def __init__(self, command: List[str], cwd: str, agent_dir: Path = PI_AGENT_DIR):
        self.command = command
        self.cwd = cwd
        self.agent_dir = agent_dir
        self.process: asyncio.subprocess.Process | None = None
        self.stderr_task: asyncio.Task | None = None
        self.stderr_lines: deque[str] = deque(maxlen=50)
        self.lock = asyncio.Lock()

    async def start(self) -> None:
        if self.process is not None and self.process.returncode is None:
            return

        logger.info('Starting Pi RPC process: %s', shlex.join(self.command))
        env = os.environ.copy()
        env['PI_CODING_AGENT_DIR'] = str(self.agent_dir)
        env.setdefault('PI_SKIP_VERSION_CHECK', '1')
        env.setdefault('PI_TELEMETRY', '0')
        try:
            self.process = await asyncio.create_subprocess_exec(
                *self.command,
                cwd=self.cwd,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                'Could not start Pi. Run `npm install` in voice_note/server (requires Node >= 22) '
                'or install @earendil-works/pi-coding-agent globally.'
            ) from exc
        self.stderr_task = asyncio.create_task(self._collect_stderr())

    async def close(self) -> None:
        if self.process is None:
            return

        if self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()

        if self.stderr_task is not None:
            self.stderr_task.cancel()
            try:
                await self.stderr_task
            except asyncio.CancelledError:
                pass

        self.process = None
        self.stderr_task = None

    async def _collect_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        while True:
            line = await self.process.stderr.readline()
            if not line:
                return
            decoded = line.decode('utf-8', errors='replace').rstrip()
            self.stderr_lines.append(decoded)
            logger.info('pi stderr: %s', decoded)

    async def new_session(self) -> None:
        await self._send_command_and_wait({'type': 'new_session'})

    async def abort(self) -> None:
        await self._send_command_and_wait({'type': 'abort'})

    async def prompt(self, message: str) -> AsyncIterator[dict]:
        async with self.lock:
            command_id = await self._send_command({'type': 'prompt', 'message': message})
            prompt_accepted = False
            while True:
                event = await self._read_event()

                if event.get('type') == 'response' and event.get('id') == command_id:
                    if not event.get('success'):
                        raise RuntimeError(event.get('error', 'Pi rejected the prompt.'))
                    prompt_accepted = True
                    continue

                await self._handle_extension_ui_request(event)
                yield event

                if event.get('type') == 'agent_end':
                    if not event.get('willRetry'):
                        return
                    # pi auto-retries transient errors; keep consuming until the final run.
                    continue

                if event.get('type') == 'message_update':
                    assistant_event = event.get('assistantMessageEvent', {})
                    if assistant_event.get('type') == 'error':
                        reason = assistant_event.get('reason', 'error')
                        if not prompt_accepted:
                            raise RuntimeError(f'Pi prompt failed before acceptance: {reason}')

    async def _send_command_and_wait(self, command: dict) -> dict:
        async with self.lock:
            command_id = await self._send_command(command)
            while True:
                event = await self._read_event()
                await self._handle_extension_ui_request(event)
                if event.get('type') == 'response' and event.get('id') == command_id:
                    if not event.get('success'):
                        raise RuntimeError(event.get('error', f"Pi command failed: {command['type']}"))
                    return event

    async def _send_command(self, command: dict) -> str:
        await self.start()
        assert self.process is not None and self.process.stdin is not None

        command_id = str(uuid4())
        command = {'id': command_id, **command}
        self.process.stdin.write((json.dumps(command) + '\n').encode('utf-8'))
        await self.process.stdin.drain()
        return command_id

    async def _read_event(self) -> dict:
        assert self.process is not None and self.process.stdout is not None

        line = await self.process.stdout.readline()
        if not line:
            return_code = await self.process.wait()
            stderr_tail = '\n'.join(self.stderr_lines) if self.stderr_lines else '(no stderr)'
            raise RuntimeError(
                f'Pi RPC process exited with code {return_code}. Stderr:\n{stderr_tail}'
            )

        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            decoded = line.decode('utf-8', errors='replace').rstrip()
            raise RuntimeError(f'Pi RPC emitted invalid JSON: {decoded}') from exc
        logger.debug('pi event: %.300s', json.dumps(event))
        return event

    async def _handle_extension_ui_request(self, event: dict) -> None:
        if event.get('type') != 'extension_ui_request':
            return

        method = event.get('method')
        if method not in {'select', 'confirm', 'input', 'editor'}:
            return

        assert self.process is not None and self.process.stdin is not None
        response = {'type': 'extension_ui_response', 'id': event['id'], 'cancelled': True}
        self.process.stdin.write((json.dumps(response) + '\n').encode('utf-8'))
        await self.process.stdin.drain()


class ChatServer(BaseServer):

    def __init__(self, host: str, port: int, tts_uri: Union[str, None] = None):
        super().__init__('chat', host, port)
        model = write_pi_models_config()
        self.pi = PiRpcClient(pi_command(model), CHAT_AGENT_CWD)
        self.new_session_requested = False
        logger.info('Pi agent: model=%s, cwd=%s', model, CHAT_AGENT_CWD)

        if tts_uri is not None:
            self.connections = {'tts': tts_uri}

    async def _on_client_message(self, msg: Message.DataDict) -> bool:
        if msg.get('action') != 'NEW CONVERSATION':
            return False
        self.new_session_requested = True
        return True

    def _get_cutoff_idx(self, received: List[Message.DataDict]) -> int:
        return int(len(received) > 0)

    async def _run_workload(self, received: List[Message.DataDict]) -> None:
        request_id = received[0]['id']
        # Forward speech even when Pi stops emitting events while it thinks.
        audio = asyncio.create_task(self._forward_tts_messages()) if 'tts' in self.streams else None
        try:
            await self._generate_reply(request_id, received[0]['text'])
            if audio is None:
                await self.streams['client'].send({'status': 'FINISHED', 'text': '', 'id': request_id})
            else:
                await self.streams['tts'].send({'status': 'FINISHED', 'text': '', 'id': request_id})
                await audio
        finally:
            if audio is not None:
                audio.cancel()
                await asyncio.gather(audio, return_exceptions=True)

    async def _generate_reply(self, request_id: str, user_text: str) -> None:
        display_text = user_text[:100] + '...' if len(user_text) > 100 else user_text
        logger.info('[%s] Prompt: %s', request_id[:8], display_text)

        prompt_iter = None
        try:
            if self.new_session_requested:
                await self.pi.new_session()
                self.new_session_requested = False

            prompt_iter = self.pi.prompt(user_text)
            chars = await self._stream_reply(request_id, prompt_iter)
            logger.info('[%s] Complete: %s chars', request_id[:8], chars)
        except asyncio.CancelledError:
            await self._abort_prompt(prompt_iter)
            raise
        except StreamReset:
            await self._abort_prompt(prompt_iter)
            logger.info('[%s] Aborted', request_id[:8])
            raise
        except Exception:
            logger.exception('[%s] Error', request_id[:8])
            try:
                await self._abort_prompt(prompt_iter)
            except Exception:
                pass
            await self._send_text(request_id, 'Sorry, I ran into an error.')

    async def _stream_reply(self, request_id: str, prompt_iter: AsyncIterator[dict]) -> int:
        started = time.monotonic()
        chars = 0
        error_text = None
        placeholder = None
        answered = asyncio.Event()

        async def remind_if_slow():
            try:
                async with asyncio.timeout(_THINKING_DELAY - (time.monotonic() - started)):
                    await answered.wait()
            except TimeoutError:
                if not answered.is_set():
                    await self._send_text(request_id, random.choice(_THINKING_PLACEHOLDERS) + ' ')

        try:
            async for event in prompt_iter:
                text = self._extract_text_delta(event)
                if text:
                    if not chars:
                        logger.info('[%s] First reply text: %.2fs', request_id[:8], time.monotonic() - started)
                        answered.set()
                        if placeholder is not None:
                            await placeholder  # Finish any send already in progress before the answer.
                    await self._send_text(request_id, text)
                    chars += len(text)
                elif (not chars and placeholder is None and event.get('type') == 'message_update'
                      and event.get('assistantMessageEvent', {}).get('type') == 'thinking_start'):
                    placeholder = asyncio.create_task(remind_if_slow())
                elif event.get('type') == 'agent_end':
                    error_text = self._extract_agent_error(event)
                await asyncio.sleep(0)
        finally:
            if placeholder is not None:
                placeholder.cancel()
                await asyncio.gather(placeholder, return_exceptions=True)

        if error_text:
            await self._send_text(request_id, error_text)
        return chars

    async def _abort_prompt(self, prompt_iter: Union[AsyncIterator, None]) -> None:
        """Close the prompt generator before aborting pi.

        The generator holds the RPC lock across its yields. While it is suspended at a yield,
        `pi.abort()` would wait for that lock forever. Closing the generator unwinds it
        (releasing the lock) so the abort can proceed.
        """
        logger.debug('Aborting prompt')
        if prompt_iter is not None:
            try:
                await prompt_iter.aclose()
            except Exception:
                pass
        await self.pi.abort()
        logger.debug('Abort sent and acknowledged')

    @staticmethod
    def _extract_text_delta(event: dict) -> str:
        if event.get('type') != 'message_update':
            return ''

        assistant_event = event.get('assistantMessageEvent', {})
        if assistant_event.get('type') != 'text_delta':
            return ''

        return assistant_event.get('delta', '')

    @staticmethod
    def _extract_agent_error(event: dict) -> Union[str, None]:
        """Return the error text to send the user if the agent run failed."""
        if event.get('willRetry'):
            return None  # A retried run emits another agent_end; only judge the final one.

        for message in reversed(event.get('messages') or []):
            if message.get('role') != 'assistant':
                continue
            if message.get('stopReason') == 'error':
                logger.error('Agent turn failed: %s', message.get('errorMessage', 'unknown error'))
                return 'Sorry, I ran into an error.'
            return None
        return None

    async def _send_text(self, request_id: str, text: str) -> None:
        await self.streams['client'].send({'status': 'GENERATING', 'text': text, 'id': request_id})
        if 'tts' in self.streams:
            await self.streams['tts'].send({'status': 'GENERATING', 'text': text, 'id': request_id})

    async def _forward_tts_messages(self) -> None:
        try:
            while True:
                msg = await self.streams['tts'].get()
                await self.streams['client'].send(msg)
                if msg.get('status') == 'FINISHED':
                    return
        except ConnectionError:
            return  # TTS went away; end the response without its confirmation.


if __name__ == '__main__':
    logging.basicConfig(level=os.getenv('CHAT_LOG_LEVEL', 'INFO'),
                        format='%(asctime)s %(levelname)s [%(name)s] %(message)s', datefmt='%H:%M:%S')
    asyncio.run(ChatServer('0.0.0.0', 12346, TTS_URI).serve_forever())
