import asyncio

import pytest

from server.chat import chat
from server.chat.chat import ChatServer
from server.utils.streaming_connection import StreamReset

POLL_INTERVAL = 0.005
ABORT_TIMEOUT = 2.0


class FakeStream:
    """Mimics StreamingConnection.send semantics without a websocket."""

    def __init__(self, communication_id=None):
        self.communication_id = communication_id
        self.sent = []

    async def send(self, data):
        if self.communication_id is None or data.get('id') == self.communication_id:
            self.sent.append(data)
        else:
            raise StreamReset('Invalid message ID', self.communication_id)


class FakePi:
    """Mimics PiRpcClient: prompt() holds the lock across its yields and abort() needs it."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.abort_called = False

    async def prompt(self, message):
        async with self.lock:
            while True:
                yield {
                    'type': 'message_update',
                    'assistantMessageEvent': {'type': 'text_delta', 'delta': 'hello '},
                }

    async def abort(self):
        async with self.lock:
            self.abort_called = True


def make_server(client_stream, pi=None) -> ChatServer:
    server = ChatServer.__new__(ChatServer)  # Skip __init__ (pi subprocess, config IO).
    server.pi = pi if pi is not None else FakePi()
    server.new_session_requested = False
    server.streams = {'client': client_stream}
    return server


async def test_fast_reply_has_no_thinking_placeholder():
    prompts = []

    async def prompt(message):
        prompts.append(message)
        yield {'type': 'message_update', 'assistantMessageEvent': {'type': 'thinking_start'}}
        yield {'type': 'message_update', 'assistantMessageEvent': {'type': 'text_delta', 'delta': 'Hi!'}}

    client = FakeStream()
    server = make_server(client)
    server.pi.prompt = prompt
    await server._run_workload([{'id': 'req', 'text': 'Hello'}])
    assert prompts == ['Hello']
    assert ''.join(msg['text'] for msg in client.sent) == 'Hi!'


async def test_slow_reply_speaks_once_while_pi_is_silent(monkeypatch):
    monkeypatch.setattr(chat, '_THINKING_DELAY', 0.01)
    monkeypatch.setattr(chat, '_THINKING_PLACEHOLDERS', ['Thinking...'])
    client = FakeStream()
    server = make_server(client)
    audio = asyncio.Queue()
    tts = FakeStream()
    tts.get = audio.get
    server.streams['tts'] = tts

    async def prompt(message):
        thinking = {'type': 'message_update', 'assistantMessageEvent': {'type': 'thinking_start'}}
        yield thinking
        yield thinking
        while not tts.sent:
            await asyncio.sleep(POLL_INTERVAL)
        await audio.put({'id': 'req', 'status': 'GENERATING', 'audio': b'placeholder'})
        while len(client.sent) < 2:
            await asyncio.sleep(POLL_INTERVAL)
        yield {'type': 'message_update', 'assistantMessageEvent': {'type': 'text_delta', 'delta': 'Hi!'}}
        yield thinking
        await audio.put({'id': 'req', 'status': 'FINISHED', 'audio': b''})

    server.pi.prompt = prompt
    await asyncio.wait_for(server._run_workload([{'id': 'req', 'text': 'Hello'}]), ABORT_TIMEOUT)
    assert [m.get('text', m.get('audio')) for m in client.sent] == ['Thinking... ', b'placeholder', 'Hi!', b'']
    assert tts.sent == [
        {'id': 'req', 'status': 'GENERATING', 'text': 'Thinking... '},
        {'id': 'req', 'status': 'GENERATING', 'text': 'Hi!'},
        {'id': 'req', 'status': 'FINISHED', 'text': ''},
    ]


async def test_interruption_cancels_pending_placeholder(monkeypatch):
    monkeypatch.setattr(chat, '_THINKING_DELAY', 0.03)
    client = FakeStream()
    server = make_server(client)
    waiting = asyncio.Event()

    async def prompt(message):
        yield {'type': 'message_update', 'assistantMessageEvent': {'type': 'thinking_start'}}
        waiting.set()
        await asyncio.Future()

    server.pi.prompt = prompt
    task = asyncio.create_task(server._run_workload([{'id': 'req', 'text': 'Hello'}]))
    await asyncio.wait_for(waiting.wait(), ABORT_TIMEOUT)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.05)
    assert not client.sent
    assert server.pi.abort_called


@pytest.mark.asyncio
async def test_stream_reset_in_consumer_body_releases_prompt_lock_and_aborts():
    """Regression: interrupting mid-response used to deadlock the chat server.

    The prompt generator holds the RPC lock while suspended at a yield. A StreamReset raised
    inside the `async for` body must close the generator before aborting pi, otherwise
    `pi.abort()` waits forever for the lock and the server stops answering new requests.
    """
    # The client stream was already reset to the next request, so the first send of the
    # old workload raises StreamReset inside the consumer body.
    server = make_server(FakeStream(communication_id='new-id'))

    with pytest.raises(StreamReset):
        await asyncio.wait_for(
            server._run_workload([{'id': 'old-id', 'text': 'hi'}]), timeout=ABORT_TIMEOUT
        )

    assert server.pi.abort_called


@pytest.mark.asyncio
async def test_cancellation_while_generator_suspended_releases_prompt_lock_and_aborts():
    server = make_server(FakeStream())

    task = asyncio.create_task(server._run_workload([{'id': 'req-1', 'text': 'hi'}]))
    await asyncio.sleep(POLL_INTERVAL * 20)  # A few events processed; generator suspended.
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=ABORT_TIMEOUT)

    assert server.pi.abort_called
