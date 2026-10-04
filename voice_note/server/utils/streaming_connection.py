import asyncio
import logging
import os
from datetime import datetime
from hashlib import md5
from typing import List, Optional, Union
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from server.utils.message import Message
from server.utils.misc import BASE_DIR

LOG_DIR = BASE_DIR / 'logs'

_CLOSED = object()  # Sentinel: connection is gone.
_RESET = object()   # Sentinel: stream was reset while a consumer waited for a message.


def _hash(message: str) -> str:
    return md5(message.encode()).hexdigest()


class StreamReset(Exception):
    def __init__(self, message: str, id_: Optional[str]):
        super().__init__(message)
        self.id = id_


class StreamingConnection:
    """Bidirectional, id-validated message stream over a websocket.

    All state is touched from the event loop thread only, except `send_threadsafe`, which the
    client uses from PyAudio's callback thread.

    Invariants:
    - `communication_id` is written by `reset()` only. Messages carrying any other id are
      rejected (send raises `StreamReset`), never queued. On receive, a foreign id means
      either a new peer-initiated utterance (eager switch-over, for streams that receive
      them) or a stale in-flight response (dropped, for pure response streams).
    - `reset()` with the current id is a no-op. This makes RESET messages idempotent, so
      redundant propagation is always harmless.
    - Every reset fires `reset_event` exactly once (the event of the reset that is about to
      happen, i.e. the one a workload supervisor can wait on) and installs a fresh unset event.
    - A consumer blocked in `get()` is always woken by a reset or close (via sentinels), so no
      consumer can hang.
    """

    def __init__(self, name: str, connection: Union[ClientConnection, ServerConnection],
                 eager_switch: bool = True):
        self._setup_logger(name)
        self.connection = connection
        self.eager_switch = eager_switch
        self.received_q: asyncio.Queue = asyncio.Queue()
        self.closed = False
        self.communication_id: Optional[str] = None
        # Fires on the next reset; a fresh unset event is installed by every reset.
        self.reset_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._loop = asyncio.get_running_loop()

    async def run(self) -> None:
        """Pumps inbound messages into the receive queue until the connection closes."""
        try:
            while True:
                await self._recv_to_queue()
        except (ConnectionClosedOK, ConnectionClosedError):
            pass
        finally:
            self.closed = True
            self.received_q.put_nowait(_CLOSED)

    async def _recv_to_queue(self) -> None:
        msg = Message.from_data_string(await self.connection.recv())
        self.logger.debug('Received message %s with status %s', _hash(msg.encode()), msg.data.get('status'))

        if msg.data.get('status') == 'RESET':
            await self.reset(msg['id'], propagate=False)
        elif self._is_valid_msg(msg.data.get('id')):
            self.received_q.put_nowait(msg.data)
        elif self.eager_switch:
            # First message of a superseded utterance, without an explicit RESET: switch over
            # eagerly, so stale data cannot accumulate anywhere.
            self.logger.debug('Switching stream to new id %s', msg.data['id'])
            await self.reset(msg.data['id'], propagate=False)
            self.received_q.put_nowait(msg.data)
        else:
            # Stale in-flight response of a superseded utterance; drop it.
            self.logger.debug('Dropping stale message with id %s', msg.data.get('id'))

    async def send(self, data: Message.DataDict) -> None:
        if self.closed:
            raise ConnectionError

        if not self._is_valid_msg(data.get('id')):
            self.logger.debug('Rejecting send with id %s (current id: %s)', data.get('id'), self.communication_id)
            raise StreamReset('Invalid message ID', self.communication_id)

        async with self._send_lock:
            encoded = Message(data).encode()
            await self.connection.send(encoded)
            self.logger.debug('Sent message %s with status %s', _hash(encoded), data.get('status'))

    def send_threadsafe(self, data: Message.DataDict) -> None:
        """Fire-and-forget send for use from non-asyncio threads (client audio callback)."""
        future = asyncio.run_coroutine_threadsafe(self.send(data), self._loop)
        future.add_done_callback(lambda f: f.exception() and self.logger.warning('Threadsafe send failed: %s', f.exception()))

    async def get(self) -> Message.DataDict:
        """Waits for and returns the next inbound message.

        Raises ConnectionError if the connection is closed and StreamReset if the stream was
        reset while waiting.
        """
        item = await self.received_q.get()
        if item is _CLOSED:
            self.logger.debug('get() woke: connection closed')
            raise ConnectionError
        if item is _RESET:
            self.logger.debug('get() woke: stream was reset while waiting')
            raise StreamReset('Stream was reset while waiting for a message', self.communication_id)
        return item

    def drain(self) -> List[Message.DataDict]:
        """Returns all immediately available inbound messages (non-blocking).

        Leaves sentinels in the queue, so a subsequent `get()` still raises for closed/reset.
        """
        if self.closed:
            raise ConnectionError

        items = []
        while True:
            try:
                item = self.received_q.get_nowait()
            except asyncio.QueueEmpty:
                return items
            if item is _CLOSED or item is _RESET:
                self.received_q.put_nowait(item)
                return items
            items.append(item)

    async def close(self) -> None:
        await self.connection.close()

    async def reset(self, id_: Optional[str], propagate: bool = True) -> None:
        """Switches the stream to a new communication id and (optionally) sends RESET to the peer."""
        if id_ == self.communication_id:
            return

        self.logger.debug('Resetting stream from %s to %s (propagate=%s)',
                          self.communication_id, id_, propagate)
        self.communication_id = id_
        old_q, self.received_q = self.received_q, asyncio.Queue()
        old_q.put_nowait(_RESET)      # Wake a consumer blocked on the old queue, if any.
        self.reset_event.set()        # Wake a workload supervisor, if any.
        self.reset_event = asyncio.Event()

        if propagate:
            await self.send({'id': id_, 'status': 'RESET'})

    def _is_valid_msg(self, id_: Optional[str]) -> bool:
        return (self.communication_id is None) or (id_ == self.communication_id)

    @staticmethod
    def cancel_tasks(tasks: List[asyncio.Task]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()

    def _setup_logger(self, name):
        self.logger = logging.getLogger(name)

        if not os.getenv('DEBUG'):
            self.logger.setLevel(logging.WARNING)
            return

        self.logger.setLevel(logging.DEBUG)
        if self.logger.handlers:
            return

        LOG_DIR.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(f"{LOG_DIR}/{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        formatter = logging.Formatter('%(asctime)s,%(msecs)03d - %(levelname)s - %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
