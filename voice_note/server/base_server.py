import asyncio
import logging
from contextlib import suppress
from typing import List

import websockets
from websockets.asyncio.server import ServerConnection, serve

from server.utils.message import Message
from server.utils.streaming_connection import StreamReset, StreamingConnection

logger = logging.getLogger(__name__)

CONNECT_RETRY_MIN = 0.005
CONNECT_RETRY_MAX = 1.0


class BaseServer:
    def __init__(self, name: str, host: str, port: int):
        self.name = name
        self.host = host
        self.port = port
        self.connections = {}  # Connection URIs to other servers.
        self.streams = {}

    async def serve_forever(self) -> None:
        async with serve(self.handle_connection, self.host, self.port):
            await asyncio.Future()

    async def handle_connection(self, client_connection: ServerConnection) -> None:
        logger.info('Connection from %s', client_connection.remote_address)
        # Snapshot the previous handler's streams: a newer handler may have replaced
        # self.streams by the time this teardown runs, and it must not touch those.
        old_streams, self.streams = self.streams, {}
        for stream in old_streams.values():
            await stream.close()

        streams = {}
        for key, uri in self.connections.items():
            streams[key] = await self.setup_connection(key, uri)
        streams['client'] = StreamingConnection(f'{self.name}_client', client_connection)
        self.streams = streams

        tasks = [asyncio.create_task(stream.run(), name=key) for key, stream in streams.items()]
        tasks.append(asyncio.create_task(self._handle_workload(), name='workload'))
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        first_exception = None
        for task in done:
            if task.cancelled():
                continue
            if task.exception() is not None:
                first_exception = task.exception()
                break
        StreamingConnection.cancel_tasks(pending)
        for task in pending:
            try:
                await task
            except asyncio.CancelledError:
                pass
        for stream in streams.values():
            await stream.close()
        if self.streams is streams:
            self.streams = {}
        if first_exception is not None:
            raise first_exception

    async def setup_connection(self, connection_name: str, uri: str) -> StreamingConnection:
        retry_delay = CONNECT_RETRY_MIN
        waiting_logged = False
        while True:
            try:
                connection = await websockets.connect(uri)
                # Downstream servers only echo our ids back; their stale in-flight responses
                # must be dropped, never switch the stream over.
                return StreamingConnection(f'{self.name}_{connection_name}', connection,
                                           eager_switch=False)
            except OSError:
                if not waiting_logged:
                    logger.info('Waiting for %s at %s ...', connection_name, uri)
                    waiting_logged = True
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, CONNECT_RETRY_MAX)

    async def _handle_workload(self) -> None:
        received: List[Message.DataDict] = []
        while True:
            try:
                received.append(await self._recv_next(received))
                cutoff = self._get_cutoff_idx(received)
                if cutoff > 0:
                    await self._reset_downstreams(received[0]['id'])
                    await self._supervise(asyncio.create_task(self._run_workload(received[:cutoff])))
                    received = received[cutoff:]
            except StreamReset as e:
                # A reset raced a running workload or a stale send; make sure all downstream
                # streams know and keep serving.
                await self._reset_downstreams(e.id)
                received = []
            except ConnectionError:
                return

    async def _recv_next(self, received: List[Message.DataDict]) -> Message.DataDict:
        """Waits for the next client message, dropping data of superseded utterances and
        consuming control messages."""
        while True:
            msg = await self.streams['client'].get()
            if received and msg.get('id') != received[0].get('id'):
                received.clear()
            if await self._on_client_message(msg):
                continue
            return msg

    async def _supervise(self, workload: asyncio.Task) -> None:
        """Runs the workload task and cancels it promptly when the client stream is reset.

        The reset event is captured synchronously before the first await, so a reset arriving
        while the workload starts cannot be missed.
        """
        reset_event = self.streams['client'].reset_event
        reset_waiter = asyncio.create_task(reset_event.wait())
        try:
            done, _ = await asyncio.wait({workload, reset_waiter}, return_when=asyncio.FIRST_COMPLETED)
            if workload not in done:
                logger.debug('Cancelling workload: client stream was reset')
                workload.cancel()
                # Let the workload finish its cleanup before the next one starts (e.g. release
                # the pi RPC lock).
                with suppress(asyncio.CancelledError):
                    await workload
                raise StreamReset('Workload was cancelled by a stream reset',
                                  self.streams['client'].communication_id)
            workload.result()
        finally:
            reset_waiter.cancel()
            if not workload.done():
                workload.cancel()

    async def _reset_downstreams(self, id_: str) -> None:
        for key, stream in self.streams.items():
            if key == 'client':
                continue
            try:
                await stream.reset(id_)
            except ConnectionError:
                pass  # Downstream is gone; nothing to reset.

    async def _on_client_message(self, msg: Message.DataDict) -> bool:
        """Handles control messages; returns True if the message must not enter the utterance buffer."""
        return False

    def _get_cutoff_idx(self, received: List[Message.DataDict]) -> int:
        """ Return the index of the last element that should be included in the workload.
        """
        return len(received)

    async def _run_workload(self, received: List[Message.DataDict]) -> None:
        raise NotImplementedError
