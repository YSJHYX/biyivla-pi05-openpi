"""Real loopback WebSocket regressions; no model weights or robot SDK needed."""

# ruff: noqa: SLF001

import asyncio
from contextlib import asynccontextmanager
from contextlib import suppress
import threading
import time
from urllib.request import urlopen

import numpy as np
from openpi_client import msgpack_numpy
import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.sync.client import connect

from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.serving.websocket_policy_server import _health_check


@asynccontextmanager
async def policy_server(policy):
    instance = WebsocketPolicyServer(policy, metadata={"action_horizon": 50})
    try:
        async with serve(
            instance._handler,
            "127.0.0.1",
            0,
            compression=None,
            max_size=None,
            process_request=_health_check,
            ping_interval=0.05,
            ping_timeout=0.2,
        ) as server:
            yield server.sockets[0].getsockname()[1]
    finally:
        await asyncio.to_thread(instance._inference_executor.shutdown, wait=True, cancel_futures=True)


def infer(port, observation):
    with connect(
        f"ws://127.0.0.1:{port}",
        compression=None,
        max_size=None,
        ping_interval=0.05,
        ping_timeout=0.2,
        close_timeout=0.2,
    ) as connection:
        metadata = msgpack_numpy.unpackb(connection.recv(timeout=3))
        assert metadata["action_horizon"] == 50
        connection.send(msgpack_numpy.packb(observation))
        response = connection.recv(timeout=4)
        if isinstance(response, str):
            # Policy errors remain explicit traceback frames followed by 1011.
            with pytest.raises(ConnectionClosedError) as closed:
                connection.recv(timeout=2)
            assert closed.value.rcvd.code == 1011
            return response, connection.latency
        return msgpack_numpy.unpackb(response), connection.latency


def test_first_inference_longer_than_keepalive_timeout_preserves_pings_and_health():
    started = threading.Event()
    release = threading.Event()
    policy_threads = []

    class SlowPolicy:
        def infer(self, observation):
            policy_threads.append(threading.get_ident())
            started.set()
            if not release.wait(3):
                raise TimeoutError("test did not release simulated compilation")
            return {"actions": np.full((50, 17), observation["value"])}

    async def scenario():
        async with policy_server(SlowPolicy()) as port:
            pending = asyncio.create_task(asyncio.to_thread(infer, port, {"value": 7}))
            try:
                assert await asyncio.to_thread(started.wait, 2)

                def health():
                    with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=0.5) as response:
                        return response.status, response.read()

                assert await asyncio.to_thread(health) == (200, b"OK\n")
                await asyncio.sleep(0.6)  # Three times the client's ping timeout.
                assert not pending.done(), "Client disconnected during simulated compilation"
                release.set()
                response, latency = await pending
                np.testing.assert_array_equal(response["actions"], np.full((50, 17), 7))
                assert response["server_timing"]["infer_ms"] >= 600
                assert latency > 0, "A keepalive ping must have received its pong"
                assert len(policy_threads) == 1
                assert policy_threads[0] != threading.get_ident()
            finally:
                release.set()
                with suppress(Exception):
                    await pending

    asyncio.run(scenario())


def test_concurrent_clients_share_one_serial_inference_thread():
    class Policy:
        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.threads = set()

        def infer(self, observation):
            self.threads.add(threading.get_ident())
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            time.sleep(0.15)
            self.active -= 1
            return {"actions": np.full((50, 17), observation["value"])}

    policy = Policy()

    async def scenario():
        async with policy_server(policy) as port:
            responses = await asyncio.gather(
                asyncio.to_thread(infer, port, {"value": 1}),
                asyncio.to_thread(infer, port, {"value": 2}),
            )
            for value, (response, _) in enumerate(responses, 1):
                np.testing.assert_array_equal(response["actions"], np.full((50, 17), value))
        assert policy.max_active == 1
        assert len(policy.threads) == 1

    asyncio.run(scenario())


def test_policy_error_is_reported_and_worker_accepts_next_connection():
    class Policy:
        def infer(self, observation):
            if observation["fail"]:
                raise ValueError("invalid test observation")
            return {"actions": np.zeros((50, 17))}

    async def scenario():
        async with policy_server(Policy()) as port:
            error, _ = await asyncio.to_thread(infer, port, {"fail": True})
            assert "ValueError: invalid test observation" in error
            response, _ = await asyncio.to_thread(infer, port, {"fail": False})
            assert response["actions"].shape == (50, 17)

    asyncio.run(scenario())


def test_g05_sessions_share_server_worker_and_keep_separate_histories(monkeypatch):
    from scripts.biyi_web import serve_g05

    sessions = []

    class Policy:
        horizon = 32

        def __init__(self):
            self.metadata = {"action_horizon": 32}

        def new_session(self):
            session = object()
            sessions.append(session)
            return session

    policy = Policy()
    captured = []
    monkeypatch.setattr(serve_g05, "load_policy", lambda args: policy)
    monkeypatch.setattr(WebsocketPolicyServer, "serve_forever", lambda self: captured.append(self))
    monkeypatch.setattr("sys.argv", ["serve_g05", "--g05-root", "/unused", "--checkpoint", "/unused/weights.pt"])
    serve_g05.main()
    instance = captured[0]
    try:
        assert instance._new_session_policy() is sessions[0]
        assert instance._new_session_policy() is sessions[1]
        assert sessions[0] is not sessions[1]
    finally:
        instance._inference_executor.shutdown(wait=True)
