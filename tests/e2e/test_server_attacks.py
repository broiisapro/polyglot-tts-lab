"""Clients that vanish, cancel, flood and send nonsense, against a real server."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from typing import Any

import pytest
import websockets
from websockets.asyncio.client import ClientConnection, connect

from polyglot_tts.fakes import FakeSynthesizer
from polyglot_tts.model import generate
from polyglot_tts.serve.engine import EngineJob
from polyglot_tts.serve.streaming import float32_to_pcm16le
from polyglot_tts.types import FloatArray, SynthRequest
from tests.e2e.tiny_server import TEXTS, tiny_synth_factory
from tests.serve.conftest import LiveServer, server_factory, start_server

__all__ = ["server_factory"]

Factory = Callable[..., LiveServer]
WAIT_S = 20.0


class HeldSynth(FakeSynthesizer):
    """Speaks the first chunk, then waits until the test lets it go on."""

    def __init__(self) -> None:
        super().__init__()
        self.go = threading.Event()
        self.spoken: list[str] = []

    def stream(
        self, req: SynthRequest, first_chunk_tokens: int = 25, chunk_tokens: int = 50
    ) -> Iterator[FloatArray]:
        self.spoken.append(req.text)
        for chunk in super().stream(req, first_chunk_tokens, chunk_tokens):
            yield chunk
            self.go.wait(WAIT_S)


def _speak(request_id: str, text: str, language: str = "pa", **extra: Any) -> str:
    message = {"type": "synthesize", "request_id": request_id, "text": text, "language": language}
    return json.dumps(message | extra)


def _cancel(request_id: str) -> str:
    return json.dumps({"type": "cancel", "request_id": request_id})


def _pcm(text: str, language: str = "pa", seed: int = 1337) -> bytes:
    request = SynthRequest(text=text, language=language, seed=seed)
    return float32_to_pcm16le(FakeSynthesizer().synthesize(request).audio.samples)


async def _answer(socket: ClientConnection, request_id: str) -> tuple[bytes, str]:
    """Audio and the last word ("end" or an error code) for one request."""
    pcm = bytearray()
    while True:
        message = await asyncio.wait_for(socket.recv(), WAIT_S)
        if isinstance(message, bytes):
            pcm.extend(message)
            continue
        payload = json.loads(message)
        assert payload["request_id"] == request_id
        if payload["type"] != "start":
            return bytes(pcm), payload.get("code", payload["type"])


async def _first_audio(socket: ClientConnection) -> None:
    while not isinstance(await asyncio.wait_for(socket.recv(), WAIT_S), bytes):
        pass


async def test_speech_for_clients_that_vanished_is_not_made(server_factory: Factory) -> None:
    synth = HeldSynth()
    server = server_factory(synthesizer=synth)
    sockets = [await connect(server.ws_url) for _ in range(5)]
    await sockets[0].send(_speak("0", "speaking " * 20))
    await _first_audio(sockets[0])
    for i, socket in enumerate(sockets[1:], 1):
        await socket.send(_speak(str(i), f"queued {i}"))
        await socket.recv()
    queue = server.engine._jobs
    assert queue is not None
    waiting = [job for job in queue._items if job is not None]
    assert len(waiting) == 4

    for socket in sockets:
        socket.transport.abort()
    async with asyncio.timeout(WAIT_S):
        while not all(job.cancelled for job in waiting):
            await asyncio.sleep(0.01)
    synth.go.set()

    async with connect(server.ws_url) as socket:
        await socket.send(_speak("next", "still here"))
        assert await _answer(socket, "next") == (_pcm("still here"), "end")
    assert synth.spoken == ["speaking " * 20, "still here"]


async def test_cancel_at_every_stage(server_factory: Factory) -> None:
    synth = HeldSynth()
    server = server_factory(synthesizer=synth)
    long = "a long sentence " * 10
    async with connect(server.ws_url) as other, connect(server.ws_url) as socket:
        await other.send(_speak("other", long))
        await _first_audio(other)
        await socket.send(_speak("queued", "never spoken"))
        await socket.send(_cancel("queued"))
        assert await _answer(socket, "queued") == (b"", "cancelled")
        synth.go.set()
        assert await _answer(other, "other") == (_pcm(long)[_first_chunk_bytes() :], "end")

        synth.go.clear()
        await socket.send(_speak("speaking", long))
        await _first_audio(socket)
        for request_id in ("somebody else's", "speaking", "speaking"):
            await socket.send(_cancel(request_id))
        assert (await _answer(socket, "speaking"))[1] == "cancelled"
        synth.go.set()

        await socket.send(_speak("next", "a new one"))
        assert await _answer(socket, "next") == (_pcm("a new one"), "end")
        await socket.send(_cancel("next"))
        await socket.send(_speak("last", "after a late cancel"))
        assert await _answer(socket, "last") == (_pcm("after a late cancel"), "end")
    assert "never spoken" not in synth.spoken


def _first_chunk_bytes() -> int:
    return 25 * 960 * 2


async def test_a_cancel_for_another_request_changes_nothing(server_factory: Factory) -> None:
    synth = HeldSynth()
    text = "a long sentence " * 10
    async with connect(server_factory(synthesizer=synth).ws_url) as socket:
        await socket.send(_speak("speaking", text))
        await _first_audio(socket)
        await socket.send(_cancel("an earlier one"))
        await socket.send("not JSON")  # its answer shows that the cancel was handled
        assert json.loads(await asyncio.wait_for(socket.recv(), WAIT_S))["code"] == "internal"
        synth.go.set()
        assert await _answer(socket, "speaking") == (_pcm(text)[_first_chunk_bytes() :], "end")


async def test_a_second_request_with_the_same_id_does_not_touch_the_first(
    server_factory: Factory,
) -> None:
    synth = HeldSynth()
    text = "the first request " * 5
    async with connect(server_factory(synthesizer=synth).ws_url) as socket:
        await socket.send(_speak("same", text))
        await _first_audio(socket)
        await socket.send(_speak("same", "the second"))
        assert await _answer(socket, "same") == (b"", "busy")
        synth.go.set()
        assert await _answer(socket, "same") == (_pcm(text)[_first_chunk_bytes() :], "end")


@pytest.mark.parametrize("batching", [1, 4])
async def test_forty_clients_and_a_queue_of_32(server_factory: Factory, batching: int) -> None:
    """Whoever is accepted hears only their own words; everyone else is told at once."""
    server = server_factory(batching=batching)
    languages = server.engine.languages()
    sockets = await asyncio.gather(*[connect(server.ws_url) for _ in range(40)])

    async def client(i: int, socket: ClientConnection) -> str:
        text, language = f"client {i} says " + "word " * i, languages[i % 8]
        await socket.send(_speak(str(i), text, language, seed=i))
        pcm, last = await _answer(socket, str(i))
        assert pcm == (_pcm(text, language, i) if last == "end" else b"")
        await socket.close()
        return last

    results = Counter(await asyncio.gather(*[client(i, s) for i, s in enumerate(sockets)]))
    assert set(results) <= {"end", "busy"}
    assert results["end"] >= 32


@pytest.mark.parametrize(
    "message",
    [
        "",
        "{",
        "[]",
        "null",
        "{}",
        '{"type": ["synthesize"]}',
        '{"a":' * 3000,
        '"' + "a" * 17000 + '"',
        '{"type": "synthesize", "request_id": "", "text": "\\ud83d", "language": "pa"}',
        '{"type": "synthesize", "request_id": "", "text": "a", "language": "pa", "seed": NaN}',
        _speak("", "a", "xx"),
        _speak("", "a", voice_id="../secret"),
        _speak("", "a", system="gt"),
        _speak("", "a", audio="AAAA"),
        _speak("", ""),
        _speak("", "😀" * 401),
    ],
    ids=lambda message: message[:12] + message[-22:],
)
async def test_nonsense_gets_an_error_and_the_connection_lives_on(
    message: str, live: LiveServer
) -> None:
    async with connect(live.ws_url) as socket:
        await socket.send(message)
        pcm, last = await _answer(socket, "")
        assert pcm == b"" and last != "end"
        await socket.send(_speak("good", "a good request"))
        assert await _answer(socket, "good") == (_pcm("a good request"), "end")


@pytest.fixture(scope="module")
def live() -> Iterator[LiveServer]:
    server = start_server()
    yield server
    server.stop()


async def test_a_client_that_does_not_read_holds_nobody_up(live: LiveServer) -> None:
    async with connect(live.ws_url, max_queue=1) as slow:
        await slow.send(_speak("slow", "s" * 400))
        for i in range(5):
            async with connect(live.ws_url) as socket:
                await socket.send(_speak(str(i), f"reader {i}"))
                assert await _answer(socket, str(i)) == (_pcm(f"reader {i}"), "end")
        assert await _answer(slow, "slow") == (_pcm("s" * 400), "end")


async def test_stopping_under_load_leaves_nobody_waiting(server_factory: Factory) -> None:
    server = server_factory(synthesizer=FakeSynthesizer(token_delay_s=0.002))
    sockets = await asyncio.gather(*[connect(server.ws_url) for _ in range(12)])
    for i, socket in enumerate(sockets):
        await socket.send(_speak(str(i), "w" * 400))
    await _first_audio(sockets[0])

    await asyncio.to_thread(server.stop)

    assert not server.thread.is_alive()
    for i, socket in enumerate(sockets):
        with pytest.raises(websockets.ConnectionClosed):
            while True:
                assert (await _answer(socket, str(i)))[1] == "cancelled"


async def test_nothing_is_kept_after_200_requests(live: LiveServer) -> None:
    async with connect(live.ws_url) as socket:
        for i in range(200):
            await socket.send(_speak(str(i), f"request {i}"))
            await _answer(socket, str(i))
    gc.collect()
    assert sum(issubclass(type(item), EngineJob) for item in gc.get_objects()) <= 1


@pytest.mark.parametrize("batching", [1, 4])
async def test_languages_do_not_leak_into_each_other(
    server_factory: Factory, batching: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed requests sound the same as from a synthesizer that never spoke before."""
    monkeypatch.setattr(generate, "MAX_NEW_TOKENS", 12)
    build = tiny_synth_factory(tmp_path)
    alone = {}
    for language, system in product(TEXTS, ("ft", "base")):
        request = SynthRequest(TEXTS[language], language, system=system, seed=3)  # type: ignore[arg-type]
        chunks = [float32_to_pcm16le(chunk) for chunk in build().stream(request)]
        alone[language, system] = b"".join(chunks)
    tuned = {alone[language, "ft"] for language in TEXTS}
    assert len(tuned) == len(TEXTS) and not tuned & {alone[lang, "base"] for lang in TEXTS}

    synth: Any = build()
    server = server_factory(synthesizer=synth, batching=batching)
    order = [*alone, *reversed(alone), *alone]

    async def client(i: int, language: str, system: str) -> None:
        async with connect(server.ws_url) as socket:
            await socket.send(_speak(str(i), TEXTS[language], language, system=system, seed=3))
            assert await _answer(socket, str(i)) == (alone[language, system], "end")

    await asyncio.gather(*[client(i, *key) for i, key in enumerate(order)])
    async with connect(server.ws_url) as socket:
        await socket.send(_speak("none", "привіт", "uk"))
        assert await _answer(socket, "none") == (b"", "unsupported_language")
    await client(99, "pa", "ft")
    assert not any(module._forward_hooks for module in synth.t3.modules())
