"""The service in a rough conversation, against the real server with the fake voice."""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.transcriptions.language import Language
from pipecat_polyglot_tts import PolyglotTTSService
from pipecat_polyglot_tts import service as pipecat_service

CONFORMANCE_DIR = Path(__file__).resolve().parents[2] / "conformance"
if str(CONFORMANCE_DIR) not in sys.path:
    sys.path.insert(0, str(CONFORMANCE_DIR))

from rough_server import (  # noqa: E402
    CuttingProxy,
    RoughServer,
    assert_no_new_tasks,
    eventually,
    expected_pcm,
    other_tasks,
)

from conftest import PipelineHarness, frame_audio_bytes, start_pipeline  # noqa: E402
from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402

LONG = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 8 + "।"
NUMBERS = ["ਇੱਕ", "ਦੋ", "ਤਿੰਨ", "ਚਾਰ", "ਪੰਜ", "ਛੇ", "ਸੱਤ", "ਅੱਠ", "ਨੌਂ", "ਦਸ"]


@pytest.fixture
def rough_server() -> Iterator[Callable[..., RoughServer]]:
    servers: list[RoughServer] = []

    def start(synthesizer: FakeSynthesizer | None = None, **kwargs: Any) -> RoughServer:
        servers.append(RoughServer(synthesizer, **kwargs))
        return servers[-1]

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
async def session() -> AsyncIterator[Callable[..., Any]]:
    """Pipelines that are ended at teardown, and must leave nothing behind."""
    before = other_tasks()
    harnesses: list[PipelineHarness] = []

    async def make(url: str, **kwargs: Any) -> PipelineHarness:
        kwargs.setdefault("reconnect_backoff_min_wait", 0.01)
        kwargs.setdefault("reconnect_backoff_max_wait", 0.02)
        harnesses.append(await start_pipeline(PolyglotTTSService(url=url, **kwargs)))
        return harnesses[-1]

    yield make
    for harness in harnesses:
        await harness.close()
    await assert_no_new_tasks(before)


async def turn(harness: PipelineHarness, *sentences: str) -> None:
    """Send one LLM reply without waiting for it to be spoken."""
    await harness.send(LLMFullResponseStartFrame())
    for sentence in sentences:
        await harness.send(LLMTextFrame(sentence + " "))
    await harness.send(LLMFullResponseEndFrame())


def count(frames: list[Frame], kind: type[Frame]) -> int:
    return sum(isinstance(frame, kind) for frame in frames)


async def replies_done(harness: PipelineHarness, replies: int) -> None:
    await harness.wait_down(lambda frames: count(frames, LLMFullResponseEndFrame) >= replies)


async def interrupted(harness: PipelineHarness, after: int = 0) -> None:
    await harness.wait_down(lambda frames: count(frames[after:], InterruptionFrame) > 0)


async def request_arrives(synth: FakeSynthesizer, number: int) -> None:
    await eventually(lambda: len(synth.requests) == number, f"request {number} arrived")


async def first_audio(harness: PipelineHarness, after: int = 0) -> None:
    await harness.wait_down(lambda frames: count(frames[after:], TTSAudioRawFrame) > 0)


def errors(harness: PipelineHarness) -> list[str]:
    return [frame.error for frame in harness.upstream if isinstance(frame, ErrorFrame)]


def spoken(synth: FakeSynthesizer) -> bytes:
    return b"".join(expected_pcm(request) for request in synth.requests)


async def test_interrupted_reply_stops_and_the_rest_of_it_is_never_spoken(
    rough_server, session
) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.01))
    harness = await session(server.url)

    await turn(harness, LONG, "ਇਹ ਵਾਕ ਕਦੇ ਨਹੀਂ।", "ਨਾ ਹੀ ਇਹ।")
    await first_audio(harness)
    await harness.send(InterruptionFrame())
    await harness.wait_down(lambda frames: count(frames, InterruptionFrame) > 0)
    mark = len(harness.downstream)
    await turn(harness, "ਛੋਟਾ।")
    await harness.wait_down(lambda frames: count(frames[mark:], TTSStoppedFrame) > 0)

    assert [request.text for request in server.synth.requests] == [LONG.strip(), "ਛੋਟਾ।"]
    after = frame_audio_bytes(harness.downstream[mark:])
    assert after == expected_pcm(server.synth.requests[-1])
    assert errors(harness) == []


async def test_ten_quick_turns_are_each_spoken_once_in_order(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.002))
    harness = await session(server.url)

    for number in NUMBERS:
        await turn(harness, f"{number}।")
    await replies_done(harness, 10)

    assert [request.text for request in server.synth.requests] == [f"{n}।" for n in NUMBERS]
    assert frame_audio_bytes(harness.downstream) == spoken(server.synth)
    assert count(harness.downstream, TTSStoppedFrame) == 10
    assert server.open_connections == 1
    assert errors(harness) == []


async def test_ten_turns_that_each_cut_off_the_one_before(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.005))
    harness = await session(server.url)

    for _ in range(10):
        mark = len(harness.downstream)
        await turn(harness, LONG)
        await first_audio(harness, after=mark)
        await harness.send(InterruptionFrame())
        await interrupted(harness, after=mark)
    mark = len(harness.downstream)
    await turn(harness, "ਆਖਰੀ।")
    await harness.wait_down(lambda frames: count(frames[mark:], TTSStoppedFrame) > 0)

    assert frame_audio_bytes(harness.downstream[mark:]) == expected_pcm(server.synth.requests[-1])
    assert server.open_connections == 1
    assert errors(harness) == []


@pytest.mark.parametrize("reply", [[], ["   "], ["..."], ["👍"], ["؟!"]])
async def test_reply_with_nothing_to_say_ends_quietly(rough_server, session, reply) -> None:
    server = rough_server()
    harness = await session(server.url)

    # Several in a row: none of them may count against the service.
    for _ in range(4):
        await turn(harness, *reply)
    await turn(harness, "ਠੀਕ ਹੈ।")
    await replies_done(harness, 5)

    assert [request.text for request in server.synth.requests] == ["ਠੀਕ ਹੈ।"]
    assert frame_audio_bytes(harness.downstream) == spoken(server.synth)
    assert errors(harness) == []
    assert harness.service.is_usable


async def test_emoji_after_a_sentence_is_not_an_error(rough_server, session) -> None:
    server = rough_server()
    harness = await session(server.url)

    await turn(harness, "ਠੀਕ ਹੈ।", "👍")
    await replies_done(harness, 1)

    assert [request.text for request in server.synth.requests] == ["ਠੀਕ ਹੈ।"]
    assert frame_audio_bytes(harness.downstream) == spoken(server.synth)
    assert errors(harness) == []


async def test_two_languages_in_one_session(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.002))
    harness = await session(server.url)

    await turn(harness, "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।")
    await harness.send(
        TTSUpdateSettingsFrame(delta=PolyglotTTSService.Settings(language=Language.TA_IN))
    )
    await turn(harness, "வணக்கம்.")
    await harness.send(
        TTSUpdateSettingsFrame(delta=PolyglotTTSService.Settings(language=Language.PA_IN))
    )
    await turn(harness, "ਫਿਰ ਮਿਲਾਂਗੇ।")
    await replies_done(harness, 3)

    assert [request.language for request in server.synth.requests] == ["pa", "ta", "pa"]
    assert frame_audio_bytes(harness.downstream) == spoken(server.synth)
    assert server.open_connections == 1
    assert errors(harness) == []


async def test_server_restarts_between_turns(rough_server, session) -> None:
    server = rough_server()
    harness = await session(server.url)

    await turn(harness, "ਇੱਕ।")
    await replies_done(harness, 1)
    await asyncio.to_thread(server.stop)
    await asyncio.to_thread(server.start)
    await turn(harness, "ਦੋ।")
    await replies_done(harness, 2)

    assert frame_audio_bytes(harness.downstream) == spoken(server.synth)
    assert errors(harness) == []


async def test_long_outage_does_not_write_the_service_off(rough_server, session) -> None:
    """A restart can take longer than any reconnect loop, loading models."""
    server = rough_server()
    harness = await session(server.url)
    await turn(harness, "ਇੱਕ।")
    await replies_done(harness, 1)

    await asyncio.to_thread(server.stop)
    await asyncio.sleep(0.3)
    await turn(harness, "ਕੋਈ ਨਹੀਂ ਸੁਣਦਾ।")
    await replies_done(harness, 2)
    assert errors(harness), "a turn that could not be spoken must say so"
    await asyncio.to_thread(server.start)
    await turn(harness, "ਦੋ।")
    await replies_done(harness, 3)

    assert harness.service.is_usable
    assert [request.text for request in server.synth.requests] == ["ਇੱਕ।", "ਦੋ।"]
    assert frame_audio_bytes(harness.downstream) == spoken(server.synth)


async def test_connection_lost_while_audio_is_arriving(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.01))
    async with CuttingProxy(server.port) as proxy:
        harness = await session(proxy.url)

        await turn(harness, LONG)
        await first_audio(harness)
        proxy.cut()
        await replies_done(harness, 1)
        lost = frame_audio_bytes(harness.downstream)
        assert expected_pcm(server.synth.requests[0]).startswith(lost), "audio was repeated"
        assert len(errors(harness)) >= 1, "a cut-off turn must say so"

        mark = len(harness.downstream)
        await turn(harness, "ਦੋ।")
        await replies_done(harness, 2)

        assert frame_audio_bytes(harness.downstream[mark:]) == expected_pcm(
            server.synth.requests[-1]
        )
        assert [request.text for request in server.synth.requests] == [LONG.strip(), "ਦੋ।"]
        await harness.close()


async def test_request_lost_before_any_audio_is_sent_once_more(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.02))
    async with CuttingProxy(server.port) as proxy:
        harness = await session(proxy.url)

        await turn(harness, LONG)
        await eventually(lambda: len(server.synth.requests) == 1, "the request arrived")
        proxy.cut()
        await replies_done(harness, 1)

        assert len(server.synth.requests) == 2
        assert frame_audio_bytes(harness.downstream) == expected_pcm(server.synth.requests[-1])
        assert errors(harness) == []
        await harness.close()


async def test_request_lost_twice_is_given_up(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.02))
    async with CuttingProxy(server.port) as proxy:
        harness = await session(proxy.url)

        await turn(harness, LONG)
        for attempt in (1, 2):
            await request_arrives(server.synth, attempt)
            proxy.cut()
        await replies_done(harness, 1)

        assert len(server.synth.requests) == 2
        assert frame_audio_bytes(harness.downstream) == b""
        assert any("connection lost" in error for error in errors(harness))
        await harness.close()


async def test_connections_that_keep_dropping_are_not_chased(rough_server, session) -> None:
    server = rough_server()
    async with CuttingProxy(server.port) as proxy:
        harness = await session(proxy.url)
        await turn(harness, "ਇੱਕ।")
        await replies_done(harness, 1)

        proxy.cut()
        await eventually(lambda: proxy.accepted == 2, "one quiet reconnect")
        proxy.cut()
        await asyncio.sleep(0.2)
        assert proxy.accepted == 2
        assert errors(harness) == []

        await turn(harness, "ਦੋ।")
        await replies_done(harness, 2)
        assert proxy.accepted == 3
        assert frame_audio_bytes(harness.downstream) == spoken(server.synth)
        await harness.close()


async def test_slow_server_cut_off_before_its_first_audio(rough_server, session) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.04))
    harness = await session(server.url)

    await turn(harness, LONG)
    await eventually(lambda: len(server.synth.requests) == 1, "the request reached the server")
    await harness.send(InterruptionFrame())
    await harness.wait_down(lambda frames: count(frames, InterruptionFrame) > 0)
    mark = len(harness.downstream)
    await turn(harness, "ਛੋਟਾ।")
    await harness.wait_down(lambda frames: count(frames[mark:], TTSStoppedFrame) > 0)

    assert frame_audio_bytes(harness.downstream) == expected_pcm(server.synth.requests[-1])
    assert errors(harness) == []


class Stuck(FakeSynthesizer):
    """Sits on one request long enough to look hung, then carries on."""

    def stream(self, req, *args, **kwargs):
        if req.text.startswith("ਅਟਕ"):
            time.sleep(1.6)
        yield from super().stream(req, *args, **kwargs)


async def test_server_that_goes_quiet_does_not_hold_the_reply_for_ever(
    rough_server, session, monkeypatch
) -> None:
    monkeypatch.setattr(pipecat_service, "RESPONSE_TIMEOUT_S", 1.0, raising=False)
    server = rough_server(Stuck(record=True))
    harness = await session(server.url)

    await turn(harness, "ਅਟਕ ਗਿਆ।")
    await harness.wait_down(lambda frames: count(frames, LLMFullResponseEndFrame) >= 1, timeout=4.0)
    assert any("no response" in error for error in errors(harness))
    assert frame_audio_bytes(harness.downstream) == b""

    await turn(harness, "ਦੋ।")
    await replies_done(harness, 2)

    assert frame_audio_bytes(harness.downstream) == expected_pcm(server.synth.requests[-1])
    assert server.open_connections == 1
    assert harness.service.is_usable


@pytest.mark.parametrize("ending", [EndFrame, CancelFrame])
async def test_closing_while_audio_is_arriving(rough_server, session, ending) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.01))
    harness = await session(server.url)

    await turn(harness, LONG)
    await first_audio(harness)
    await harness.send(ending())
    await asyncio.wait_for(asyncio.shield(harness.run_task), timeout=10.0)

    audio = frame_audio_bytes(harness.downstream)
    whole = expected_pcm(server.synth.requests[0])
    if ending is EndFrame:
        assert audio == whole, "a graceful end must finish what it is saying"
    else:
        assert whole.startswith(audio)
    await eventually(lambda: server.open_connections == 0, "the socket was closed")
    assert errors(harness) == []
