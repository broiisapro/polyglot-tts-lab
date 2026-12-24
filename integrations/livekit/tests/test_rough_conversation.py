"""The plugin in a rough conversation, against the real server with the fake voice."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from livekit.agents import APIConnectionError, APITimeoutError
from livekit.agents.types import APIConnectOptions
from livekit.plugins.polyglot import TTS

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

from polyglot_tts.fakes import FakeSynthesizer  # noqa: E402

# Each is long enough for the sentence tokenizer to keep it apart.
FIRST = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?"
SECOND = "ਮੈਂ ਠੀਕ ਹਾਂ, ਤੁਹਾਡਾ ਬਹੁਤ ਧੰਨਵਾਦ."
THIRD = "ਚੰਗਾ, ਫਿਰ ਕੱਲ੍ਹ ਸਵੇਰੇ ਮਿਲਾਂਗੇ."
LONG = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 8 + "ਜੀ."
# What the framework adds to a segment whose audio it had already let go.
END_MARKER = b"\x00\x00" * 240


def options(*, timeout: float = 10.0, retries: int = 0) -> APIConnectOptions:
    return APIConnectOptions(max_retry=retries, retry_interval=0.01, timeout=timeout)


@pytest.fixture
def rough_server() -> Iterator[Callable[..., RoughServer]]:
    servers: list[RoughServer] = []

    def start(synthesizer: FakeSynthesizer | None = None, **kwargs: Any) -> RoughServer:
        servers.append(RoughServer(synthesizer, **kwargs))
        return servers[-1]

    yield start
    for server in servers:
        server.stop()


@pytest.fixture(autouse=True)
async def nothing_left_running() -> AsyncIterator[None]:
    before = other_tasks()
    yield
    await assert_no_new_tasks(before)


def make_tts(url: str, **kwargs: Any) -> tuple[TTS, list[Any]]:
    service = TTS(url=url, **kwargs)
    errors: list[Any] = []
    service.on("error", errors.append)
    return service, errors


async def hear(stream: Any, into: bytearray) -> bytes:
    async for event in stream:
        into.extend(bytes(event.frame.data))
    return bytes(into)


async def say(
    service: TTS,
    *pieces: str,
    conn_options: APIConnectOptions | None = None,
    heard: bytearray | None = None,
) -> bytes:
    """One turn: push the reply, end it and return everything that was played."""
    async with service.stream(conn_options=conn_options or options()) as stream:
        for piece in pieces:
            stream.push_text(piece + " ")
        stream.end_input()
        return await hear(stream, heard if heard is not None else bytearray())


def assert_audio(heard: bytes, *requests: Any) -> None:
    """Every request played once, in order, and nothing else."""
    wanted = b"".join(expected_pcm(request) for request in requests)
    if len(heard) == len(wanted) + len(END_MARKER) and heard.endswith(END_MARKER):
        heard = heard[: -len(END_MARKER)]
    assert len(heard) == len(wanted), "audio was lost or repeated"
    assert heard == wanted, "audio was reordered or belongs to another request"


async def closed(server: RoughServer) -> None:
    await eventually(lambda: server.open_connections == 0, "every socket was closed")


async def test_interrupted_reply_stops_and_the_rest_of_it_is_never_spoken(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.01))
    service, errors = make_tts(server.url)

    async with service.stream(conn_options=options()) as stream:
        stream.push_text(f"{LONG} {SECOND} {THIRD} ")
        stream.end_input()
        await asyncio.wait_for(stream.__anext__(), timeout=10.0)
    await closed(server)
    heard = await say(service, FIRST)

    assert [request.text.strip() for request in server.synth.requests] == [LONG, FIRST]
    assert_audio(heard, server.synth.requests[-1])
    assert errors == []


async def test_ten_quick_turns_at_once_each_get_their_own_audio(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.002))
    service, errors = make_tts(server.url)
    turns = [f"ਇਹ ਗੱਲਬਾਤ ਦੀ ਵਾਰੀ ਨੰਬਰ {number} ਹੈ." for number in range(10)]

    heard = await asyncio.gather(*(say(service, turn) for turn in turns))

    requests = {request.text.strip(): request for request in server.synth.requests}
    assert len(server.synth.requests) == 10
    for turn, audio in zip(turns, heard, strict=True):
        assert_audio(audio, requests[turn])
    await closed(server)
    assert errors == []


async def test_ten_turns_that_each_cut_off_the_one_before(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.005))
    service, errors = make_tts(server.url)
    started = asyncio.Event()

    async def speak_until_cancelled() -> None:
        async with service.stream(conn_options=options()) as stream:
            stream.push_text(LONG)
            stream.end_input()
            async for _ in stream:
                started.set()

    for _ in range(10):
        started.clear()
        speech = asyncio.create_task(speak_until_cancelled())
        await asyncio.wait_for(started.wait(), timeout=10.0)
        speech.cancel()
        await asyncio.gather(speech, return_exceptions=True)
    heard = await say(service, FIRST)

    assert_audio(heard, server.synth.requests[-1])
    await closed(server)
    assert errors == []


@pytest.mark.parametrize("reply", [[], ["   "], ["..."], ["👍"], ["؟!"]])
async def test_reply_with_nothing_to_say_ends_quietly(rough_server, reply) -> None:
    server = rough_server()
    service, errors = make_tts(server.url)

    heard = await say(service, *reply, conn_options=options(retries=3))

    assert server.synth.requests == []
    assert not any(heard), "only silence may be played"
    assert len(heard) <= len(END_MARKER)
    assert errors == []


async def test_emoji_after_a_sentence_is_not_an_error(rough_server) -> None:
    server = rough_server()
    service, errors = make_tts(server.url)

    heard = await say(service, FIRST, "👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍👍.")

    assert_audio(heard, *server.synth.requests)
    assert errors == []


async def test_one_shot_synthesis_of_nothing_is_not_an_error(rough_server) -> None:
    server = rough_server()
    service, errors = make_tts(server.url)

    async with service.synthesize("…", conn_options=options(retries=3)) as stream:
        heard = await hear(stream, bytearray())

    assert server.synth.requests == []
    assert not any(heard)
    assert errors == []


async def test_two_languages_in_one_session(rough_server) -> None:
    server = rough_server()
    service, errors = make_tts(server.url)

    punjabi = await say(service, FIRST)
    service.update_options(language="ta-IN")
    tamil = await say(service, "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?")
    service.update_options(language="pa")
    again = await say(service, SECOND)

    assert [request.language for request in server.synth.requests] == ["pa", "ta", "pa"]
    for audio, request in zip((punjabi, tamil, again), server.synth.requests, strict=True):
        assert_audio(audio, request)
    assert errors == []


async def test_a_reply_keeps_the_language_it_started_in(rough_server) -> None:
    server = rough_server()
    service, _ = make_tts(server.url)

    async with service.stream(conn_options=options()) as stream:
        stream.push_text(FIRST + " ")
        service.update_options(language="ta")
        stream.push_text(SECOND + " ")
        stream.end_input()
        await hear(stream, bytearray())

    assert [request.language for request in server.synth.requests] == ["pa", "pa"]


async def test_server_restarts_between_turns(rough_server) -> None:
    server = rough_server()
    service, errors = make_tts(server.url)

    first = await say(service, FIRST)
    await asyncio.to_thread(server.stop)
    await asyncio.to_thread(server.start)
    second = await say(service, SECOND)

    assert_audio(first, server.synth.requests[0])
    assert_audio(second, server.synth.requests[1])
    assert errors == []


async def test_turn_while_the_server_is_away_ends_and_the_next_one_works(rough_server) -> None:
    server = rough_server()
    service, errors = make_tts(server.url)
    await asyncio.to_thread(server.stop)

    with pytest.raises(APIConnectionError):
        await asyncio.wait_for(say(service, FIRST, conn_options=options(retries=2)), 10.0)
    await asyncio.to_thread(server.start)
    heard = await say(service, SECOND)

    assert_audio(heard, server.synth.requests[-1])
    assert errors and not errors[-1].recoverable


@pytest.mark.parametrize("gap", ["restart", "idle"])
async def test_connection_gone_between_two_sentences_of_a_reply(rough_server, gap) -> None:
    """The LLM paused, or the server restarted, while the reply was being written."""
    server = rough_server(ws_idle_timeout_s=0.3 if gap == "idle" else 60.0)
    service, errors = make_tts(server.url)
    heard = bytearray()

    async with service.stream(conn_options=options()) as stream:
        stream.push_text(FIRST + " ")
        stream.push_text(SECOND[:8])
        listening = asyncio.create_task(hear(stream, heard))
        await eventually(lambda: len(server.synth.requests) == 1, "the first sentence")
        await eventually(lambda: len(heard) > 0, "its audio")
        if gap == "restart":
            await asyncio.to_thread(server.stop)
            await asyncio.to_thread(server.start)
        else:
            await closed(server)
        stream.push_text(SECOND[8:])
        stream.end_input()
        await asyncio.wait_for(listening, timeout=10.0)

    assert [request.text.strip() for request in server.synth.requests] == [FIRST, SECOND]
    assert_audio(bytes(heard), *server.synth.requests)
    assert errors == []


async def test_connection_lost_while_audio_is_arriving(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.01))
    async with CuttingProxy(server.port) as proxy:
        service, errors = make_tts(proxy.url)
        heard = bytearray()
        turn = asyncio.create_task(say(service, LONG, conn_options=options(retries=3), heard=heard))
        await eventually(lambda: len(heard) > 0, "the first audio")
        proxy.cut()

        with pytest.raises(APIConnectionError):
            await asyncio.wait_for(turn, timeout=10.0)
        assert expected_pcm(server.synth.requests[0]).startswith(bytes(heard))
        assert len(server.synth.requests) == 1, "a half-spoken turn must not be spoken again"
        assert errors and not errors[-1].recoverable

        assert_audio(await say(service, FIRST), server.synth.requests[-1])


async def test_connection_lost_before_any_audio_is_tried_again(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.02))
    async with CuttingProxy(server.port) as proxy:
        service, _ = make_tts(proxy.url)
        turn = asyncio.create_task(say(service, LONG, conn_options=options(retries=1)))
        await eventually(lambda: len(server.synth.requests) == 1, "the request arrived")
        proxy.cut()

        heard = await asyncio.wait_for(turn, timeout=10.0)

        assert len(server.synth.requests) == 2
        assert_audio(heard, server.synth.requests[-1])


async def test_slow_server_ends_the_turn_instead_of_hanging(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.04))
    service, errors = make_tts(server.url)

    with pytest.raises(APITimeoutError):
        await asyncio.wait_for(say(service, LONG, conn_options=options(timeout=0.2)), 10.0)

    await closed(server)
    assert errors and not errors[-1].recoverable


async def test_slow_server_within_the_timeout_plays_everything(rough_server) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.02))
    service, errors = make_tts(server.url)

    heard = await say(service, LONG, SECOND)

    assert_audio(heard, *server.synth.requests)
    assert errors == []


@pytest.mark.parametrize("kind", ["stream", "synthesize"])
async def test_closing_the_tts_while_audio_is_arriving(rough_server, kind) -> None:
    server = rough_server(FakeSynthesizer(record=True, token_delay_s=0.01))
    service, errors = make_tts(server.url)
    heard = bytearray()
    if kind == "stream":
        stream: Any = service.stream(conn_options=options())
        stream.push_text(LONG)
        stream.end_input()
    else:
        stream = service.synthesize(LONG, conn_options=options())
    listening = asyncio.create_task(hear(stream, heard))
    await eventually(lambda: len(heard) > 0, "the first audio")

    await service.aclose()

    await asyncio.wait_for(asyncio.gather(listening, return_exceptions=True), timeout=2.0)
    assert len(heard) < len(expected_pcm(server.synth.requests[0]))
    await closed(server)
    assert errors == []
