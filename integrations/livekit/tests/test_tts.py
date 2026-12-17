"""Behaviour of the LiveKit Agents TTS plugin against the fake-engine server."""

from __future__ import annotations

import asyncio

import pytest
from livekit.agents import tts as lk_tts
from livekit.agents._exceptions import APIError
from livekit.agents.types import APIConnectOptions
from livekit.plugins.polyglot import TTS

from conftest import FakeServer, expected_samples
from polyglot_tts.fakes import FakeSynthesizer

PROMPT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"


def no_retry_options(timeout: float = 10.0) -> APIConnectOptions:
    return APIConnectOptions(max_retry=0, retry_interval=0.01, timeout=timeout)


def make_tts(server: FakeServer, **kwargs: object) -> TTS:
    defaults: dict[str, object] = {"url": server.base_url}
    defaults.update(kwargs)
    return TTS(**defaults)  # type: ignore[arg-type]


def test_tts_metadata_and_capabilities() -> None:
    service = TTS()
    assert isinstance(service, lk_tts.TTS)
    assert service.capabilities.streaming is True
    assert service.capabilities.aligned_transcript is False
    assert service.sample_rate == 24000
    assert service.num_channels == 1
    assert service.model == "polyglot-tts-lab"
    assert service.provider == "polyglot"
    assert service.label.endswith(".TTS")


def test_invalid_constructor_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        TTS(system="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TTS(url="")
    with pytest.raises(ValueError):
        TTS(seed=True)  # type: ignore[arg-type]


async def test_synthesize_yields_audio_frames_with_expected_format(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)

    events = []
    async with service.synthesize(PROMPT, conn_options=no_retry_options()) as stream:
        async for event in stream:
            events.append(event)

    assert events
    assert events[-1].is_final is True
    assert all(not event.is_final for event in events[:-1])
    assert all(event.frame.sample_rate == 24000 for event in events)
    assert all(event.frame.num_channels == 1 for event in events)
    assert all(
        memoryview(event.frame.data).nbytes == event.frame.samples_per_channel * 2
        for event in events
    )
    total_samples = sum(event.frame.samples_per_channel for event in events)
    assert total_samples == expected_samples(synth.requests[-1].text)
    assert {event.request_id for event in events}
    assert len({event.request_id for event in events}) == 1

    request = synth.requests[-1]
    assert request.language == "pa"
    assert request.voice_id == "default"
    assert request.system == "ft"
    assert request.seed == 1337


async def test_synthesize_collect_returns_one_frame(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)
    async with service.synthesize(PROMPT, conn_options=no_retry_options()) as stream:
        combined = await stream.collect()

    assert combined.sample_rate == 24000
    assert combined.num_channels == 1
    assert combined.samples_per_channel == expected_samples(synth.requests[-1].text)


async def test_stream_pushes_audio_and_marks_final_frame(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)

    events = []
    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text("ਸਤ ")
        stream.push_text("ਸ੍ਰੀ ਅਕਾਲ।")
        stream.end_input()
        async for event in stream:
            events.append(event)

    assert events
    assert events[-1].is_final is True
    assert all(event.frame.sample_rate == 24000 for event in events)
    assert all(event.frame.num_channels == 1 for event in events)
    total_samples = sum(event.frame.samples_per_channel for event in events)
    assert total_samples == expected_samples(synth.requests[-1].text)
    assert len(synth.requests) == 1
    assert {event.segment_id for event in events}


async def test_stream_emits_first_sentence_before_end_input(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)
    first_sentence = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ? "
    second_sentence = "ਠੀਕ ਹਾਂ, ਧੰਨਵਾਦ।"

    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text(first_sentence)
        first = await asyncio.wait_for(stream.__anext__(), timeout=5.0)
        assert first.frame.sample_rate == 24000
        assert len(synth.requests) == 1
        assert synth.requests[0].text.strip() == first_sentence.strip()

        stream.push_text(second_sentence)
        stream.end_input()
        events = [first]
        async for event in stream:
            events.append(event)

    assert [request.text.strip() for request in synth.requests] == [
        first_sentence.strip(),
        second_sentence.strip(),
    ]
    assert events[-1].is_final is True
    total_samples = sum(event.frame.samples_per_channel for event in events)
    assert total_samples == sum(expected_samples(request.text) for request in synth.requests)


async def test_stream_splits_text_over_400_characters(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)
    long_text = " ".join(["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"] * 35)
    assert len(long_text) > 400

    events = []
    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text(long_text)
        stream.end_input()
        async for event in stream:
            events.append(event)

    assert len(synth.requests) >= 2
    assert all(len(request.text) <= 400 for request in synth.requests)
    total_samples = sum(event.frame.samples_per_channel for event in events)
    assert total_samples == sum(expected_samples(request.text) for request in synth.requests)


async def test_settings_are_forwarded_to_the_server(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server, language="uk-UA", voice_id="default", system="base", seed=42)

    async with service.synthesize("Привіт світ", conn_options=no_retry_options()) as stream:
        async for _ in stream:
            pass

    request = synth.requests[-1]
    assert request.language == "uk"
    assert request.voice_id == "default"
    assert request.system == "base"
    assert request.seed == 42


async def test_synthesize_unknown_voice_raises_non_retryable_api_error(server_factory) -> None:
    server: FakeServer = server_factory()
    service = make_tts(server, voice_id="missing-voice")
    errors: list[lk_tts.TTSError] = []
    service.on("error", errors.append)

    with pytest.raises(APIError) as excinfo:
        async with service.synthesize(PROMPT, conn_options=no_retry_options()) as stream:
            async for _ in stream:
                pass

    assert excinfo.value.retryable is False
    assert "unknown_voice" in excinfo.value.message
    assert "missing-voice" in excinfo.value.message
    assert errors and errors[-1].recoverable is False


async def test_stream_unsupported_language_raises_non_retryable_api_error(server_factory) -> None:
    server: FakeServer = server_factory()
    service = make_tts(server, language="en")

    with pytest.raises(APIError) as excinfo:
        async with service.stream(conn_options=no_retry_options()) as stream:
            stream.push_text(PROMPT)
            stream.end_input()
            async for _ in stream:
                pass

    assert excinfo.value.retryable is False
    assert "unsupported_language" in excinfo.value.message


async def test_stream_cancellation_stops_audio_and_next_request_works(server_factory) -> None:
    synth = FakeSynthesizer(record=True, token_delay_s=0.01)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)
    long_text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 8

    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text(long_text)
        stream.end_input()
        async for event in stream:
            assert event.frame.sample_rate == 24000
            await stream.aclose()
            break

    events = []
    async with service.synthesize("ਛੋਟਾ", conn_options=no_retry_options()) as chunked:
        async for event in chunked:
            events.append(event)
    assert sum(event.frame.samples_per_channel for event in events) == expected_samples("ਛੋਟਾ")
    assert synth.requests[-1].text == "ਛੋਟਾ"


async def test_stream_text_limit_with_empty_text_yields_no_audio(server_factory) -> None:
    synth = FakeSynthesizer(record=True)
    server: FakeServer = server_factory(synthesizer=synth)
    service = make_tts(server)

    events = []
    async with service.stream(conn_options=no_retry_options()) as stream:
        stream.push_text("   ")
        stream.end_input()
        async for event in stream:
            events.append(event)

    assert events == []
    assert synth.requests == []
