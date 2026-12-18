"""Behaviour of PolyglotTTSService against the fake-engine server."""

from __future__ import annotations

import asyncio
import socket

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.tts_service import WebsocketTTSService
from pipecat.transcriptions.language import Language
from pipecat_polyglot_tts import PolyglotTTSService, PolyglotTTSSettings
from websockets.protocol import State

from conftest import FakeServer, PipelineHarness, frame_audio_bytes
from polyglot_tts.fakes import FakeSynthesizer

SAMPLES_PER_TOKEN = 24000 // 25
PROMPT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"


def expected_samples(text: str) -> int:
    """The fake engine emits one token per non-space character, 25 tokens a second."""
    return sum(1 for char in text if not char.isspace()) * SAMPLES_PER_TOKEN


async def speak_sentence(
    harness: PipelineHarness,
    text: str,
    *,
    stopped_count: int = 1,
) -> None:
    """Send one LLM turn containing ``text`` and wait for its TTSStoppedFrame."""
    await harness.send(LLMFullResponseStartFrame())
    await harness.send(LLMTextFrame(text))
    await harness.send(LLMFullResponseEndFrame())
    await harness.wait_down(
        lambda frames: sum(isinstance(frame, TTSStoppedFrame) for frame in frames) >= stopped_count
    )


def make_service(server: FakeServer, **kwargs: object) -> PolyglotTTSService:
    defaults: dict[str, object] = {"url": server.base_url}
    defaults.update(kwargs)
    return PolyglotTTSService(**defaults)  # type: ignore[arg-type]


def test_service_is_a_websocket_tts_service() -> None:
    service = PolyglotTTSService()
    assert isinstance(service, WebsocketTTSService)
    assert PolyglotTTSService.Settings is PolyglotTTSSettings


def test_default_settings() -> None:
    service = PolyglotTTSService()
    assert service.settings.model == "polyglot-tts-lab"
    assert service.settings.voice == "default"
    assert service.settings.language == "pa"
    assert service.settings.system == "ft"
    assert service.settings.seed == 1337


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        (Language.PA, "pa"),
        (Language.PA_IN, "pa"),
        (Language.TA_IN, "ta"),
        (Language.BN_IN, "bn"),
        (Language.UR_PK, "ur"),
        (Language.FA_IR, "fa"),
        (Language.UK_UA, "uk"),
        (Language.VI_VN, "vi"),
        (Language.RO_RO, "ro"),
        ("pa", "pa"),
        ("uk-UA", "uk"),
    ],
)
def test_language_to_service_language(language: Language | str, expected: str) -> None:
    service = PolyglotTTSService()
    assert service.language_to_service_language(language) == expected


def test_language_to_service_language_rejects_unsupported_language() -> None:
    service = PolyglotTTSService()
    assert service.language_to_service_language(Language.EN) is None
    assert service.language_to_service_language("de") is None


async def test_single_utterance_frames_in_order_and_duration_matches(
    server_factory, make_pipeline
) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    service = make_service(server)
    harness: PipelineHarness = await make_pipeline(service)

    await speak_sentence(harness, PROMPT)

    frames = [
        frame
        for frame in harness.downstream
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSTextFrame, TTSStoppedFrame))
    ]
    kinds = [type(frame) for frame in frames]
    assert kinds[0] is TTSStartedFrame
    assert kinds[-1] is TTSStoppedFrame
    assert TTSAudioRawFrame in kinds
    assert TTSTextFrame in kinds
    first_audio = kinds.index(TTSAudioRawFrame)
    last_audio = len(kinds) - 1 - kinds[::-1].index(TTSAudioRawFrame)
    assert all(kind is TTSAudioRawFrame for kind in kinds[first_audio : last_audio + 1])
    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]

    audio_frames = [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
    assert all(frame.sample_rate == 24000 for frame in audio_frames)
    assert all(frame.num_channels == 1 for frame in audio_frames)
    audio = frame_audio_bytes(frames)
    request_text = synth.requests[-1].text
    assert len(audio) // 2 == expected_samples(request_text)
    text_frames = [frame for frame in frames if isinstance(frame, TTSTextFrame)]
    assert "".join(frame.text for frame in text_frames).strip() == PROMPT.strip()

    request = synth.requests[-1]
    assert request.language == "pa"
    assert request.voice_id == "default"
    assert request.system == "ft"
    assert request.seed == 1337


@pytest.mark.parametrize("url_kind", ["ws", "ws_stream", "http"])
async def test_url_forms_are_accepted(server_factory, make_pipeline, url_kind: str) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    urls = {"ws": server.base_url, "ws_stream": server.ws_url, "http": server.http_url}
    service = make_service(server, url=urls[url_kind])
    harness = await make_pipeline(service)
    await speak_sentence(harness, PROMPT)
    assert len(synth.requests) == 1
    assert frame_audio_bytes(harness.downstream)


async def test_two_sentences_in_one_turn_serialize_on_one_connection(
    server_factory, make_pipeline
) -> None:
    synth = FakeSynthesizer(record=True, token_delay_s=0.005)
    server = server_factory(synthesizer=synth)
    service = make_service(server)
    harness = await make_pipeline(service)

    await harness.send(LLMFullResponseStartFrame())
    await harness.send(LLMTextFrame("ਪਹਿਲਾ ਵਾਕ।"))
    await harness.send(LLMTextFrame("ਦੂਜਾ ਵਾਕ।"))
    await harness.send(LLMFullResponseEndFrame())
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
    )

    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
    assert [request.text for request in synth.requests] == ["ਪਹਿਲਾ ਵਾਕ।", "ਦੂਜਾ ਵਾਕ।"]
    audio = frame_audio_bytes(harness.downstream)
    assert len(audio) // 2 == sum(expected_samples(request.text) for request in synth.requests)
    text_frames = [frame for frame in harness.downstream if isinstance(frame, TTSTextFrame)]
    assert [frame.text.strip() for frame in text_frames] == ["ਪਹਿਲਾ ਵਾਕ।", "ਦੂਜਾ ਵਾਕ।"]


async def test_resamples_to_pipeline_sample_rate(server_factory, make_pipeline) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    service = make_service(server)
    harness = await make_pipeline(service, audio_out_sample_rate=16000)

    await speak_sentence(harness, PROMPT)

    audio_frames = [frame for frame in harness.downstream if isinstance(frame, TTSAudioRawFrame)]
    assert audio_frames
    assert all(frame.sample_rate == 16000 for frame in audio_frames)
    samples = len(frame_audio_bytes(harness.downstream)) // 2
    expected_seconds = expected_samples(synth.requests[-1].text) / 24000
    assert abs(samples / 16000 - expected_seconds) < 0.02


async def test_interruption_sends_cancel_and_stops_audio_within_one_chunk(
    server_factory, make_pipeline
) -> None:
    synth = FakeSynthesizer(record=True, token_delay_s=0.01)
    server = server_factory(synthesizer=synth)
    service = make_service(server)
    harness = await make_pipeline(service)

    long_text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 6
    await harness.send(LLMFullResponseStartFrame())
    await harness.send(LLMTextFrame(long_text))
    await harness.send(LLMFullResponseEndFrame())
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSAudioRawFrame) for frame in frames)
    )
    interrupted_context = next(
        frame.context_id for frame in harness.downstream if isinstance(frame, TTSAudioRawFrame)
    )

    await harness.send(InterruptionFrame())
    marked = await harness.wait_down(
        lambda frames: any(isinstance(frame, InterruptionFrame) for frame in frames)
    )
    interrupt_index = next(
        index for index, frame in enumerate(marked) if isinstance(frame, InterruptionFrame)
    )
    stale_audio = [
        frame
        for frame in marked[interrupt_index + 1 :]
        if isinstance(frame, TTSAudioRawFrame) and frame.context_id == interrupted_context
    ]
    assert stale_audio == []
    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]

    await harness.send(TTSSpeakFrame("ਛੋਟਾ"))
    frames = await harness.wait_down(
        lambda current: any(isinstance(frame, TTSStoppedFrame) for frame in current)
    )
    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
    new_audio = frame_audio_bytes(frames[interrupt_index:])
    assert len(new_audio) // 2 == expected_samples("ਛੋਟਾ")
    assert [request.text for request in synth.requests] == [long_text.strip(), "ਛੋਟਾ"]


async def test_unknown_voice_error_surfaces_as_error_frame(server_factory, make_pipeline) -> None:
    server = server_factory()
    service = make_service(
        server, settings=PolyglotTTSService.Settings(voice="missing-voice", language="pa")
    )
    harness = await make_pipeline(service)

    await harness.send(TTSSpeakFrame(PROMPT))
    upstream = await harness.wait_up(
        lambda frames: any(isinstance(frame, ErrorFrame) for frame in frames)
    )
    errors = [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    assert any(
        "unknown_voice" in frame.error and "missing-voice" in frame.error for frame in errors
    )
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
    )


async def test_unsupported_language_error_surfaces_as_error_frame(
    server_factory, make_pipeline
) -> None:
    server = server_factory()
    service = make_service(
        server, settings=PolyglotTTSService.Settings(language="en", voice="default")
    )
    harness = await make_pipeline(service)

    await harness.send(TTSSpeakFrame(PROMPT))
    upstream = await harness.wait_up(
        lambda frames: any(isinstance(frame, ErrorFrame) for frame in frames)
    )
    errors = [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    assert any("unsupported_language" in frame.error and "en" in frame.error for frame in errors)
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
    )


async def test_settings_update_reaches_next_request(server_factory, make_pipeline) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    service = make_service(server)
    harness = await make_pipeline(service)

    await harness.send(
        TTSUpdateSettingsFrame(
            delta=PolyglotTTSService.Settings(
                voice="default", language=Language.UK_UA, system="base", seed=42
            )
        )
    )
    await harness.send(TTSSpeakFrame("Привіт світ"))
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
    )

    request = synth.requests[-1]
    assert request.language == "uk"
    assert request.voice_id == "default"
    assert request.system == "base"
    assert request.seed == 42


async def test_reconnects_after_connection_closes(server_factory, make_pipeline) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    service = make_service(server, reconnect_backoff_min_wait=0.01, reconnect_backoff_max_wait=0.02)
    harness = await make_pipeline(service)

    await speak_sentence(harness, PROMPT, stopped_count=1)
    old_websocket = service._websocket
    assert old_websocket is not None

    await old_websocket.close()
    deadline = asyncio.get_running_loop().time() + 5.0
    while asyncio.get_running_loop().time() < deadline:
        current = service._websocket
        if current is not None and current is not old_websocket and current.state is State.OPEN:
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("the service did not reconnect")

    await harness.send(TTSSpeakFrame("ਦੂਜਾ"))
    await harness.wait_down(
        lambda frames: sum(isinstance(frame, TTSStoppedFrame) for frame in frames) >= 2
    )
    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
    assert [request.text for request in synth.requests] == ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ।", "ਦੂਜਾ"]


async def test_connect_failure_surfaces_error(server_factory, make_pipeline) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    unused_url = f"ws://127.0.0.1:{port}"

    service = PolyglotTTSService(url=unused_url)
    harness = await make_pipeline(service)
    await harness.send(TTSSpeakFrame(PROMPT))
    upstream = await harness.wait_up(
        lambda frames: any(isinstance(frame, ErrorFrame) for frame in frames)
    )
    assert [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames)
    )


async def test_slow_stream_survives_short_stop_frame_timeout(server_factory, make_pipeline) -> None:
    synth = FakeSynthesizer(record=True, token_delay_s=0.04)
    server = server_factory(synthesizer=synth)
    service = make_service(server, stop_frame_timeout_s=0.02)
    harness = await make_pipeline(service)

    await harness.send(LLMFullResponseStartFrame())
    await harness.send(LLMTextFrame(PROMPT))
    await harness.send(LLMFullResponseEndFrame())
    await harness.wait_down(
        lambda frames: any(isinstance(frame, TTSStoppedFrame) for frame in frames),
        timeout=5.0,
    )

    audio = frame_audio_bytes(harness.downstream)
    assert len(audio) // 2 == expected_samples(synth.requests[-1].text)
    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
    assert sum(isinstance(frame, TTSStartedFrame) for frame in harness.downstream) == 1
    assert sum(isinstance(frame, TTSStoppedFrame) for frame in harness.downstream) == 1


async def test_connect_restarts_a_finished_receive_task(server_factory, make_pipeline) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    service = make_service(server, reconnect_on_error=False)
    harness = await make_pipeline(service)

    await speak_sentence(harness, PROMPT, stopped_count=1)
    old_task = service._receive_task
    assert old_task is not None
    old_websocket = service._websocket
    assert old_websocket is not None
    await old_websocket.close()
    await asyncio.wait_for(old_task, timeout=2.0)
    assert service._receive_task is old_task and old_task.done()

    await service._connect()
    assert service._is_websocket_open()
    assert (
        service._receive_task is not None
        and service._receive_task is not old_task
        and not service._receive_task.done()
    )

    await harness.send(TTSSpeakFrame("ਛੋਟਾ"))
    await harness.wait_down(
        lambda frames: sum(isinstance(frame, TTSStoppedFrame) for frame in frames) >= 2,
        timeout=2.0,
    )
    assert service._receive_task is not None and not service._receive_task.done()
    audio = frame_audio_bytes(harness.downstream)
    assert len(audio) // 2 == expected_samples(PROMPT) + expected_samples("ਛੋਟਾ")


async def test_long_text_is_split_into_requests(server_factory, make_pipeline) -> None:
    synth = FakeSynthesizer(record=True)
    server = server_factory(synthesizer=synth)
    service = make_service(server)
    harness = await make_pipeline(service)
    long_text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ " * 40
    assert len(long_text) > 400

    await speak_sentence(harness, long_text)

    assert len(synth.requests) >= 2
    assert all(len(request.text) <= 400 for request in synth.requests)
    assert not [frame for frame in harness.upstream if isinstance(frame, ErrorFrame)]
    audio = frame_audio_bytes(harness.downstream)
    assert len(audio) // 2 == sum(expected_samples(request.text) for request in synth.requests)
    text_frames = [frame for frame in harness.downstream if isinstance(frame, TTSTextFrame)]
    assert "".join(frame.text for frame in text_frames).strip() == long_text.strip()
    assert sum(isinstance(frame, TTSStartedFrame) for frame in harness.downstream) == 1
    assert sum(isinstance(frame, TTSStoppedFrame) for frame in harness.downstream) == 1
