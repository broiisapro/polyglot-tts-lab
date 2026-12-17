"""Pipecat send-failure and cancellation-slot regression tests."""

from __future__ import annotations

import asyncio

import pytest
from pipecat.frames.frames import ErrorFrame, TTSSpeakFrame, TTSStoppedFrame
from pipecat_polyglot_tts import PolyglotTTSService

from polyglot_tts.fakes import FakeSynthesizer

PROMPT = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ।"


async def test_send_error_reports_exactly_one_upstream_error_frame(
    server_factory, make_pipeline, monkeypatch
) -> None:
    server = server_factory(synthesizer=FakeSynthesizer(record=True))
    service = PolyglotTTSService(url=server.base_url)

    async def failing_send(payload: dict[str, object]) -> None:
        raise ConnectionError("send boom")

    monkeypatch.setattr(service, "_send_json", failing_send)
    harness = await make_pipeline(service)
    await harness.send(TTSSpeakFrame(PROMPT))
    await harness.wait_down(lambda frames: any(isinstance(f, TTSStoppedFrame) for f in frames))
    await harness.close()

    errors = [
        frame
        for frame in harness.upstream
        if isinstance(frame, ErrorFrame) and "send boom" in frame.error
    ]
    assert len(errors) == 1
    assert "send error" in errors[0].error


async def test_send_error_reports_once_without_yielding_error_frame(monkeypatch) -> None:
    service = PolyglotTTSService()
    await service.create_audio_context("ctx-1")

    async def failing_send(payload: dict[str, object]) -> None:
        raise ConnectionError("send boom")

    async def fake_push_error(
        *, error_msg: str, exception: BaseException | None = None, **kwargs: object
    ) -> None:
        recorded.append(error_msg)

    recorded: list[str] = []
    monkeypatch.setattr(service, "_is_websocket_open", lambda: True)
    monkeypatch.setattr(service, "_send_json", failing_send)
    monkeypatch.setattr(service, "push_error", fake_push_error)

    yielded = [frame async for frame in service.run_tts("boom", "ctx-1")]

    assert recorded == [f"{service}: send error: send boom"]
    assert yielded == []


async def first_item(service: PolyglotTTSService, text: str, context_id: str) -> object:
    async for item in service.run_tts(text, context_id):
        return item
    return "EMPTY"


async def test_cancellation_during_send_releases_request_slot(monkeypatch) -> None:
    service = PolyglotTTSService()
    await service.create_audio_context("ctx-1")
    send_started = asyncio.Event()
    release = asyncio.Event()
    sent: list[dict[str, object]] = []

    async def fake_send(payload: dict[str, object]) -> None:
        sent.append(payload)
        if len(sent) == 1:
            send_started.set()
            await release.wait()

    monkeypatch.setattr(service, "_is_websocket_open", lambda: True)
    monkeypatch.setattr(service, "_send_json", fake_send)

    first_task = asyncio.create_task(first_item(service, "first", "ctx-1"))
    await asyncio.wait_for(send_started.wait(), timeout=2.0)
    first_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_task
    assert service._active_request is None

    await service.create_audio_context("ctx-2")
    result = await asyncio.wait_for(first_item(service, "second", "ctx-2"), timeout=1.0)
    assert result is None
    assert [payload["text"] for payload in sent] == ["first", "second"]
