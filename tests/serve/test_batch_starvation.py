"""Older waiting jobs of another language must not be starved by admission."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from polyglot_tts.serve.engine import Engine
from polyglot_tts.types import SynthRequest
from tests.serve.test_continuous_batching import GatedAdmissionFake


async def test_older_other_language_job_starts_before_later_same_language_stream() -> None:
    synth = GatedAdmissionFake()
    engine = Engine(synth, batching=2)
    await engine.start()
    try:
        blocker = SynthRequest(text="pa blocker " + "a" * 80, language="pa")
        ta = SynthRequest(text="ta job", language="ta")
        later = [SynthRequest(text=f"pa later {index}", language="pa") for index in range(6)]
        jobs = [await engine.submit(blocker)]
        assert await asyncio.to_thread(synth.entered.wait, 5.0)
        jobs.append(await engine.submit(ta))
        for request in later:
            jobs.append(await engine.submit(request))
        synth.release.set()

        async def consume(job: Any) -> list[np.ndarray[Any, Any]]:
            return [chunk async for chunk in job.stream()]

        results = await asyncio.gather(*(consume(job) for job in jobs))
        assert all(results)
        batch_texts = [[req.text for req in batch] for batch in synth.batches]
        assert batch_texts[0] == [blocker.text]
        assert batch_texts[1] == [ta.text]
        later_texts = [req.text for req in later]
        assert sorted(text for batch in batch_texts[2:] for text in batch) == sorted(later_texts)
    finally:
        await engine.stop()
