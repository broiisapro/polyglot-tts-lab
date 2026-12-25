"""Single-worker inference engine for the TTS server.

One dedicated thread owns the synthesizer. Requests enter a bounded
``asyncio.Queue``; a full queue raises :class:`BusyError` immediately instead
of waiting. The worker iterates ``StreamingSynthesizer.stream()`` and hands
chunks back to the event loop with ``call_soon_threadsafe``, so no model call
ever runs on the event loop thread or on more than one thread. Cancelling a
job sets an event that the worker checks after every chunk, then it closes
the generator and drops at most one extra chunk of work.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from polyglot_tts.config import DEFAULT_REPETITION_STOP
from polyglot_tts.errors import PolyglotTTSError
from polyglot_tts.types import FloatArray, StreamingSynthesizer, SynthRequest, SynthResult

DEFAULT_QUEUE_DEPTH = 32
DEFAULT_BATCHING = 1
MAX_BATCHING = 4
DEFAULT_FIRST_CHUNK_TOKENS = 25
DEFAULT_CHUNK_TOKENS = 50
DEFAULT_START_TIMEOUT_S = 60.0
DEFAULT_STOP_TIMEOUT_S = 30.0
WORKER_THREAD_NAME = "polyglot-tts-worker"

type QueueItem = FloatArray | SynthResult | BaseException | None
type JobCallback = Callable[[Any], None]


class BusyError(PolyglotTTSError):
    """Raised when the engine queue is full and the request must not wait."""


@dataclass(frozen=True)
class JobStats:
    """Measurements the worker collected for one completed request."""

    ttfa_ms: int
    rtf: float
    audio_s: float
    compute_s: float


class EngineJob:
    """One queued unit of work plus its results channel."""

    def __init__(self, request: SynthRequest) -> None:
        self.request = request
        self.started = threading.Event()
        self.enqueued_at = 0.0
        self.stats: JobStats | None = None
        self.items: asyncio.Queue[QueueItem] = asyncio.Queue()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Ask the worker to stop this request (thread-safe)."""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        """Whether cancellation has been requested or the consumer left."""
        return self._cancel.is_set()

    def _deliver(self, item: QueueItem) -> None:
        """Enqueue one result item; runs on the event loop thread."""
        self.items.put_nowait(item)

    async def next_item(self) -> QueueItem:
        """Await the next result item: a chunk, an error, or ``None`` (end).

        Cancelling this await is safe and loses no item, which lets the
        server race it against control messages on the same event loop.
        """
        return await self.items.get()

    def _complete(self, stats: JobStats | None) -> None:
        """Store stats and terminate the results channel; event loop thread."""
        self.stats = stats
        self.items.put_nowait(None)

    def _fail(self, error: BaseException) -> None:
        """Deliver an exception to the consumer; event loop thread."""
        self.items.put_nowait(error)


class StreamJob(EngineJob):
    """A queued streaming synthesis request."""

    def __init__(
        self,
        request: SynthRequest,
        first_chunk_tokens: int = DEFAULT_FIRST_CHUNK_TOKENS,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    ) -> None:
        super().__init__(request)
        self.first_chunk_tokens = first_chunk_tokens
        self.chunk_tokens = chunk_tokens

    async def stream(self) -> AsyncGenerator[FloatArray, None]:
        """Yield audio chunks until the request ends.

        Closing this iterator (a ``break`` in ``async for``, ``aclose()`` or
        garbage collection) cancels the underlying worker job.
        """
        try:
            while True:
                item = await self.items.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, SynthResult):
                    raise RuntimeError("streaming job delivered an offline result")
                yield item
        finally:
            self.cancel()


class SynthJob(EngineJob):
    """A queued offline synthesis request."""

    async def result(self) -> SynthResult:
        """Wait for the worker's result, re-raising any worker error."""
        item = await self.items.get()
        if item is None:
            raise RuntimeError("offline job completed without a result")
        if isinstance(item, BaseException):
            raise item
        if not isinstance(item, SynthResult):
            raise RuntimeError("offline job delivered a chunk")
        return item


class BatchUpdateLike(Protocol):
    """One update returned by a batch-capable synthesizer session."""

    index: int
    chunks: tuple[FloatArray, ...]
    finished: bool
    error: Exception | None


class BatchSessionLike(Protocol):
    """A batch-capable streaming session returned by ``start_batch``."""

    @property
    def has_active(self) -> bool: ...

    def step(self) -> list[BatchUpdateLike]: ...

    def cancel(self, index: int) -> None: ...

    def close(self) -> None: ...


class _JobQueue:
    """Thread-safe bounded FIFO shared by the event loop and worker thread."""

    def __init__(self, maxsize: int) -> None:
        self._maxsize = maxsize
        self._items: deque[EngineJob | None] = deque()
        self._condition = threading.Condition()

    def put_nowait(self, job: EngineJob) -> bool:
        dropped: list[EngineJob] = []
        with self._condition:
            kept: deque[EngineJob | None] = deque()
            for item in self._items:
                if isinstance(item, EngineJob) and item.cancelled and not item.started.is_set():
                    dropped.append(item)
                else:
                    kept.append(item)
            self._items = kept
            if len(self._items) >= self._maxsize:
                accepted = False
            else:
                self._items.append(job)
                self._condition.notify()
                accepted = True
        for item in dropped:
            if isinstance(item, StreamJob):
                item._complete(None)
            else:
                item._fail(RuntimeError("request cancelled"))
        return accepted

    def put_sentinel(self) -> None:
        with self._condition:
            self._items.append(None)
            self._condition.notify()

    def close(self) -> list[EngineJob]:
        """Clear queued work, append the shutdown sentinel and return queued jobs."""
        with self._condition:
            queued = [item for item in self._items if isinstance(item, EngineJob)]
            self._items.clear()
            self._items.append(None)
            self._condition.notify_all()
        return queued

    def get(self) -> EngineJob | None:
        with self._condition:
            while not self._items:
                self._condition.wait()
            return self._items.popleft()

    def take_compatible(
        self,
        anchor: StreamJob,
        limit: int,
        *,
        key: Callable[[StreamJob], Any],
    ) -> list[StreamJob]:
        """Remove up to ``limit`` compatible jobs from the FIFO prefix.

        Scanning stops at the first incompatible queued job (another language,
        system, chunk schedule, offline request or shutdown sentinel), which
        stays ahead of all later jobs for the next batch. This prevents an
        actively topped-up batch from skipping an older waiting language.
        """
        if limit <= 0:
            return []
        anchor_key = key(anchor)
        selected: list[StreamJob] = []
        remaining: deque[EngineJob | None] = deque()
        stopped = False
        with self._condition:
            for item in self._items:
                if (
                    not stopped
                    and len(selected) < limit
                    and isinstance(item, StreamJob)
                    and key(item) == anchor_key
                ):
                    selected.append(item)
                    continue
                stopped = True
                remaining.append(item)
            self._items = remaining
        return selected


class Engine:
    """A bounded-queue, single-worker wrapper around one synthesizer."""

    def __init__(
        self,
        synthesizer: StreamingSynthesizer,
        *,
        queue_depth: int = DEFAULT_QUEUE_DEPTH,
        batching: int = DEFAULT_BATCHING,
        start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
        stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
    ) -> None:
        if queue_depth < 1:
            raise ValueError("queue_depth must be positive")
        if batching < 1 or batching > MAX_BATCHING:
            raise ValueError(f"batching must be between 1 and {MAX_BATCHING}")
        self._synth = synthesizer
        self._queue_depth = queue_depth
        self._batching = int(batching)
        start_batch = getattr(synthesizer, "start_batch", None)
        self._start_batch: Callable[..., Any] | None = (
            start_batch if callable(start_batch) else None
        )
        self._mixes_languages = bool(getattr(synthesizer, "mixes_languages", False))
        self._start_timeout_s = start_timeout_s
        self._stop_timeout_s = stop_timeout_s
        self._sample_rate = int(synthesizer.sample_rate)
        self._jobs: _JobQueue | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self._stopping = threading.Event()
        self._active_lock = threading.Lock()
        self._active_jobs: set[EngineJob] = set()
        self._error: BaseException | None = None
        self._languages: tuple[str, ...] = ()
        self._voices: tuple[str, ...] = ()

    def _batch_key(self, job: StreamJob) -> tuple[object, ...]:
        """Requests with the same key can share a batch."""
        chunks = (job.first_chunk_tokens, job.chunk_tokens)
        if self._mixes_languages:
            return chunks
        return (job.request.language, job.request.system, *chunks)

    @property
    def sample_rate(self) -> int:
        """Output sample rate; read from the synthesizer at construction."""
        return self._sample_rate

    @property
    def batching(self) -> int:
        """Maximum compatible requests advanced together per decoding step."""
        return self._batching

    @property
    def watermarked(self) -> bool:
        """Whether the synthesizer watermarks its output."""
        return bool(getattr(self._synth, "watermarked", False))

    @property
    def repetition_stop(self) -> int | str:
        """The repetition-stop rule reported by the synthesizer."""
        return cast(int | str, getattr(self._synth, "repetition_stop", DEFAULT_REPETITION_STOP))

    @property
    def decoder(self) -> str:
        """What runs the speech transformer; only MLX can mix languages in a batch."""
        if self._batching > 1 and self._start_batch is not None and not self._mixes_languages:
            return "torch"
        return str(getattr(self._synth, "decoder", "torch"))

    @property
    def queue_depth(self) -> int:
        """Maximum number of queued (not running) requests."""
        return self._queue_depth

    def languages(self) -> list[str]:
        """Language codes, cached from the worker thread at start."""
        return list(self._languages)

    def voices(self) -> list[str]:
        """Voice ids, cached from the worker thread at start."""
        return list(self._voices)

    async def start(self) -> None:
        """Start the worker thread and wait until it has met the synth."""
        if self._thread is not None:
            raise RuntimeError("engine already started")
        self._loop = asyncio.get_running_loop()
        self._jobs = _JobQueue(self._queue_depth)
        self._stopped.clear()
        self._stopping.clear()
        with self._active_lock:
            self._active_jobs.clear()
        self._thread = threading.Thread(target=self._run, name=WORKER_THREAD_NAME, daemon=True)
        self._thread.start()
        ready = await asyncio.to_thread(self._ready.wait, self._start_timeout_s)
        if not ready:
            raise RuntimeError(f"engine worker did not start within {self._start_timeout_s} s")
        if self._error is not None:
            raise self._error

    async def stop(self) -> None:
        """Stop the worker thread, cancelling queued and in-flight jobs."""
        jobs = self._jobs
        if jobs is None or self._thread is None:
            return
        queued = jobs.close()
        with self._active_lock:
            self._stopping.set()
            active = list(self._active_jobs)
        for job in queued:
            job.cancel()
            if isinstance(job, SynthJob):
                job._fail(RuntimeError("engine stopped"))
            else:
                job._complete(None)
        for job in active:
            job.cancel()
        await asyncio.to_thread(self._stopped.wait, self._stop_timeout_s)
        self._jobs = None
        self._loop = None
        self._thread = None

    async def submit(
        self,
        request: SynthRequest,
        *,
        first_chunk_tokens: int = DEFAULT_FIRST_CHUNK_TOKENS,
        chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    ) -> StreamJob:
        """Queue a streaming request; raises :class:`BusyError` if full."""
        job = StreamJob(request, first_chunk_tokens, chunk_tokens)
        self._enqueue(job)
        return job

    async def synthesize(self, request: SynthRequest) -> SynthResult:
        """Queue an offline request; raises :class:`BusyError` if full."""
        job = self.submit_offline(request)
        try:
            return await job.result()
        finally:
            job.cancel()

    def submit_offline(self, request: SynthRequest) -> SynthJob:
        """Queue an offline request; cancelling it before it starts drops it."""
        job = SynthJob(request)
        self._enqueue(job)
        return job

    def _enqueue(self, job: EngineJob) -> None:
        jobs = self._jobs
        if jobs is None or self._thread is None:
            raise RuntimeError("engine is not running")
        job.enqueued_at = time.perf_counter()
        if not jobs.put_nowait(job):
            raise BusyError(f"engine queue is full (depth {self._queue_depth})")

    # --- worker thread only from here on ---

    def _run(self) -> None:
        try:
            self._languages = tuple(self._synth.languages())
            self._voices = tuple(self._synth.voices())
        except BaseException as exc:  # noqa: BLE001 - reported to start()
            self._error = exc
        finally:
            self._ready.set()
        if self._error is None:
            try:
                self._work()
            except BaseException as exc:  # noqa: BLE001 - worker must not crash silently
                self._error = exc
        self._stopped.set()

    def _claim(self, jobs: Sequence[EngineJob]) -> bool:
        """Mark jobs active unless shutdown has already begun."""
        with self._active_lock:
            if self._stopping.is_set():
                return False
            self._active_jobs.update(jobs)
            return True

    def _release(self, jobs: Sequence[EngineJob]) -> None:
        with self._active_lock:
            for job in jobs:
                self._active_jobs.discard(job)

    def _abort_claimed(self, job: EngineJob) -> None:
        """Finish a job that was queued when shutdown started."""
        job.cancel()
        if isinstance(job, SynthJob):
            self._post(job._fail, RuntimeError("engine stopped"))
        else:
            self._post(job._complete, None)

    def _work(self) -> None:
        loop = self._loop
        jobs = self._jobs
        assert loop is not None and jobs is not None
        while True:
            try:
                job = jobs.get()
            except (RuntimeError, concurrent.futures.CancelledError):
                break
            if job is None:
                break
            if isinstance(job, StreamJob):
                if self._batching > 1 and self._start_batch is not None:
                    batch = [
                        job,
                        *jobs.take_compatible(job, self._batching - 1, key=self._batch_key),
                    ]
                    if not self._claim(batch):
                        for member in batch:
                            self._abort_claimed(member)
                        continue
                    try:
                        self._run_batch(batch)
                    finally:
                        self._release(batch)
                else:
                    if not self._claim([job]):
                        self._abort_claimed(job)
                        continue
                    try:
                        self._run_stream(job)
                    finally:
                        self._release([job])
            elif isinstance(job, SynthJob):
                if not self._claim([job]):
                    self._abort_claimed(job)
                    continue
                try:
                    self._run_synth(job)
                finally:
                    self._release([job])
            else:  # pragma: no cover - guarded by construction
                raise RuntimeError(f"unsupported job type: {type(job).__name__}")

    def _run_batch(self, jobs: Sequence[StreamJob]) -> None:
        queue = self._jobs
        assert queue is not None
        for job in jobs:
            job.started.set()
        pending: list[StreamJob] = []
        for job in jobs:
            if job.cancelled:
                self._post(job._complete, None)
            else:
                pending.append(job)
        if not pending:
            return
        assert self._start_batch is not None
        first_chunk_tokens = pending[0].first_chunk_tokens
        chunk_tokens = pending[0].chunk_tokens
        start = functools.partial(
            self._start_batch, first_chunk_tokens=first_chunk_tokens, chunk_tokens=chunk_tokens
        )
        joining: list[StreamJob] = []
        try:
            session: Any = start([job.request for job in pending])
        except Exception:
            # One refused request must not take the batch apart: begin with the
            # first that can start and let the others join it.
            session = None
            joining, pending = pending, []
            while session is None and joining:
                job = joining.pop(0)
                try:
                    session = start([job.request])
                    pending = [job]
                except Exception as exc:
                    self._post(job._fail, exc)
                    self._release([job])
            if session is None:
                return
        slot_ids = list(getattr(session, "slot_ids", range(len(pending))))
        if len(slot_ids) != len(pending):
            slot_ids = list(range(len(pending)))
        jobs_by_slot: dict[int, StreamJob] = {}
        job_state: dict[int, dict[str, Any]] = {}

        def register(slot: int, job: StreamJob, started_at: float) -> None:
            jobs_by_slot[slot] = job
            job_state[slot] = {
                "started": started_at,
                "first_chunk_at": None,
                "samples": 0,
            }
            job.started.set()

        started = time.perf_counter()
        for slot, job in zip(slot_ids, pending, strict=True):
            register(slot, job, started)

        def finish_job(slot: int, *, completed: bool, error: Exception | None = None) -> None:
            job = jobs_by_slot.pop(slot, None)
            state = job_state.pop(slot, None)
            if job is None or state is None:
                return
            if completed:
                finished_at = time.perf_counter()
                compute_s = max(0.0, finished_at - float(state["started"]))
                audio_s = state["samples"] / self._sample_rate if self._sample_rate else 0.0
                first = state["first_chunk_at"]
                stats = JobStats(
                    ttfa_ms=(
                        0
                        if first is None
                        else max(
                            0,
                            int(round((float(first) - job.enqueued_at) * 1000.0)),
                        )
                    ),
                    rtf=(compute_s / audio_s) if audio_s > 0 else 0.0,
                    audio_s=audio_s,
                    compute_s=compute_s,
                )
                self._post(job._complete, stats)
            elif error is not None:
                self._post(job._fail, error)
            else:
                self._post(job._complete, None)
            self._release([job])

        def process_update(update: Any) -> None:
            slot = int(update.index)
            job = jobs_by_slot.get(slot)
            state = job_state.get(slot)
            if job is None or state is None:
                return
            if job.cancelled:
                with contextlib.suppress(Exception):
                    session.cancel(slot)
                finish_job(slot, completed=False)
                return
            if update.error is not None:
                finish_job(slot, completed=False, error=update.error)
                return
            for chunk in update.chunks:
                if state["first_chunk_at"] is None:
                    state["first_chunk_at"] = time.perf_counter()
                state["samples"] += int(chunk.shape[0])
                self._post(job._deliver, chunk)
            if update.finished:
                finish_job(slot, completed=True)

        anchor = pending[0]
        raw_admit = getattr(session, "admit", None)
        admit_fn: Callable[[SynthRequest], Any] | None = raw_admit if callable(raw_admit) else None

        def admit(candidates: Sequence[StreamJob]) -> None:
            assert admit_fn is not None
            for candidate in candidates:
                if candidate.cancelled:
                    self._post(candidate._complete, None)
                    self._release([candidate])
                    continue
                try:
                    update = admit_fn(candidate.request)
                except BaseException as exc:  # noqa: BLE001
                    self._post(candidate._fail, exc)
                    self._release([candidate])
                    continue
                slot = int(getattr(update, "index", -1))
                register(slot, candidate, time.perf_counter())
                process_update(update)

        try:
            if admit_fn is not None:
                admit(joining)
                joining = []
            while jobs_by_slot:
                for slot in list(jobs_by_slot):
                    if jobs_by_slot[slot].cancelled:
                        with contextlib.suppress(Exception):
                            session.cancel(slot)
                        finish_job(slot, completed=False)
                if not jobs_by_slot:
                    break
                if admit_fn is not None and bool(getattr(session, "accepting_admissions", True)):
                    capacity = self._batching - len(jobs_by_slot)
                    if capacity > 0:
                        candidates = queue.take_compatible(anchor, capacity, key=self._batch_key)
                        if candidates:
                            if not self._claim(candidates):
                                for member in candidates:
                                    self._abort_claimed(member)
                            else:
                                admit(candidates)
                if not jobs_by_slot:
                    break
                if not session.has_active:
                    break
                updates = session.step()
                for update in updates:
                    process_update(update)
        except BaseException as exc:  # noqa: BLE001 - forwarded to every active job
            for slot, job in list(jobs_by_slot.items()):
                self._post(job._fail, exc)
                self._release([job])
                job_state.pop(slot, None)
            jobs_by_slot.clear()
        finally:
            with contextlib.suppress(Exception):
                session.close()
            for slot, job in list(jobs_by_slot.items()):
                self._post(
                    job._fail,
                    RuntimeError("batch ended before the request finished"),
                )
                self._release([job])
                job_state.pop(slot, None)
            jobs_by_slot.clear()
        for job in joining:  # only when the session can't admit anyone
            self._run_stream(job)

    def _run_stream(self, job: StreamJob) -> None:
        job.started.set()
        if job.cancelled:
            self._post(job._complete, None)
            return
        started = time.perf_counter()
        first_chunk_at: float | None = None
        samples = 0
        try:
            generator = self._synth.stream(job.request, job.first_chunk_tokens, job.chunk_tokens)
            try:
                for chunk in generator:
                    if job.cancelled:
                        break
                    now = time.perf_counter()
                    if first_chunk_at is None:
                        first_chunk_at = now
                    samples += int(chunk.shape[0])
                    self._post(job._deliver, chunk)
            finally:
                close = getattr(generator, "close", None)
                if callable(close):
                    close()
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            self._post(job._fail, exc)
            return
        if job.cancelled:
            self._post(job._complete, None)
            return
        finished = time.perf_counter()
        compute_s = finished - started
        audio_s = samples / self._sample_rate if self._sample_rate else 0.0
        stats = JobStats(
            ttfa_ms=(
                0
                if first_chunk_at is None
                else max(0, int(round((first_chunk_at - job.enqueued_at) * 1000.0)))
            ),
            rtf=(compute_s / audio_s) if audio_s > 0 else 0.0,
            audio_s=audio_s,
            compute_s=compute_s,
        )
        self._post(job._complete, stats)

    def _run_synth(self, job: SynthJob) -> None:
        job.started.set()
        if job.cancelled:
            self._post(job._fail, RuntimeError("request cancelled"))
            return
        try:
            result = self._synth.synthesize(job.request)
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            self._post(job._fail, exc)
            return
        self._post(job._deliver, result)
        self._post(job._complete, None)

    def _post(self, callback: JobCallback, argument: object) -> None:
        """Call a job callback on the event loop thread, tolerating shutdown."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(callback, argument)
