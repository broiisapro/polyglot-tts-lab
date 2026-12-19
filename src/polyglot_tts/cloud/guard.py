"""Spend guard for cloud runs.

Nothing may spend money unless the caller passed `--confirm-spend` and the
approvals file contains an `APPROVED cloud-spend <max USD>` line whose budget
covers the estimated cost. The approvals file path is read from the
`PTL_APPROVALS_FILE` environment variable; when the variable is unset or
empty there is no approval.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import tempfile
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

APPROVALS_ENV_VAR = "PTL_APPROVALS_FILE"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPEND_LEDGER = REPO_ROOT / "artifacts" / "cloud" / "spend_ledger.json"
DEFAULT_MAX_TIMEOUT_S = 12 * 3600
APPROVAL_PATTERN = re.compile(r"^APPROVED cloud-spend\s+(\d+(?:\.\d+)?)\s*$")
BUDGET_EPSILON = 1e-6


class SpendGuardError(ValueError):
    """Raised when a cloud run is not allowed to spend money."""


def _ledger_path(ledger_path: str | Path | None) -> Path:
    """Resolve an explicit ledger path or the repo-root anchored default."""
    return Path(ledger_path) if ledger_path is not None else Path(DEFAULT_SPEND_LEDGER)


@dataclass(frozen=True)
class SpendReservation:
    """A spend ledger reservation made before a cloud run starts."""

    entry_id: str
    timeout_s: int
    reserved_usd: float
    budget_usd: float
    spent_before_usd: float
    estimated_cost_usd: float


def _finite_non_negative(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise SpendGuardError(f"{label} must be a finite non-negative number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise SpendGuardError(
            f"{label} must be a finite non-negative number, got {value!r}"
        ) from error
    if not math.isfinite(number) or number < 0.0:
        raise SpendGuardError(f"{label} must be a finite non-negative number, got {value!r}")
    return number


def approvals_path_from_env() -> Path | None:
    """The approvals file named by `PTL_APPROVALS_FILE`, or None when unset."""
    value = os.environ.get(APPROVALS_ENV_VAR, "").strip()
    return Path(value) if value else None


def approved_budget(approvals_path: str | Path | None = None) -> float | None:
    """The largest approved `cloud-spend` budget in the approvals file, if any."""
    path = Path(approvals_path) if approvals_path is not None else approvals_path_from_env()
    if path is None or not path.is_file():
        return None
    budgets: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = APPROVAL_PATTERN.match(line.strip())
        if match:
            budgets.append(float(match.group(1)))
    return max(budgets) if budgets else None


def require_spend_approval(
    cost_usd: float,
    *,
    confirm_spend: bool,
    approvals_path: str | Path | None = None,
    spent_usd: float = 0.0,
) -> float:
    """Validate `--confirm-spend`, the approval line and cumulative spend."""
    cost = _finite_non_negative(cost_usd, "estimated cost")
    spent = _finite_non_negative(spent_usd, "already-spent amount")
    cost_usd = cost
    spent_usd = spent
    if not confirm_spend:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: pass --confirm-spend once the "
            "budget is approved"
        )
    path = Path(approvals_path) if approvals_path is not None else approvals_path_from_env()
    if path is None:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: set {APPROVALS_ENV_VAR} to the "
            "approvals file containing `APPROVED cloud-spend <max USD>`"
        )
    if not path.is_file():
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: approvals file not found at {path}; "
            "add `APPROVED cloud-spend <max USD>`"
        )
    budget = approved_budget(path)
    if budget is None:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: {path} has no "
            "`APPROVED cloud-spend <max USD>` line"
        )
    remaining = budget - spent_usd
    if cost_usd > remaining + BUDGET_EPSILON:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: estimated cost exceeds the "
            f"remaining APPROVED cloud-spend budget of {remaining:.2f} USD "
            f"(spent {spent_usd:.2f}, approved {budget:.2f}) in {path}"
        )
    return budget


def _validate_ledger_entries(entries: list[Any], path: Path) -> None:
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or "cost_usd" not in entry:
            raise SpendGuardError(f"spend ledger {path} has a malformed entry")
        _finite_non_negative(entry["cost_usd"], f"spend ledger {path} entry {index} cost_usd")
        if "hours" in entry:
            _finite_non_negative(entry["hours"], f"spend ledger {path} entry {index} hours")


def _load_ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "entries": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SpendGuardError(f"cannot read spend ledger {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise SpendGuardError(f"spend ledger {path} is malformed")
    _validate_ledger_entries(payload["entries"], path)
    return payload


def _write_ledger(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                pass
        raise


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def _ledger_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    with _thread_lock_for(lock_path):
        with lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def ledger_spent(ledger_path: str | Path | None = None) -> float:
    """Total already spent or reserved according to the JSON spend ledger (0 when absent)."""
    payload = _load_ledger(_ledger_path(ledger_path))
    return sum(float(entry["cost_usd"]) for entry in payload["entries"])


def record_spend(
    ledger_path: str | Path | None = None,
    *,
    lang: str,
    hours: float,
    cost_usd: float,
    provider: str = "",
    gpu: str = "",
) -> Path:
    """Append one spend entry to the gitignored JSON ledger and return its path."""
    hours_value = _finite_non_negative(hours, "hours")
    cost = _finite_non_negative(cost_usd, "cost_usd")
    path = _ledger_path(ledger_path)
    with _ledger_lock(path):
        payload = _load_ledger(path)
        entries = list(payload["entries"])
        entries.append(
            {
                "lang": lang,
                "hours": hours_value,
                "cost_usd": cost,
                "provider": provider,
                "gpu": gpu,
            }
        )
        _write_ledger(path, {"schema_version": 1, "entries": entries})
    return path


def reserve_spend(
    ledger_path: str | Path | None = None,
    *,
    lang: str,
    hours: float,
    estimated_cost_usd: float,
    gpu_usd_per_hour: float,
    provider: str = "",
    gpu: str = "",
    confirm_spend: bool,
    approvals_path: str | Path | None = None,
    max_timeout_s: int = DEFAULT_MAX_TIMEOUT_S,
) -> SpendReservation:
    """Validate approval and write a timeout-priced reservation under a file lock."""
    hours_value = _finite_non_negative(hours, "hours")
    estimate = _finite_non_negative(estimated_cost_usd, "estimated cost")
    path = _ledger_path(ledger_path)
    with _ledger_lock(path):
        payload = _load_ledger(path)
        entries = list(payload["entries"])
        spent = sum(float(entry["cost_usd"]) for entry in entries)
        budget = require_spend_approval(
            estimate,
            confirm_spend=confirm_spend,
            approvals_path=approvals_path,
            spent_usd=spent,
        )
        remaining = budget - spent
        timeout_s = compute_timeout_seconds(
            remaining_budget_usd=remaining,
            gpu_usd_per_hour=gpu_usd_per_hour,
            estimated_cost_usd=estimate,
            max_timeout_s=max_timeout_s,
        )
        reserved = timeout_s / 3600.0 * float(gpu_usd_per_hour)
        if reserved > remaining:
            reserved = remaining
        entry_id = uuid.uuid4().hex
        entries.append(
            {
                "id": entry_id,
                "lang": lang,
                "hours": hours_value,
                "cost_usd": reserved,
                "reserved_usd": reserved,
                "timeout_s": timeout_s,
                "gpu_usd_per_hour": float(gpu_usd_per_hour),
                "provider": provider,
                "gpu": gpu,
                "status": "reserved",
            }
        )
        _write_ledger(path, {"schema_version": 1, "entries": entries})
    return SpendReservation(
        entry_id=entry_id,
        timeout_s=timeout_s,
        reserved_usd=reserved,
        budget_usd=budget,
        spent_before_usd=spent,
        estimated_cost_usd=estimate,
    )


def reconcile_spend(
    ledger_path: str | Path | None,
    entry_id: str,
    *,
    actual_cost_usd: float | None = None,
    failed: bool = False,
) -> Path:
    """Settle a reservation: mark spent with actual cost, or failed keeping reserve."""
    actual: float | None = None
    if actual_cost_usd is not None:
        actual = _finite_non_negative(actual_cost_usd, "actual cost")
    path = _ledger_path(ledger_path)
    with _ledger_lock(path):
        payload = _load_ledger(path)
        entries = list(payload["entries"])
        for index, entry in enumerate(entries):
            if isinstance(entry, dict) and entry.get("id") == entry_id:
                updated = dict(entry)
                if actual is None:
                    updated["status"] = "failed"
                else:
                    updated["cost_usd"] = actual
                    updated["status"] = "failed" if failed else "spent"
                entries[index] = updated
                _write_ledger(path, {"schema_version": 1, "entries": entries})
                return path
        raise SpendGuardError(f"spend reservation {entry_id!r} not found in ledger {path}")


def compute_timeout_seconds(
    *,
    remaining_budget_usd: float,
    gpu_usd_per_hour: float,
    estimated_cost_usd: float | None = None,
    max_timeout_s: int = DEFAULT_MAX_TIMEOUT_S,
) -> int:
    """Largest Modal timeout (seconds) the remaining budget can pay for.

    With `estimated_cost_usd`, cap the run at `min(remaining, estimate * 1.25)`
    so a failure cannot burn the whole approved remainder unnecessarily.
    """
    if not math.isfinite(gpu_usd_per_hour) or gpu_usd_per_hour <= 0.0:
        raise ValueError(f"gpu_usd_per_hour must be finite and positive, got {gpu_usd_per_hour}")
    if not math.isfinite(remaining_budget_usd) or remaining_budget_usd <= 0.0:
        raise ValueError(
            f"remaining_budget_usd must be finite and positive, got {remaining_budget_usd}"
        )
    spendable_usd = remaining_budget_usd
    if estimated_cost_usd is not None:
        estimate = _finite_non_negative(estimated_cost_usd, "estimated_cost_usd")
        spendable_usd = min(spendable_usd, estimate * 1.25)
    if spendable_usd <= 0.0:
        raise ValueError("remaining budget is too small for one second of GPU time")
    limit_s = int(math.floor(spendable_usd / gpu_usd_per_hour * 3600.0))
    if limit_s <= 0:
        raise ValueError("remaining budget is too small for one second of GPU time")
    return min(int(max_timeout_s), limit_s)
