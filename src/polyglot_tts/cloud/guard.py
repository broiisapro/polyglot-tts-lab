"""Spend guard for cloud runs.

Nothing may spend money unless the caller passed `--confirm-spend` and the
approvals file contains an `APPROVED cloud-spend <max USD>` line whose budget
covers the estimated cost. The approvals file path is read from the
`PTL_APPROVALS_FILE` environment variable; when the variable is unset or
empty there is no approval.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

APPROVALS_ENV_VAR = "PTL_APPROVALS_FILE"
DEFAULT_SPEND_LEDGER = Path("artifacts") / "cloud" / "spend_ledger.json"
DEFAULT_MAX_TIMEOUT_S = 12 * 3600
APPROVAL_PATTERN = re.compile(r"^APPROVED cloud-spend\s+(\d+(?:\.\d+)?)\s*$")
BUDGET_EPSILON = 1e-6


class SpendGuardError(ValueError):
    """Raised when a cloud run is not allowed to spend money."""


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
    if cost_usd < 0.0:
        raise SpendGuardError(f"estimated cost must be non-negative, got {cost_usd}")
    if spent_usd < 0.0:
        raise SpendGuardError(f"already-spent amount must be non-negative, got {spent_usd}")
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


def _load_ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "entries": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SpendGuardError(f"cannot read spend ledger {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise SpendGuardError(f"spend ledger {path} is malformed")
    return payload


def ledger_spent(ledger_path: str | Path = DEFAULT_SPEND_LEDGER) -> float:
    """Total already spent according to the JSON spend ledger (0 when absent)."""
    payload = _load_ledger(Path(ledger_path))
    total = 0.0
    for entry in payload["entries"]:
        if not isinstance(entry, dict) or "cost_usd" not in entry:
            raise SpendGuardError(f"spend ledger {ledger_path} has a malformed entry")
        total += float(entry["cost_usd"])
    return total


def record_spend(
    ledger_path: str | Path = DEFAULT_SPEND_LEDGER,
    *,
    lang: str,
    hours: float,
    cost_usd: float,
    provider: str = "",
    gpu: str = "",
) -> Path:
    """Append one spend entry to the gitignored JSON ledger and return its path."""
    if cost_usd < 0.0:
        raise ValueError(f"cost_usd must be non-negative, got {cost_usd}")
    path = Path(ledger_path)
    payload = _load_ledger(path)
    entries = list(payload["entries"])
    entries.append(
        {
            "lang": lang,
            "hours": float(hours),
            "cost_usd": float(cost_usd),
            "provider": provider,
            "gpu": gpu,
        }
    )
    document = {"schema_version": 1, "entries": entries}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def compute_timeout_seconds(
    *,
    remaining_budget_usd: float,
    gpu_usd_per_hour: float,
    max_timeout_s: int = DEFAULT_MAX_TIMEOUT_S,
) -> int:
    """Largest Modal timeout (seconds) the remaining budget can pay for."""
    if not math.isfinite(gpu_usd_per_hour) or gpu_usd_per_hour <= 0.0:
        raise ValueError(f"gpu_usd_per_hour must be positive, got {gpu_usd_per_hour}")
    if not math.isfinite(remaining_budget_usd) or remaining_budget_usd <= 0.0:
        raise ValueError(f"remaining_budget_usd must be positive, got {remaining_budget_usd}")
    limit_s = int(math.floor(remaining_budget_usd / gpu_usd_per_hour * 3600.0))
    if limit_s <= 0:
        raise ValueError("remaining budget is too small for one second of GPU time")
    return min(int(max_timeout_s), limit_s)
