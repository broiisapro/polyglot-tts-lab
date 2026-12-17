"""Spend guard for cloud runs.

Nothing may spend money unless the caller passed `--confirm-spend` and the
approvals file contains an `APPROVED cloud-spend <max USD>` line whose budget
covers the estimated cost. The approvals file defaults to
`.orchestration/lanes/APPROVALS.md`.
"""

from __future__ import annotations

import re
from pathlib import Path

DEFAULT_APPROVALS_PATH = Path(".orchestration") / "lanes" / "APPROVALS.md"
APPROVAL_PATTERN = re.compile(r"^APPROVED cloud-spend\s+(\d+(?:\.\d+)?)\s*$")
BUDGET_EPSILON = 1e-6


class SpendGuardError(ValueError):
    """Raised when a cloud run is not allowed to spend money."""


def approved_budget(approvals_path: str | Path = DEFAULT_APPROVALS_PATH) -> float | None:
    """The largest approved `cloud-spend` budget in the approvals file, if any."""
    path = Path(approvals_path)
    if not path.is_file():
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
    approvals_path: str | Path = DEFAULT_APPROVALS_PATH,
) -> float:
    """Validate `--confirm-spend` and the approval line; returns the budget."""
    if cost_usd < 0.0:
        raise SpendGuardError(f"estimated cost must be non-negative, got {cost_usd}")
    if not confirm_spend:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: pass --confirm-spend once the "
            "budget is approved"
        )
    path = Path(approvals_path)
    if not path.is_file():
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: no approvals file at {path}; "
            "add `APPROVED cloud-spend <max USD>`"
        )
    budget = approved_budget(path)
    if budget is None:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: {path} has no "
            "`APPROVED cloud-spend <max USD>` line"
        )
    if cost_usd > budget + BUDGET_EPSILON:
        raise SpendGuardError(
            f"refusing to spend {cost_usd:.2f} USD: estimated cost exceeds the "
            f"APPROVED cloud-spend budget of {budget:.2f} USD in {path}"
        )
    return budget
