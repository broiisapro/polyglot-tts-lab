"""Shared pytest configuration for the evaluation tests."""

from __future__ import annotations

from pathlib import Path

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the tests with real weights here unless `-m` names their marker.

    They load several GB and keep the GPU busy for minutes, so running a file or
    the whole folder shouldn't start them by accident.
    """
    if "model" in str(config.getoption("markexpr")).split():
        return
    skip = pytest.mark.skip(reason="loads real weights; ask for it with `pytest -m model`")
    for item in items:
        if Path(__file__).parent in item.path.parents and item.get_closest_marker("model"):
            item.add_marker(skip)
