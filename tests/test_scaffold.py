"""Trivial scaffold tests: the package imports and every subpackage exists."""

import importlib

import pytest

import polyglot_tts

SUBPACKAGES = ("data", "model", "train", "eval", "serve", "site", "mos", "text")


def test_version() -> None:
    assert polyglot_tts.__version__ == "0.1.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(f"polyglot_tts.{name}")
    assert module.__name__ == f"polyglot_tts.{name}"
