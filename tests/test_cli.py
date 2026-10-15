"""Tests that the CLI tree is complete and every stub exits 2."""

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app

runner = CliRunner()

GROUPS = ("data", "model", "train", "eval", "serve", "site", "mos")
TOP_LEVEL_COMMANDS = ("doctor", "smoke", "report", "say", "bench")

GROUP_COMMANDS: dict[str, tuple[str, ...]] = {
    "data": ("fetch-fleurs", "prep-cv", "build", "leakage-check", "stats"),
    "model": ("extend-tokenizer",),
    "train": ("precompute",),
    "eval": (),
    "serve": (),
    "site": ("render-audio", "build", "check"),
    "mos": ("kit", "aggregate"),
}

# Only commands that are still stubs. A command moves out of this list in the
# PR that implements it, where its own tests take over.
STUB_INVOCATIONS: list[list[str]] = [
    ["data", "prep-cv", "--lang", "uk", "--archive", "/tmp/cv-archive"],
    ["data", "build", "--lang", "pa"],
    ["data", "leakage-check", "--fixtures"],
    ["data", "stats"],
    ["model", "extend-tokenizer"],
    ["train", "precompute", "--lang", "pa"],
    ["train", "--config", "configs/train/pa.yaml"],
    ["train", "--config", "configs/train/pa.yaml", "--resume"],
    ["eval", "--lang", "pa", "--systems", "gt,base,ft"],
    ["serve", "--host", "127.0.0.1", "--port", "8123"],
    ["site", "render-audio"],
    ["site", "build"],
    ["site", "check"],
    ["mos", "kit", "--langs", "pa,ta,ur", "--items", "20"],
    ["mos", "aggregate", "--kit", "fixture", "--ratings", "tests/fixtures/mos"],
    ["doctor"],
    ["smoke"],
    ["report", "--check"],
    ["report", "--gate"],
    ["say", "--text", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "--lang", "pa", "--out", "/tmp/out.wav"],
    ["bench", "--concurrency", "1,4,16", "--requests", "32"],
]


def test_root_help_lists_groups_and_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in (*GROUPS, *TOP_LEVEL_COMMANDS):
        assert name in result.output


@pytest.mark.parametrize("group", GROUPS)
def test_group_help_lists_its_commands(group: str) -> None:
    result = runner.invoke(app, [group, "--help"])
    assert result.exit_code == 0
    for command in GROUP_COMMANDS[group]:
        assert command in result.output


@pytest.mark.parametrize(
    "args", STUB_INVOCATIONS, ids=[" ".join(args) for args in STUB_INVOCATIONS]
)
def test_every_stub_prints_not_implemented_and_exits_two(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "not implemented" in result.output
