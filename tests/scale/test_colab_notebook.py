"""Validation of the checked-in Colab runner notebook and its ptl invocations."""

from __future__ import annotations

import ast
import json
import re
import shlex
from pathlib import Path
from typing import Any

import typer.main

from polyglot_tts.cli import app as root_app

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "colab_runner.ipynb"


def _notebook() -> dict[str, Any]:
    payload: Any = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _source(cell: dict[str, Any]) -> str:
    value = cell.get("source", [])
    return "".join(value) if isinstance(value, list) else str(value)


def _code_cells() -> list[str]:
    return [_source(cell) for cell in _notebook()["cells"] if cell.get("cell_type") == "code"]


def _ptl_invocations() -> list[list[Any]]:
    invocations: list[list[Any]] = []
    for cell in _code_cells():
        tree = ast.parse(cell)
        # `run_or_note` passes its caller's list on; the callers are checked instead.
        helper = {
            id(call)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "run_or_note"
            for call in ast.walk(node)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or id(node) in helper:
                continue
            func = node.func
            if not isinstance(func, ast.Name) or func.id not in ("run_ptl", "run_or_note"):
                continue
            first = node.args[0 if func.id == "run_ptl" else 1]
            assert isinstance(first, ast.List), "run_ptl must receive a literal argument list"
            args: list[Any] = []
            for element in first.elts:
                if isinstance(element, ast.Constant) and isinstance(element.value, str):
                    args.extend(shlex.split(element.value))
                else:
                    args.append("<dynamic>")
            assert args and args[0] == "ptl", "run_ptl calls must pass a full ptl command"
            invocations.append(args[1:])
    return invocations


def _command_tree(node: Any) -> dict[str, Any]:
    options = {opt for param in node.params for opt in getattr(param, "opts", [])}
    entry: dict[str, Any] = {"options": options}
    if hasattr(node, "commands"):
        entry["commands"] = {name: _command_tree(child) for name, child in node.commands.items()}
    return entry


def test_colab_notebook_is_valid_and_has_required_cells() -> None:
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    assert isinstance(notebook["cells"], list) and notebook["cells"]
    assert any(cell.get("cell_type") == "code" for cell in notebook["cells"])
    text = "\n".join(_code_cells())
    assert "drive.mount" in text
    assert "/content/drive/MyDrive/polyglot-tts-lab" in text
    assert "PINNED_COMMIT" in text
    match = re.search(r'PINNED_COMMIT\s*=\s*"([0-9a-f]{40})"', text)
    assert match, "PINNED_COMMIT must be a full 40-character commit SHA"
    assert "uv" in text and "sync" in text and "--frozen" in text
    assert "cuda" in text.lower()
    assert "faster-whisper-cuda" in text
    assert "forcing EOS token" in text
    assert "short_outputs" in text
    assert "scale" in text and "export-data" in text
    assert "zipfile" in text


def test_colab_notebook_cells_only_call_existing_ptl_commands_and_flags() -> None:
    tree = _command_tree(typer.main.get_command(root_app))
    invocations = _ptl_invocations()
    assert {
        ("scale", "run"),
        ("scale", "rescore"),
        ("scale", "study"),
        ("scale", "study-plan"),
    } <= {tuple(args[:2]) for args in invocations}
    for args in invocations:
        path: list[str] = []
        option_tokens: list[str] = []
        index = 0
        while index < len(args):
            token = args[index]
            if isinstance(token, str) and token.startswith("--"):
                option_tokens.append(token.split("=", 1)[0])
            elif not option_tokens and isinstance(token, str) and not token.startswith("-"):
                path.append(token)
            index += 1
        node = tree
        for part in path:
            assert "commands" in node, f"not a ptl command group: {path}"
            assert part in node["commands"], f"unknown ptl command: {' '.join(path)}"
            node = node["commands"][part]
        for option in option_tokens:
            assert option in node["options"], f"unknown option {option} for ptl {' '.join(path)}"
