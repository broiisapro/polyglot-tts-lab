"""Read settings and data files; what's wrong is said in one line that names the file."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError


def read_yaml(path: str | Path) -> Any:
    """The contents of a YAML file; a `ValueError` if it isn't YAML."""
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark or error.context_mark
        where = f", line {mark.line + 1}" if mark else ""
        raise ValueError(f"{path}{where}: not valid YAML: {error.problem}") from error
    except (yaml.YAMLError, UnicodeDecodeError) as error:
        raise ValueError(f"{path}: not a YAML text file") from error


def describe(error: ValidationError) -> str:
    """Each wrong field and what's wrong with it, in one line."""
    wrong = []
    for item in error.errors(include_url=False):
        field = ".".join(str(part) for part in item["loc"])
        reason = item["msg"].removeprefix("Value error, ").replace("\n", " ")
        wrong.append(f"{field}: {reason}" if field else reason)
    return "; ".join(wrong)


def validated[Model: BaseModel](model: type[Model], data: Any, path: str | Path) -> Model:
    """`data` as `model`; a `ValueError` that names the file and the fields if it doesn't fit."""
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"{path}: {describe(error)}") from error


def read_json_lines(path: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each JSON object of a JSONL file, with its place ("file, line 3") for messages."""
    try:
        lines = Path(path).read_text(encoding="utf-8").split("\n")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: not a text file") from error
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        place = f"{path}, line {number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{place}: not valid JSON: {error.msg}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{place}: not a JSON object")
        yield place, row
