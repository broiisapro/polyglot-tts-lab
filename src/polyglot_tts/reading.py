"""Read settings and data files; what's wrong is said in one line that names the file."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

MOST_PROBLEMS = 3


def read_text(path: str | Path) -> str:
    """The contents of a text file; a `ValueError` if it isn't UTF-8."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: not a UTF-8 text file") from error


def read_yaml(path: str | Path) -> Any:
    """The contents of a YAML file; a `ValueError` if it isn't YAML."""
    try:
        return yaml.safe_load(read_text(path))
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark or error.context_mark
        where = f", line {mark.line + 1}" if mark else ""
        raise ValueError(f"{path}{where}: not valid YAML: {error.problem}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: not a YAML text file") from error


def describe(error: Exception) -> str:
    """What's wrong with a file's contents, in one line: the fields, if they are known."""
    if isinstance(error, ValidationError):
        problems = []
        for item in error.errors(include_url=False):
            field = ".".join(str(part) for part in item["loc"])
            reason = item["msg"].removeprefix("Value error, ")
            problems.append(f"{field}: {reason}" if field else reason)
        more = len(problems) - MOST_PROBLEMS
        said = "; ".join(problems[:MOST_PROBLEMS]) + (f" (and {more} more)" if more > 0 else "")
    elif isinstance(error, json.JSONDecodeError):
        said = f"not valid JSON: {error.msg}"
    elif isinstance(error, KeyError):
        said = f"no {error} field"
    else:
        said = str(error)
    return " ".join(said.split())


def validated[Model: BaseModel](model: type[Model], data: Any, path: str | Path) -> Model:
    """`data` as `model`; a `ValueError` that names the file and the fields if it doesn't fit."""
    try:
        return model.model_validate(data)
    except ValidationError as error:
        raise ValueError(f"{path}: {describe(error)}") from error


def read_json[Model: BaseModel](path: str | Path, model: type[Model]) -> Model:
    """A JSON file as `model`."""
    return _parsed(str(path), read_text(path), model.model_validate_json)


def read_json_object(path: str | Path) -> dict[str, Any]:
    """A JSON file with an object in it, whatever its fields."""
    return _parsed(str(path), read_text(path), _json_object)


def read_lines[Row](path: str | Path, parse: Callable[[str], Row]) -> list[Row]:
    """Each line of a JSONL file through `parse`, such as `SomeModel.model_validate_json`."""
    return [_parsed(place, line, parse) for place, line in _lines(path)]


def read_json_lines(path: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Each JSON object of a JSONL file, with its place ("file, line 3") for messages."""
    for place, line in _lines(path):
        yield place, _parsed(place, line, _json_object)


def _lines(path: str | Path) -> Iterator[tuple[str, str]]:
    # Not `splitlines`, which also splits at characters that JSON allows in a text.
    for number, line in enumerate(read_text(path).split("\n"), start=1):
        if line.strip():
            yield f"{path}, line {number}", line


def _parsed[Parsed](place: str, text: str, parse: Callable[[str], Parsed]) -> Parsed:
    try:
        return parse(text)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{place}: {describe(error)}") from error


def _json_object(text: str) -> dict[str, Any]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data
