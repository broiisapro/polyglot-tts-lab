"""The shared readers: a wrong file is named, with its line and what's wrong."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from polyglot_tts import reading


class Row(BaseModel):
    name: str
    count: int = 0
    size: int = 0
    weight: int = 0


def _file(tmp_path: Path, text: str | bytes) -> Path:
    path = tmp_path / "file"
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return path


def _said(caught: pytest.ExceptionInfo[ValueError]) -> str:
    said = str(caught.value)
    assert "\n" not in said
    return said


def test_json_files_are_read(tmp_path: Path) -> None:
    path = _file(tmp_path, '{"name": "a", "count": 2}')
    assert reading.read_json(path, Row) == Row(name="a", count=2)
    assert reading.read_json_object(path) == {"name": "a", "count": 2}


@pytest.mark.parametrize("text", ["", "{", "[1]", b"\xff\xfe\x00"])
def test_a_broken_json_file_is_named(tmp_path: Path, text: str | bytes) -> None:
    path = _file(tmp_path, text)
    with pytest.raises(ValueError) as caught:
        reading.read_json(path, Row)
    assert _said(caught).startswith(f"{path}: ")
    with pytest.raises(ValueError) as caught:
        reading.read_json_object(path)
    assert _said(caught).startswith(f"{path}: ")


def test_lines_are_parsed_and_blank_ones_skipped(tmp_path: Path) -> None:
    # U+2028 and U+0085 end a line for `str.splitlines`, but not in JSONL.
    names = ["a", "b\u2028c\u0085d"]
    lines = [json.dumps({"name": name}, ensure_ascii=False) for name in names]
    path = _file(tmp_path, "\n\n".join(lines) + "\r\n")
    assert reading.read_lines(path, Row.model_validate_json) == [Row(name=n) for n in names]
    assert list(reading.read_json_lines(path)) == [
        (f"{path}, line 1", {"name": names[0]}),
        (f"{path}, line 3", {"name": names[1]}),
    ]


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("{", "not valid JSON"),
        ("{}", "no 'name' field"),
        ("5", "not subscriptable"),
        ('{"name": "x"}', "invalid literal"),
    ],
)
def test_a_broken_line_is_named(tmp_path: Path, line: str, reason: str) -> None:
    path = _file(tmp_path, '{"name": "1"}\n' + line)
    with pytest.raises(ValueError) as caught:
        reading.read_lines(path, lambda text: int(json.loads(text)["name"]))
    said = _said(caught)
    assert said.startswith(f"{path}, line 2: ") and reason in said


def test_a_wrong_row_names_the_field(tmp_path: Path) -> None:
    path = _file(tmp_path, '{"name": "a"}\n{"name": "a", "count": "x"}\n')
    with pytest.raises(ValueError) as caught:
        reading.read_lines(path, Row.model_validate_json)
    assert _said(caught).startswith(f"{path}, line 2: count: Input should be a valid integer")


def test_at_most_three_problems_are_listed() -> None:
    with pytest.raises(ValidationError) as caught:
        Row.model_validate({"name": 1, "count": "x", "size": "x", "weight": "x"})
    said = reading.describe(caught.value)
    assert said.count("; ") == 2 and said.endswith(" (and 1 more)") and "weight" not in said
