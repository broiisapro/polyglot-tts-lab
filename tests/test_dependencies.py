"""Regression tests for the two dependency pins added after the foundation audit.

`pyarrow` is kept below 26 so it imports against the pinned NumPy 1.26.4, and
`setuptools` is kept below 81 because `resemble-perth` still imports
`pkg_resources` at import time.
"""

from __future__ import annotations

from pathlib import Path

import numpy
import perth
import pyarrow
import pyarrow.parquet

from tests.fixtures.synth import sine


def test_pyarrow_reads_parquet_with_pinned_numpy(tmp_path: Path) -> None:
    assert numpy.__version__.startswith("1.26")
    table = pyarrow.table({"value": [[0.5, -1.25, 3.5], [0.0]]})
    path = tmp_path / "table.parquet"
    pyarrow.parquet.write_table(table, path)
    read_back = pyarrow.parquet.read_table(path)
    assert read_back.to_pylist() == [{"value": [0.5, -1.25, 3.5]}, {"value": [0.0]}]


def test_perth_watermarker_available() -> None:
    assert perth.PerthImplicitWatermarker is not None
    tone = sine(440.0, 2.0, sample_rate=24000)
    watermarker = perth.PerthImplicitWatermarker()
    watermarked = watermarker.apply_watermark(tone.samples, sample_rate=tone.sample_rate)
    detected = watermarker.get_watermark(watermarked, sample_rate=tone.sample_rate)
    assert float(detected) >= 0.99
