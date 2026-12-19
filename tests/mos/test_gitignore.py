"""Guard for the MOS kit private key in `.gitignore`."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_mos_kit_key_json_is_ignored() -> None:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", "mos/kits/pa-20/key.json"],
        check=False,
    )
    assert completed.returncode == 0


def test_mos_ratings_are_ignored() -> None:
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "check-ignore",
            "-q",
            "mos/ratings/fixture/ratings_r1.json",
        ],
        check=False,
    )
    assert completed.returncode == 0


def test_mos_kit_public_files_stay_trackable() -> None:
    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", "mos/kits/pa-20/kit.json"],
        check=False,
    )
    assert completed.returncode == 1
