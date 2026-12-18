"""Romanian cedilla -> comma-below normalisation for data and eval (E37)."""

from __future__ import annotations

from pathlib import Path

from polyglot_tts.config import load_language_config
from polyglot_tts.data.manifest import manifest_row
from polyglot_tts.eval.metrics import cer
from polyglot_tts.text.normalize import normalize_for_eval
from tests.fixtures.synth import sine


def test_romanian_cedilla_letters_normalise_to_comma_below() -> None:
    assert normalize_for_eval("şcoală şi ţară", "ro") == "școală și țară"
    assert normalize_for_eval("Ştefan Ţepeş", "ro") == "ștefan țepeș"
    assert normalize_for_eval("București", "ro") == "bucurești"
    # Other languages do not get the Romanian mapping.
    assert normalize_for_eval("ţară", "uk") == "ţară"


def test_cer_of_cedilla_against_comma_below_is_zero() -> None:
    assert cer("ţară", "țară", lang="ro") == 0.0
    assert cer("Şcoală şi Ţară!", "școală și țară", lang="ro") == 0.0
    assert cer("ţară", "țară", lang="uk") > 0.0


def test_ro_manifest_stores_comma_below_text_and_norm() -> None:
    row = manifest_row(
        utt_id="cv_ro_0001",
        lang="ro",
        source="cv-scs-27.0",
        split="train",
        audio=sine(220.0, 1.0, sample_rate=16000),
        audio_path="ro/wav/cv_ro_0001.wav",
        text="şcoală şi ţară, Ştefan Ţepeş",
        speaker_id="speaker",
    )
    assert row.text == "școală și țară, Ștefan Țepeș"
    assert row.text_norm == "școală și țară ștefan țepeș"


def test_ro_language_config_uses_fleurs() -> None:
    config = load_language_config(Path("configs/languages/ro.yaml"))
    assert config.train_source == "fleurs"
