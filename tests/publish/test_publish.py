"""Tests for `ptl publish-adapters`: upload plan, model card and Hub calls."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from polyglot_tts.cli import app
from polyglot_tts.config import LANGUAGES, load_language_configs, load_model_config
from polyglot_tts.eval.report import load_summaries
from polyglot_tts.publish import card as publish_card
from polyglot_tts.publish import plan as publish_plan
from polyglot_tts.publish import publisher

FIXTURE_RESULTS = Path("tests/fixtures/results")
REPO_ID = "test-user/polyglot-tts-lab-adapters"
runner = CliRunner()


def write_adapter(root: Path, lang: str) -> Path:
    directory = root / lang
    (directory / "lora").mkdir(parents=True)
    (directory / "meta.json").write_text(
        json.dumps({"lang": lang, "steps": 3000}) + "\n", encoding="utf-8"
    )
    (directory / "text_rows.safetensors").write_bytes(b"rows")
    (directory / "lora" / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (directory / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
    return directory


def write_tokenizer(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "mtl_extended.json").write_text("{}\n", encoding="utf-8")
    (root / "added_tokens.json").write_text("{}\n", encoding="utf-8")
    return root


def workspace(tmp_path: Path) -> tuple[Path, Path]:
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "pa")
    write_adapter(adapters, "ta")
    tokenizer = write_tokenizer(tmp_path / "tokenizer")
    return adapters, tokenizer


def fixture_eval_table_lines() -> list[str]:
    report = (FIXTURE_RESULTS / "REPORT.md").read_text(encoding="utf-8")
    section = report.split("## Evaluation\n", 1)[1].split("\n\n", 1)[0]
    return [line for line in section.splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def no_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """No token, user name or saved Hugging Face login from the machine running the tests."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_USER", raising=False)
    monkeypatch.setattr(publisher, "get_token", lambda: None)


class FakeHfApi:
    instances: list[FakeHfApi] = []

    def __init__(self, token: str | None = None, **kwargs: Any) -> None:
        self.token = token
        self.kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []
        FakeHfApi.instances.append(self)

    def whoami(self) -> dict[str, str]:
        self.calls.append(("whoami", {}))
        return {"name": "signed-in-user"}

    def create_repo(self, **kwargs: Any) -> None:
        self.calls.append(("create_repo", kwargs))

    def create_commit(self, **kwargs: Any) -> None:
        self.calls.append(("create_commit", kwargs))


def test_upload_plan_maps_language_folders_and_tokenizer(tmp_path: Path) -> None:
    adapters, tokenizer = workspace(tmp_path)
    plan = publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)
    assert plan.repo_id == REPO_ID
    assert plan.languages == ("pa", "ta")
    paths = [item.repo_path for item in plan.items]
    for lang in ("pa", "ta"):
        for rel in (
            "meta.json",
            "text_rows.safetensors",
            "lora/adapter_config.json",
            "lora/adapter_model.safetensors",
        ):
            assert f"{lang}/{rel}" in paths
    assert "tokenizer/mtl_extended.json" in paths
    assert "tokenizer/added_tokens.json" in paths
    mapping = {item.repo_path: item.source for item in plan.items}
    assert mapping["pa/meta.json"] == adapters / "pa" / "meta.json"
    assert mapping["tokenizer/added_tokens.json"] == tokenizer / "added_tokens.json"


def test_card_eval_table_matches_fixture_results() -> None:
    card = publish_card.generate_card(
        repo_id=REPO_ID, results=FIXTURE_RESULTS, uploaded_languages=("pa", "ta")
    )
    lines = card.splitlines()
    for row in fixture_eval_table_lines():
        assert row in lines
    assert "ResembleAI/chatterbox" in card
    assert "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18" in card
    for token in ("CC-BY-4.0", "CC0-1.0", "Common Voice", "FLEURS", "Punjabi", "Romanian"):
        assert token in card
    assert "preset voic" in card.lower()
    assert "Perth" in card
    assert "watermark" in card.lower()
    assert f"ptl serve --adapter hf://{REPO_ID}/pa" in card
    assert "ptl eval --adapter" not in card
    assert "tokenizer/mtl_extended.json" in card
    assert "<lang>/meta.json" in card
    assert "TODO" not in card
    assert card.startswith("---\n")
    front_matter = card.split("---\n", 2)[1]
    for line in (
        "license: mit",
        "base_model: ResembleAI/chatterbox",
        "library_name: peft",
        "language:",
    ):
        assert line in front_matter
    for code in ("pa", "ta", "bn", "ur", "fa", "uk", "vi", "ro"):
        assert f"- {code}" in front_matter


def test_publish_uses_hf_api_for_plan_and_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapters, tokenizer = workspace(tmp_path)
    FakeHfApi.instances = []
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(publisher, "HfApi", FakeHfApi)

    result = publisher.publish_adapters(
        repo_id=REPO_ID,
        adapters_dir=adapters,
        tokenizer_dir=tokenizer,
        results=FIXTURE_RESULTS,
        dry_run=False,
        out=None,
    )

    assert len(FakeHfApi.instances) == 1
    api = FakeHfApi.instances[0]
    assert api.token == "hf_test_token"
    assert api.calls[0] == (
        "create_repo",
        {"repo_id": REPO_ID, "repo_type": "model", "exist_ok": True},
    )
    commits = [call[1] for call in api.calls if call[0] == "create_commit"]
    assert len(commits) == 1
    commit = commits[0]
    assert commit["repo_id"] == REPO_ID
    assert commit["repo_type"] == "model"
    assert commit["commit_message"]
    operations = list(commit["operations"])
    assert len(operations) == len(result.plan.items) + 2
    uploaded = {operation.path_in_repo: operation.path_or_fileobj for operation in operations}
    for item in result.plan.items:
        assert str(uploaded[item.repo_path]) == str(item.source)
    assert "README.md" in uploaded
    card_text = uploaded["README.md"]
    if isinstance(card_text, bytes):
        card_text = card_text.decode("utf-8")
    for row in fixture_eval_table_lines():
        assert row in str(card_text)


def test_publish_without_token_fails_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapters, tokenizer = workspace(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def fail_api(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("HfApi must not be constructed without a token")

    monkeypatch.setattr(publisher, "HfApi", fail_api)
    with pytest.raises(publish_plan.PublishError, match="HF_TOKEN"):
        publisher.publish_adapters(
            repo_id=REPO_ID,
            adapters_dir=adapters,
            tokenizer_dir=tokenizer,
            results=FIXTURE_RESULTS,
            dry_run=False,
            out=None,
        )
    result = runner.invoke(
        app,
        [
            "publish-adapters",
            "--repo-id",
            REPO_ID,
            "--adapters-dir",
            str(adapters),
            "--tokenizer-dir",
            str(tokenizer),
            "--results",
            str(FIXTURE_RESULTS),
        ],
    )
    assert result.exit_code == 1
    combined = result.output + result.stderr
    assert "HF_TOKEN" in combined


def test_cli_dry_run_writes_card_and_plan_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapters, tokenizer = workspace(tmp_path)

    def fail_api(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("dry-run must not touch the network")

    monkeypatch.setattr(publisher, "HfApi", fail_api)
    out = tmp_path / "bundle"
    result = runner.invoke(
        app,
        [
            "publish-adapters",
            "--dry-run",
            "--out",
            str(out),
            "--repo-id",
            REPO_ID,
            "--adapters-dir",
            str(adapters),
            "--tokenizer-dir",
            str(tokenizer),
            "--results",
            str(FIXTURE_RESULTS),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "DRY RUN" in result.output
    card = (out / "README.md").read_text(encoding="utf-8")
    assert f"ptl serve --adapter hf://{REPO_ID}/pa" in card
    plan = json.loads((out / "upload-plan.json").read_text(encoding="utf-8"))
    assert plan["repo_id"] == REPO_ID
    paths = [entry["path"] for entry in plan["files"]]
    assert "pa/lora/adapter_model.safetensors" in paths
    assert "tokenizer/added_tokens.json" in paths
    assert plan["card"]["path"] == "README.md"
    assert plan["languages"] == ["pa", "ta"]


@pytest.mark.parametrize(
    ("missing", "message"),
    [("adapters", "no trained adapters found"), ("tokenizer", "no tokenizer files found")],
)
def test_dry_run_refuses_what_the_real_run_would_refuse(
    tmp_path: Path, missing: str, message: str
) -> None:
    adapters, tokenizer = workspace(tmp_path)
    paths = {"adapters": adapters, "tokenizer": tokenizer}
    paths[missing] = tmp_path / "nothing-here"
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "publish-adapters",
            "--dry-run",
            "--out",
            str(out),
            "--repo-id",
            REPO_ID,
            "--adapters-dir",
            str(paths["adapters"]),
            "--tokenizer-dir",
            str(paths["tokenizer"]),
            "--results",
            str(FIXTURE_RESULTS),
        ],
    )
    assert result.exit_code == 1
    assert message in result.stderr
    assert not out.exists()


def test_card_data_source_bullets_are_generated_from_configs() -> None:
    configs = load_language_configs(Path("configs/languages"))
    card = publish_card.generate_card(
        repo_id=REPO_ID, results=FIXTURE_RESULTS, uploaded_languages=("pa", "uk")
    )
    lines = card.splitlines()
    fleurs_codes = [code for code in LANGUAGES if configs[code].train_source == "fleurs"]
    cv_codes = [code for code in LANGUAGES if configs[code].train_source == "cv"]
    assert "95%" not in card
    assert "bootstrap confidence" not in card
    fleurs_bullet = next(line for line in lines if line.startswith("- FLEURS"))
    assert f"training data for {', '.join(f'`{code}`' for code in fleurs_codes)}" in fleurs_bullet
    cv_bullets = [line for line in lines if line.startswith("- Common Voice")]
    if cv_codes:
        assert len(cv_bullets) == 1
        assert f"training data for {', '.join(f'`{code}`' for code in cv_codes)}" in cv_bullets[0]
        for code in fleurs_codes:
            assert f"`{code}`" not in cv_bullets[0]
    else:
        assert cv_bullets == []


def test_plan_requires_every_loader_file(tmp_path: Path) -> None:
    adapters, tokenizer = workspace(tmp_path)
    (adapters / "pa" / "text_rows.safetensors").unlink()
    with pytest.raises(publish_plan.PublishError, match="text_rows.safetensors"):
        publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)

    adapters, tokenizer = workspace(tmp_path / "second")
    (adapters / "ta" / "lora" / "adapter_config.json").unlink()
    with pytest.raises(publish_plan.PublishError, match="adapter_config.json"):
        publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)

    adapters, tokenizer = workspace(tmp_path / "third")
    (adapters / "pa" / "lora" / "adapter_model.safetensors").unlink()
    with pytest.raises(publish_plan.PublishError, match="adapter_model.safetensors"):
        publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)

    adapters, tokenizer = workspace(tmp_path / "fourth")
    (tokenizer / "mtl_extended.json").unlink()
    with pytest.raises(publish_plan.PublishError, match="mtl_extended.json"):
        publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)

    adapters, tokenizer = workspace(tmp_path / "fifth")
    (tokenizer / "added_tokens.json").unlink()
    with pytest.raises(publish_plan.PublishError, match="added_tokens.json"):
        publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)


SIGNED_IN_REPO = "signed-in-user/polyglot-tts-lab-adapters"


def publish(tmp_path: Path, repo_id: str | None = None) -> publisher.PublishResult:
    adapters, tokenizer = workspace(tmp_path)
    return publisher.publish_adapters(
        repo_id=repo_id,
        adapters_dir=adapters,
        tokenizer_dir=tokenizer,
        results=FIXTURE_RESULTS,
    )


def dry_run_cli(tmp_path: Path) -> Any:
    adapters, tokenizer = workspace(tmp_path)
    return runner.invoke(
        app,
        [
            "publish-adapters",
            "--dry-run",
            "--out",
            str(tmp_path / "out"),
            "--adapters-dir",
            str(adapters),
            "--tokenizer-dir",
            str(tokenizer),
            "--results",
            str(FIXTURE_RESULTS),
        ],
    )


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> list[FakeHfApi]:
    FakeHfApi.instances = []
    monkeypatch.setattr(publisher, "HfApi", FakeHfApi)
    return FakeHfApi.instances


@pytest.mark.parametrize(
    ("environment", "saved", "used"),
    [
        ("hf_from_env", "hf_from_login", "hf_from_env"),
        (None, "hf_from_login", "hf_from_login"),
    ],
)
def test_token_comes_from_environment_then_saved_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_hub: list[FakeHfApi],
    environment: str | None,
    saved: str,
    used: str,
) -> None:
    if environment:
        monkeypatch.setenv("HF_TOKEN", environment)
    monkeypatch.setattr(publisher, "get_token", lambda: saved)
    publish(tmp_path, repo_id=REPO_ID)
    assert [api.token for api in fake_hub] == [used]


def test_neither_token_nor_saved_login_says_how_to_sign_in(
    tmp_path: Path, fake_hub: list[FakeHfApi]
) -> None:
    with pytest.raises(publish_plan.PublishError, match="hf auth login"):
        publish(tmp_path, repo_id=REPO_ID)
    assert fake_hub == []


def test_repo_belongs_to_signed_in_user_when_no_name_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: list[FakeHfApi]
) -> None:
    monkeypatch.setattr(publisher, "get_token", lambda: "hf_from_login")
    result = publish(tmp_path)
    assert result.repo_id == SIGNED_IN_REPO
    assert ("whoami", {}) in fake_hub[0].calls


def test_hf_user_is_used_without_asking_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: list[FakeHfApi]
) -> None:
    monkeypatch.setattr(publisher, "get_token", lambda: "hf_from_login")
    monkeypatch.setenv("HF_USER", "test-user")
    assert publish(tmp_path).repo_id == REPO_ID
    assert ("whoami", {}) not in fake_hub[0].calls


def test_failed_account_lookup_is_a_clear_error_without_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class OfflineApi(FakeHfApi):
        def whoami(self) -> dict[str, str]:
            raise OSError("no connection for hf_from_login")

    monkeypatch.setattr(publisher, "HfApi", OfflineApi)
    monkeypatch.setattr(publisher, "get_token", lambda: "hf_from_login")
    with pytest.raises(publish_plan.PublishError, match="--repo-id") as caught:
        publish(tmp_path)
    assert "hf_from_login" not in str(caught.value)


def test_dry_run_names_the_signed_in_account_and_never_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: list[FakeHfApi]
) -> None:
    monkeypatch.setattr(publisher, "get_token", lambda: "hf_from_login")
    result = dry_run_cli(tmp_path)
    assert result.exit_code == 0, result.output
    assert "account=signed-in-user" in result.output
    assert "token=saved login" in result.output
    assert [call for call, _ in fake_hub[0].calls] == ["whoami"]
    written = "".join(path.read_text(encoding="utf-8") for path in (tmp_path / "out").iterdir())
    assert "hf_from_login" not in written + result.output


def test_dry_run_without_a_login_leaves_the_account_open(
    tmp_path: Path, fake_hub: list[FakeHfApi]
) -> None:
    result = dry_run_cli(tmp_path)
    assert result.exit_code == 0, result.output
    assert "account=<hf-user>" in result.output
    assert "token=none" in result.output
    assert fake_hub == []


def test_dry_run_still_writes_its_files_when_the_account_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class OfflineApi(FakeHfApi):
        def whoami(self) -> dict[str, str]:
            raise OSError("no connection")

    monkeypatch.setattr(publisher, "HfApi", OfflineApi)
    monkeypatch.setattr(publisher, "get_token", lambda: "hf_from_login")
    with pytest.warns(UserWarning, match="could not look up"):
        result = dry_run_cli(tmp_path)
    assert result.exit_code == 0, result.output
    assert "account=<hf-user>" in result.output
    assert (tmp_path / "out" / "upload-plan.json").is_file()


def test_hidden_files_are_not_uploaded(tmp_path: Path) -> None:
    adapters, tokenizer = workspace(tmp_path)
    for hidden in (adapters / "pa" / ".DS_Store", tokenizer / ".cache" / "notes.txt"):
        hidden.parent.mkdir(exist_ok=True)
        hidden.write_text("private", encoding="utf-8")
    plan = publish_plan.build_plan(repo_id=REPO_ID, adapters_dir=adapters, tokenizer_dir=tokenizer)
    paths = [item.repo_path for item in plan.items]
    assert "pa/meta.json" in paths
    assert not [path for path in paths if "/." in path]


def rendered_card(uploaded: tuple[str, ...] = ("pa", "uk")) -> str:
    return publish_card.generate_card(
        repo_id=REPO_ID, results=FIXTURE_RESULTS, uploaded_languages=uploaded
    )


def section(card: str, heading: str) -> str:
    return card.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_card_credits_fleurs_the_way_cc_by_asks() -> None:
    credits = section(rendered_card(), "Credits")
    for required in (
        "Google",
        "https://huggingface.co/datasets/google/fleurs",
        "https://creativecommons.org/licenses/by/4.0/",
        "Conneau, A.",
        "https://arxiv.org/abs/2205.12446",
        "Changes made",
        "without warranties",
        "does not endorse",
    ):
        assert required in credits
    assert "`pa`, `ta`, `bn`, `ur`, `fa`, `vi`, `ro`" in credits


def test_card_credits_common_voice_for_the_language_trained_on_it() -> None:
    credits = section(rendered_card(), "Credits")
    line = next(line for line in credits.splitlines() if line.startswith("- **Common Voice"))
    assert "v27.0" in line
    assert "`uk`" in line
    assert "https://creativecommons.org/publicdomain/zero/1.0/" in line
    assert "https://aclanthology.org/2020.lrec-1.520/" in line
    assert "identify" in line


def test_card_credits_the_base_model_and_its_sentences_source() -> None:
    credits = section(rendered_card(), "Credits")
    assert "Resemble AI" in credits
    assert "https://github.com/resemble-ai/chatterbox" in credits
    assert "FLoRes" in credits
    assert "CC-BY-SA-4.0" in credits


def test_card_credits_only_the_sources_that_were_trained_on() -> None:
    configs = {
        code: config.model_copy(update={"train_source": "fleurs"})
        for code, config in load_language_configs(Path("configs/languages")).items()
    }
    card = publish_card.render_model_card(
        repo_id=REPO_ID,
        model_config=load_model_config(publish_card.DEFAULT_MODEL_CONFIG),
        language_configs=configs,
        summaries=load_summaries(FIXTURE_RESULTS),
    )
    assert "Common Voice" not in section(card, "Credits")


def assert_both_notices(licence: str) -> None:
    assert "Copyright (c) 2026 Moksh Siruvani" in licence
    assert "Copyright (c) 2025 Resemble AI" in licence
    assert licence.count("Permission is hereby granted") == 2
    assert licence.count("shall be included in all") == 2


def test_published_repository_carries_the_base_model_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_hub: list[FakeHfApi]
) -> None:
    monkeypatch.setattr(publisher, "get_token", lambda: "hf_from_login")
    publish(tmp_path, repo_id=REPO_ID)
    commit = next(args for name, args in fake_hub[0].calls if name == "create_commit")
    uploaded = {op.path_in_repo: op.path_or_fileobj for op in commit["operations"]}
    assert_both_notices(uploaded["LICENSE"].decode("utf-8"))


def test_dry_run_writes_the_licence_it_would_upload(tmp_path: Path) -> None:
    result = dry_run_cli(tmp_path)
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    assert_both_notices((out / "LICENSE").read_text(encoding="utf-8"))
    plan = json.loads((out / "upload-plan.json").read_text(encoding="utf-8"))
    assert plan["licence"] == {"source": str(out / "LICENSE"), "path": "LICENSE"}


def test_card_does_not_say_training_used_the_preset_voice() -> None:
    voice = section(rendered_card(), "Voice policy and watermark")
    assert "trained against the bundled preset voice" not in voice
    assert "voice of the speaker in that recording" in voice


def results_with_a_shorter_limit(tmp_path: Path, base_cer: float) -> Path:
    """The fixture results, plus the same languages scored with a 224-token limit."""
    results = tmp_path / "results"
    shutil.copytree(FIXTURE_RESULTS, results)
    shorter = results / "transcript-limit-224"
    shutil.copytree(results / "eval", shorter)
    for path in shorter.glob("*.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["systems"]["base"]["cer"] = base_cer
        summary["systems"]["ft"]["cer"] = base_cer / 2
        path.write_text(json.dumps(summary), encoding="utf-8")
    return results


def test_card_gives_the_change_under_both_transcript_limits(tmp_path: Path) -> None:
    results = results_with_a_shorter_limit(tmp_path, base_cer=0.4)
    card = publish_card.generate_card(repo_id=REPO_ID, results=results)
    evaluation = section(card, "Evaluation")
    for row in fixture_eval_table_lines():
        assert row in evaluation
    assert "224 tokens" in evaluation
    for code in LANGUAGES:
        assert f"| {code} | -50.0% |" in evaluation
    assert "| **Average (8)** | -50.0% |" in evaluation


def test_card_has_no_second_table_without_shorter_limit_scores() -> None:
    assert "224" not in section(rendered_card(), "Evaluation")


def test_card_refuses_shorter_limit_scores_that_miss_a_language(tmp_path: Path) -> None:
    results = results_with_a_shorter_limit(tmp_path, base_cer=0.4)
    (results / "transcript-limit-224" / "ur.json").unlink()
    with pytest.raises(ValueError, match="same languages: ur"):
        publish_card.generate_card(repo_id=REPO_ID, results=results)


def test_card_refuses_shorter_limit_scores_made_with_another_limit(tmp_path: Path) -> None:
    results = results_with_a_shorter_limit(tmp_path, base_cer=0.4)
    path = results / "transcript-limit-224" / "ur.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["asr"]["max_tokens"] = 448
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="ur was scored with 448 tokens"):
        publish_card.generate_card(repo_id=REPO_ID, results=results)
