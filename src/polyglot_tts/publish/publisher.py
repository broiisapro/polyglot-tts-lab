"""Publish the adapter repository to the Hugging Face Hub."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from polyglot_tts.publish.card import (
    DEFAULT_LANGUAGES_DIR,
    DEFAULT_MODEL_CONFIG,
    generate_card,
)
from polyglot_tts.publish.plan import (
    CARD_FILENAME,
    PublishError,
    UploadPlan,
    build_plan,
    resolve_repo_id,
)

DEFAULT_ADAPTERS_DIR = Path("artifacts/adapters")
DEFAULT_TOKENIZER_DIR = Path("assets/tokenizer")
DEFAULT_RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class PublishResult:
    """Outcome of a dry-run or a real publish."""

    repo_id: str
    plan: UploadPlan
    card: str
    dry_run: bool
    out: Path | None


def publish_adapters(
    *,
    repo_id: str | None,
    adapters_dir: Path = DEFAULT_ADAPTERS_DIR,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    results: Path = DEFAULT_RESULTS_DIR,
    dry_run: bool = False,
    out: Path | None = None,
    model_config_path: Path = DEFAULT_MODEL_CONFIG,
    languages_dir: Path = DEFAULT_LANGUAGES_DIR,
) -> PublishResult:
    """Build the plan and card; upload them unless ``dry_run`` is set.

    ``HF_TOKEN`` is read from the process environment only; ``.env`` files are
    never opened here. A dry run writes ``README.md`` and ``upload-plan.json``
    into ``out`` and never constructs a Hub client.
    """
    resolved_repo = resolve_repo_id(repo_id, require_real=not dry_run)
    token: str | None = None
    if not dry_run:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise PublishError(
                "HF_TOKEN is not set in the environment; export a Hugging Face "
                "write token before publishing"
            )
    plan = build_plan(
        repo_id=resolved_repo, adapters_dir=Path(adapters_dir), tokenizer_dir=Path(tokenizer_dir)
    )
    if not dry_run:
        if not plan.languages:
            raise PublishError(f"no trained adapters found under {adapters_dir}")
        if not plan.tokenizer_items:
            raise PublishError(f"no tokenizer files found under {tokenizer_dir}")
    try:
        card = generate_card(
            repo_id=resolved_repo,
            results=results,
            uploaded_languages=plan.languages,
            model_config_path=model_config_path,
            languages_dir=languages_dir,
        )
    except FileNotFoundError as error:
        raise PublishError(f"could not build the model card: {error}") from error

    if dry_run:
        if out is None:
            raise PublishError("--out <dir> is required with --dry-run")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / CARD_FILENAME).write_text(card, encoding="utf-8")
        payload = plan.to_json(card_source=str(out / CARD_FILENAME))
        (out / "upload-plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return PublishResult(repo_id=resolved_repo, plan=plan, card=card, dry_run=True, out=out)

    assert token is not None
    api = HfApi(token=token)
    api.create_repo(repo_id=resolved_repo, repo_type="model", exist_ok=True)
    operations = [
        CommitOperationAdd(path_in_repo=item.repo_path, path_or_fileobj=str(item.source))
        for item in plan.items
    ]
    operations.append(
        CommitOperationAdd(path_in_repo=CARD_FILENAME, path_or_fileobj=card.encode("utf-8"))
    )
    api.create_commit(
        repo_id=resolved_repo,
        repo_type="model",
        operations=operations,
        commit_message="Publish adapters, tokenizer and model card",
    )
    return PublishResult(repo_id=resolved_repo, plan=plan, card=card, dry_run=False, out=None)
