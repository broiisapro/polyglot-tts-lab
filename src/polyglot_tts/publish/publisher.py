"""Publish the adapter repository to the Hugging Face Hub."""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import httpx
from huggingface_hub import CommitOperationAdd, HfApi, get_token

from polyglot_tts.publish.card import (
    DEFAULT_LANGUAGES_DIR,
    DEFAULT_LICENCE_PATH,
    DEFAULT_MODEL_CONFIG,
    generate_card,
    render_licence,
)
from polyglot_tts.publish.plan import (
    CARD_FILENAME,
    LICENCE_FILENAME,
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
    token_source: str


def find_token() -> tuple[str | None, str]:
    """The Hugging Face token and where it came from: ``HF_TOKEN``, then the saved login."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token, "HF_TOKEN"
    token = (get_token() or "").strip()
    if token:
        return token, "saved login"
    return None, "none"


def _account_name(api: HfApi) -> str:
    try:
        return str(api.whoami()["name"])
    except (OSError, ValueError, KeyError, httpx.HTTPError) as error:
        # The underlying message is dropped so that nothing about the token is echoed.
        raise PublishError(
            f"could not look up the signed-in Hugging Face account ({type(error).__name__}); "
            "set HF_USER or pass --repo-id"
        ) from None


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
    licence_path: Path = DEFAULT_LICENCE_PATH,
) -> PublishResult:
    """Build the plan, card and licence; upload them unless ``dry_run`` is set.

    The token is ``HF_TOKEN`` from the environment, else the login saved by
    ``hf auth login``; ``.env`` files are never opened here, and the token is
    never printed or written. Without ``repo_id`` or ``HF_USER`` the repository
    goes under the signed-in account. A dry run writes ``README.md``, ``LICENSE``
    and ``upload-plan.json`` into ``out`` and uploads nothing; its only request is
    that account lookup, and only when it needs the name.
    """
    # A missing option can be known before anything is looked up.
    if dry_run and out is None:
        raise PublishError("--out <dir> is required with --dry-run")
    token, token_source = find_token()
    if not dry_run and token is None:
        raise PublishError(
            "not signed in to Hugging Face: run `hf auth login` or set HF_TOKEN "
            "to a token with write access"
        )
    api: HfApi | None = None if dry_run else HfApi(token=token)

    def account() -> str | None:
        nonlocal api
        if token is None:
            return None
        api = api or HfApi(token=token)
        try:
            return _account_name(api)
        except PublishError as error:
            if not dry_run:
                raise
            warnings.warn(str(error), stacklevel=2)
            return None

    resolved_repo = resolve_repo_id(repo_id, account=account, require_real=not dry_run)
    plan = build_plan(
        repo_id=resolved_repo, adapters_dir=Path(adapters_dir), tokenizer_dir=Path(tokenizer_dir)
    )
    # A dry run is what gets read before publishing, so it refuses the same things.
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
        licence = render_licence(Path(licence_path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise PublishError(f"could not build the model card: {error}") from error

    if dry_run:
        assert out is not None
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / CARD_FILENAME).write_text(card, encoding="utf-8")
        (out / LICENCE_FILENAME).write_text(licence, encoding="utf-8")
        payload = plan.to_json(
            card_source=str(out / CARD_FILENAME),
            licence_source=str(out / LICENCE_FILENAME),
        )
        (out / "upload-plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return PublishResult(
            repo_id=resolved_repo,
            plan=plan,
            card=card,
            dry_run=True,
            out=out,
            token_source=token_source,
        )

    assert api is not None
    api.create_repo(repo_id=resolved_repo, repo_type="model", exist_ok=True)
    operations = [
        CommitOperationAdd(path_in_repo=item.repo_path, path_or_fileobj=str(item.source))
        for item in plan.items
    ]
    operations.append(
        CommitOperationAdd(path_in_repo=CARD_FILENAME, path_or_fileobj=card.encode("utf-8"))
    )
    operations.append(
        CommitOperationAdd(path_in_repo=LICENCE_FILENAME, path_or_fileobj=licence.encode("utf-8"))
    )
    api.create_commit(
        repo_id=resolved_repo,
        repo_type="model",
        operations=operations,
        commit_message="Publish adapters, tokenizer, model card and licence",
    )
    return PublishResult(
        repo_id=resolved_repo,
        plan=plan,
        card=card,
        dry_run=False,
        out=None,
        token_source=token_source,
    )
