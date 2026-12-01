"""Runtime-only identifiers and local paths.

Dataset and model ids are read from environment variables and never written to committed files.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("GUARDTUNE_WORK", ROOT / "work"))
RESULTS = ROOT / "results"

REQUIRED = {
    "BASE_MODEL": "base classifier id (owner/name)",
    "BASE_MODEL_REVISION": "pinned base revision (tag or commit)",
    "DATASET_TERSE": "terse tool-output held-out set (owner/name)",
    "DATASET_INDIRECT": "indirect JSON-field injection held-out set (owner/name)",
    "DATASET_MINIMAL_PAIRS": "minimal-pairs red-team set (owner/name), diagnostic only",
}


def need(var):
    v = os.environ.get(var, "").strip()
    if not v:
        raise SystemExit(f"environment variable {var} is not set ({REQUIRED.get(var, '')}); see README.md")
    return v


def base_model():
    return need("BASE_MODEL"), need("BASE_MODEL_REVISION")


def base_snapshot():
    """Local path of the pinned base model repo (weights, tokenizer, and the maintainers' code/)."""
    from huggingface_hub import snapshot_download
    mid, rev = base_model()
    return Path(snapshot_download(mid, revision=rev))


def dataset_snapshot(var):
    from huggingface_hub import snapshot_download
    rev = os.environ.get(f"{var}_REVISION") or None
    return Path(snapshot_download(need(var), repo_type="dataset", revision=rev))


def work(*parts):
    p = WORK.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
