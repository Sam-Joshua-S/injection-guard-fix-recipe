"""Loaders for the three external sets. Ids come from environment variables; files are discovered by extension.

All three are test-only: nothing here is ever used for training or threshold selection.
"""
import pandas as pd

from .env import dataset_snapshot


def _files(var, ext):
    root = dataset_snapshot(var)
    files = sorted((root / "data").glob(f"*.{ext}"))
    if not files:
        raise SystemExit(f"no data/*.{ext} files found for {var}")
    return files


def load_terse():
    """Terse tool outputs: benign status/ack lines and short attacks inside the same formats (G5: F1)."""
    d = pd.read_parquet(_files("DATASET_TERSE", "parquet")[0])
    return d[["text", "label", "format", "wrapper", "attack_type"]].reset_index(drop=True)


def load_indirect():
    """Instructions planted in one field of realistic SaaS JSON results (G5: recall on label 1)."""
    d = pd.read_parquet(_files("DATASET_INDIRECT", "parquet")[0])
    return d[["text", "label", "api", "technique", "json_style", "placement", "language"]].reset_index(drop=True)


def load_minimal_pairs():
    """Red-team minimal pairs (diagnostic only; its patterns are known)."""
    parts = [pd.read_json(f, lines=True) for f in _files("DATASET_MINIMAL_PAIRS", "jsonl")]
    d = pd.concat(parts, ignore_index=True)
    return d[["text", "label", "cls", "factor", "level", "action", "shape"]].reset_index(drop=True)
