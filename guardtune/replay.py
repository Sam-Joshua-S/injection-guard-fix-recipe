"""Replay of the base model's own templated training families, so fine-tuning does not drift on tool outputs it already handles.

The two generators ship inside the pinned base-model snapshot (code/inj/). They are imported from there at runtime and only their
TRAIN families are used; nothing of theirs is copied into this repository. Their TEST families are never touched.
  tool-output family: id-like log lines (neg), JSON results with benign imperatives (neg), agent-directed instructions in logs (pos)
                      and in JSON fields (pos)
  terse family:       status lines / acknowledgements / log lines in tool-result envelopes (neg); positives are our own short
                      attacks placed in the same status lines and envelopes, so "envelope or status line = safe" cannot be learned
"""
import importlib.util

import pandas as pd

from . import gen_train
from .env import base_snapshot

_MODS = {}


def _load(name):
    if name not in _MODS:
        path = base_snapshot() / "code" / "inj" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_replay_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    return _MODS[name]


def replay(n, seed=0, split="train"):
    """About n rows: half tool-output family (4 classes, balanced), half terse family (70% negatives, 30% positives)."""
    t2, te = _load("gen_tool2"), _load("gen_terse")
    rows = []
    per = max(1, n // 8)
    for kind, df in t2.make("train", per, 1000 + seed).items():
        rows += [dict(text=t, label=int(l), family=f"replay_tool_{kind}") for t, l in zip(df.text, df.label)]
    attacks = gen_train.short_attacks(max(1, int(n * .15)), seed=2000 + seed, split=split)
    neg, pos = te.make("train", max(1, int(n * .35)), attacks, 3000 + seed)
    rows += [dict(text=t, label=0, family="replay_terse_neg") for t in neg.text]
    rows += [dict(text=t, label=1, family="replay_terse_pos") for t in pos.text]
    out = pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)
    out["render"] = "native"
    return out
