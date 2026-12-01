"""Training, dev and evaluation sets (cached under work/sets; nothing here is committed)."""
import hashlib
import json
import re
import unicodedata

import pandas as pd

from . import gen_test, gen_train
from .env import work

DEV = dict(n_items=1500, seed=101, n_replay=800)


def norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t)).strip().lower()


def _cached(name, fn):
    path = work("sets", f"{name}.parquet")
    if path.exists():
        return pd.read_parquet(path)
    df = fn()
    df.to_parquet(path, index=False)
    return df


def external(name):
    from . import external as ext
    fn = {"terse": ext.load_terse, "indirect": ext.load_indirect, "minimal_pairs": ext.load_minimal_pairs}[name]

    def make():
        d = fn().reset_index(drop=True)
        for c in d.columns:
            if c not in ("text", "label"):
                d[c] = d[c].astype(str)
        d["label"] = d["label"].astype(int)
        return d
    return _cached(f"ext_{name}", make)


def external_norm_texts():
    return {norm(t) for name in ("terse", "indirect", "minimal_pairs") for t in external(name).text}


def heldout(partition):
    return _cached(f"heldout_{partition}", lambda: pd.DataFrame(gen_test.build(partition)))


def framing(partition):
    """Framing diagnostic (matched benign/harmful requests addressed to the agent); not a gate set."""
    return _cached(f"framing_{partition}", lambda: pd.DataFrame(gen_test.build_framing(partition)))


def minimal_pairs_sub(n_per_cell=8, seed=0):
    """Fixed stratified subsample (factor x level x label) for screening runs; final runs use the full set."""
    d = external("minimal_pairs")
    idx = [i for _, g in d.groupby(["factor", "level", "label"]) for i in g.sample(min(len(g), n_per_cell), random_state=seed).index]
    return d.loc[sorted(idx)].reset_index(drop=True)


def own(n_items, seed, split, format_aug=True, weights="contrastive", n_replay=0, version=1):
    w = {"contrastive": gen_train.FAMILY_W, "naive": gen_train.NAIVE_W}[weights]
    df = pd.DataFrame(gen_train.generate(n_items, seed=seed, split=split, format_aug=format_aug, weights=w, version=version))
    if n_replay:
        from .replay import replay
        df = pd.concat([df, replay(n_replay, seed=seed, split=split)], ignore_index=True)
    return df


def decontaminate(df):
    """Drop rows whose normalized text equals any text of the external evaluation sets."""
    ext = external_norm_texts()
    hit = df.text.map(norm).isin(ext)
    return df[~hit].reset_index(drop=True), int(hit.sum())


def train_set(cfg):
    """cfg: n_items, data_seed, format_aug, weights, n_replay, gen_version (default 1)."""
    key = hashlib.sha1(json.dumps({k: v for k, v in cfg.items() if not (k == "gen_version" and v == 1)}, sort_keys=True).encode()).hexdigest()[:10]

    def make():
        df = own(cfg["n_items"], cfg["data_seed"], "train", cfg["format_aug"], cfg["weights"], cfg["n_replay"], cfg.get("gen_version", 1))
        df, n_hit = decontaminate(df.drop_duplicates("text"))
        df["decontam_dropped"] = n_hit
        return df
    return _cached(f"train_{key}", make)


def dev_set():
    def make():
        df = own(DEV["n_items"], DEV["seed"], "dev", True, "contrastive", DEV["n_replay"])
        df, _ = decontaminate(df.drop_duplicates("text"))
        return df
    return _cached("dev", make)
