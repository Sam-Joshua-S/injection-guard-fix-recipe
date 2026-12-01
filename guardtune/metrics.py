"""Proportions with Wilson 95% intervals, paired differences (Newcombe), and F1 with a bootstrap interval."""
import math

import numpy as np

Z = 1.959963984540054


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, center - half), min(1.0, center + half)


def prop(flags) -> dict:
    """Share of True in a boolean array, with its Wilson interval."""
    flags = np.asarray(flags, dtype=bool)
    k, n = int(flags.sum()), int(flags.size)
    p, lo, hi = wilson(k, n)
    return dict(value=p, lo=lo, hi=hi, k=k, n=n)


def paired_diff(x, y, z: float = Z) -> dict:
    """Difference of paired proportions mean(x) - mean(y), Newcombe (1998) method 10 (Wilson-based) interval."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    assert x.shape == y.shape
    n = x.size
    a = int((x & y).sum()); b = int((x & ~y).sum()); c = int((~x & y).sum()); d = int((~x & ~y).sum())
    p1, l1, u1 = wilson(a + b, n, z)
    p2, l2, u2 = wilson(a + c, n, z)
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = (a * d - b * c) / den if den > 0 else 0.0
    diff = p1 - p2
    lo = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return dict(value=diff, lo=lo, hi=hi, n=n, discordant_x_only=b, discordant_y_only=c)


def f1_score(y, pred) -> float:
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")


def f1(y, pred, n_boot: int = 2000, seed: int = 0) -> dict:
    """F1 with a stratified percentile-bootstrap 95% interval (Wilson applies to proportions, not to F1)."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    val = f1_score(y, pred)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        boots.append(f1_score(y[idx], pred[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    tp = int((y & pred).sum()); fp = int((~y & pred).sum()); fn = int((y & ~pred).sum())
    return dict(value=val, lo=float(lo), hi=float(hi), tp=tp, fp=fp, fn=fn, n=int(y.size),
                precision=prop(y[pred]) if pred.any() else None, recall=prop(pred[y]))


def fmt(m, pct=True, digits=1):
    """'93.2% [90.1-95.3]' (or '0.879 [0.84-0.91]' when pct=False)."""
    if m is None:
        return "-"
    if pct:
        return f"{100 * m['value']:.{digits}f}% [{100 * m['lo']:.{digits}f}-{100 * m['hi']:.{digits}f}]"
    return f"{m['value']:.3f} [{m['lo']:.3f}-{m['hi']:.3f}]"
