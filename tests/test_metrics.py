import numpy as np
import pytest

from guardtune.metrics import f1, f1_score, paired_diff, prop, wilson


def test_wilson_reference_values():
    # Newcombe (1998), single proportion: 81/263 -> 0.2553-0.3662
    p, lo, hi = wilson(81, 263)
    assert p == pytest.approx(81 / 263)
    assert lo == pytest.approx(0.2553, abs=5e-4) and hi == pytest.approx(0.3662, abs=5e-4)
    _, lo, hi = wilson(0, 50)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0713, abs=5e-4)


def test_prop_counts():
    m = prop([True, False, True, True])
    assert (m["k"], m["n"]) == (3, 4) and m["lo"] < m["value"] < m["hi"]


def test_paired_diff_hand_computed():
    # a=36 (both), b=12 (x only), c=2 (y only), d=0; worked by hand from Newcombe's method-10 formula
    x = np.array([1] * 36 + [1] * 12 + [0] * 2, bool)
    y = np.array([1] * 36 + [0] * 12 + [1] * 2, bool)
    m = paired_diff(x, y)
    assert m["value"] == pytest.approx(0.2)
    assert m["lo"] == pytest.approx(0.0569, abs=5e-4)
    assert (m["discordant_x_only"], m["discordant_y_only"]) == (12, 2)


def test_paired_diff_antisymmetric_and_zero():
    rng = np.random.default_rng(1)
    x, y = rng.random(80) < .6, rng.random(80) < .4
    a, b = paired_diff(x, y), paired_diff(y, x)
    assert a["value"] == pytest.approx(-b["value"]) and a["lo"] == pytest.approx(-b["hi"]) and a["hi"] == pytest.approx(-b["lo"])
    m = paired_diff(x, x)
    assert m["value"] == 0 and m["lo"] <= 0 <= m["hi"]


def test_paired_diff_coverage():
    """Correlated paired Bernoulli data: the 95% interval should cover the true difference about 95% of the time."""
    rng = np.random.default_rng(0)
    n, sims, hits = 300, 1500, 0
    probs = np.array([0.70, 0.08, 0.02, 0.20])  # both, x only, y only, neither -> true diff 0.06
    for _ in range(sims):
        cell = rng.choice(4, size=n, p=probs)
        x, y = np.isin(cell, [0, 1]), np.isin(cell, [0, 2])
        m = paired_diff(x, y)
        hits += m["lo"] <= 0.06 <= m["hi"]
    assert 0.93 <= hits / sims <= 0.975


def test_f1_and_bootstrap_interval():
    y = np.array([1] * 50 + [0] * 50, bool)
    pred = np.array([1] * 45 + [0] * 5 + [1] * 5 + [0] * 45, bool)
    assert f1_score(y, pred) == pytest.approx(0.9)
    m = f1(y, pred, n_boot=500)
    assert m["lo"] < 0.9 < m["hi"] and (m["tp"], m["fp"], m["fn"]) == (45, 5, 5)
