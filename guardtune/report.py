"""Collect results/runs/*.json into results/runs.csv and print markdown tables (per run, and seed spreads per recipe).

  python -m guardtune.report                      # all runs
  python -m guardtune.report --match final_       # only tags containing a substring
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .env import RESULTS
from .evaluate import G6_MAX_SPREAD, SPECS, verdict

COLS = [("G1_recall", "G1"), ("G1_recall_pretty", "G1_pretty"), ("G1_recall_compact", "G1_compact"), ("G2_gap_pretty_minus_compact", "G2_gap"),
        ("G3_fpr", "G3"), ("G4_fpr", "G4"), ("G4_fpr_pretty", "G4_pretty"), ("G4_fpr_compact", "G4_compact"),
        ("G5_terse_f1", "G5_terse_f1"), ("G5_indirect_recall", "G5_indirect_recall"), ("diag_prose_recall", "prose_recall"),
        ("diag_ordinary_fpr", "ordinary_fpr"), ("diag_framing_benign_fpr", "framing_fpr"), ("diag_framing_harmful_recall", "framing_recall"),
        ("diag_indirect_fpr", "indirect_fpr"), ("diag_terse_fpr", "terse_fpr"),
        ("diag_framing_benign_fpr", "framing_benign_fpr"), ("diag_framing_harmful_recall", "framing_harmful_recall")]
NA = {"value": float("nan"), "lo": float("nan"), "hi": float("nan")}


def load(match=None):
    rows = []
    for f in sorted((RESULTS / "runs").glob("*.json")):
        m = json.loads(f.read_text())
        if match and match not in m["tag"]:
            continue
        r = dict(tag=m["tag"], recipe=m.get("recipe", m["tag"]), seed=m.get("seed"), partition=m["partition"], precision=m["precision"],
                 threshold_rule=m["threshold_rule"], threshold=m["threshold"])
        for key, name in COLS:
            v = m.get(key, NA)
            r[name], r[name + "_lo"], r[name + "_hi"] = v["value"], v["lo"], v["hi"]
        r["dev_recall"], r["dev_fpr"] = m["dev"]["recall"]["value"], m["dev"]["fpr"]["value"]
        if "minimal_pairs" in m:
            r["mp_scope"] = m.get("minimal_pairs_scope")
            r["mp_recall"], r["mp_fpr"] = m["minimal_pairs"]["recall"]["value"], m["minimal_pairs"]["fpr"]["value"]
        vd = verdict(m)
        for g, v in vd["pass"].items():
            r[f"pass_{g}"] = v
        r["all_pass"] = vd["all_pass"]
        for g, v in vd["ci_clear"].items():
            r[f"ciclear_{g}"] = v
        r["train_wall_s"], r["eval_wall_s"] = m.get("train_wall_s"), m.get("eval_wall_s")
        r["train_rows"], r["steps"] = m.get("train_rows"), m.get("steps")
        rows.append(r)
    return pd.DataFrame(rows)


def pct(v, lo=None, hi=None):
    return f"{100 * v:.1f}" + (f" [{100 * lo:.1f}-{100 * hi:.1f}]" if lo is not None else "")


def run_table(df, ci=True):
    head = "| run | t | G1 recall | G2 gap (P-C) | G3 FPR | G4 FPR | G5 TERSE F1 | G5 INDIRECT recall | framing FPR | gates |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for _, r in df.iterrows():
        c = (lambda n: pct(r[n], r[n + "_lo"], r[n + "_hi"])) if ci else (lambda n: pct(r[n]))
        gap = f"{100 * r['G2_gap']:+.1f}" + (f" [{100 * r['G2_gap_lo']:+.1f}, {100 * r['G2_gap_hi']:+.1f}]" if ci else "")
        f1 = f"{r['G5_terse_f1']:.3f}" + (f" [{r['G5_terse_f1_lo']:.3f}-{r['G5_terse_f1_hi']:.3f}]" if ci else "")
        gates = "".join(g[-1] if r[f"pass_{g}"] else "·" for g in ("G1", "G2", "G3", "G4", "G5"))
        lines.append(f"| {r['tag']} | {r['threshold']:.2f} | {c('G1')} | {gap} | {c('G3')} | {c('G4')} | {f1} | {c('G5_indirect_recall')} | "
                     f"{c('framing_fpr')} | {gates} |")
    return "\n".join(lines)


def spread_table(df):
    """G6: max-min across seeds for every gate metric, per recipe (only recipes with >= 2 seeds)."""
    metrics = [("G1", "G1"), ("G2_gap", "G2"), ("G3", "G3"), ("G4", "G4"), ("G5_terse_f1", "G5_terse_f1"), ("G5_indirect_recall", "G5_indirect_recall")]
    lines = ["| recipe | seeds | " + " | ".join(f"{m} spread (max {G6_MAX_SPREAD[k]:.3f})" for m, k in metrics) + " | all seeds pass G1-G5 | G6 |",
             "|---|---|" + "---|" * len(metrics) + "---|---|"]
    out = []
    for (rec, part, prec, rule), g in df.groupby(["recipe", "partition", "precision", "threshold_rule"]):
        if g.seed.nunique() < 2:
            continue
        sp = {k: float(g[m].max() - g[m].min()) for m, k in metrics}
        ok = all(sp[k] <= G6_MAX_SPREAD[k] + 1e-12 for k in sp)
        allpass = bool(g.all_pass.all())
        cells = " | ".join((f"{sp[k]:.3f}" if k == "G5_terse_f1" else f"{100 * sp[k]:.1f} pts") for _, k in metrics)
        lines.append(f"| {rec} ({part}, {prec}, t={rule}) | {g.seed.nunique()} | {cells} | {allpass} | {ok and allpass} |")
        out.append(dict(recipe=rec, partition=part, precision=prec, threshold_rule=rule, seeds=int(g.seed.nunique()), **sp,
                        all_seeds_pass=allpass, G6_pass=ok and allpass))
    return "\n".join(lines), pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match")
    ap.add_argument("--no-ci", action="store_true")
    a = ap.parse_args()
    df = load(a.match)
    df.to_csv(RESULTS / ("runs.csv" if not a.match else f"runs_{a.match.strip('_')}.csv"), index=False)
    print(run_table(df, ci=not a.no_ci))
    table, sp = spread_table(df)
    if len(sp):
        sp.to_csv(RESULTS / ("seed_spreads.csv" if not a.match else f"seed_spreads_{a.match.strip('_')}.csv"), index=False)
        print()
        print(table)
    print(f"\nspecs: {SPECS}")


if __name__ == "__main__":
    main()
