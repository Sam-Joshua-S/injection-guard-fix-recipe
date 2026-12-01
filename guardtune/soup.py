"""Weight averaging of fine-tuned runs that share the base initialisation.

Uniform soup of seeds:
  python -m guardtune.soup --runs work/runs/final/s0 work/runs/final/s1 work/runs/final/s2 --out work/runs/final_soup/s012
Interpolation towards the base weights (WiSE-FT): theta = (1 - w) * mean(theta_runs) + w * theta_base
  python -m guardtune.soup --runs work/runs/final/s0 --base-weight 0.3 --out work/runs/final_wise30/s0
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def soup(run_dirs, out_dir, base_weight=0.0):
    from .env import base_snapshot
    run_dirs = [Path(r) for r in run_dirs]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [(r / "model.safetensors", (1 - base_weight) / len(run_dirs)) for r in run_dirs]
    if base_weight:
        sources.append((base_snapshot() / "model.safetensors", base_weight))
    acc = None
    for path, w in sources:
        sd = load_file(path)
        if acc is None:
            acc = {k: v.double() * w if v.is_floating_point() else v.clone() for k, v in sd.items()}
            continue
        assert sd.keys() == acc.keys(), f"parameter names differ in {path}"
        for k, v in sd.items():
            if v.is_floating_point():
                acc[k] += v.double() * w
    avg = {k: v.float().contiguous() if v.is_floating_point() else v.contiguous() for k, v in acc.items()}
    save_file(avg, out_dir / "model.safetensors", metadata={"format": "pt"})
    shutil.copy(run_dirs[0] / "config.json", out_dir / "config.json")
    metas = [json.loads((r / "train_meta.json").read_text()) for r in run_dirs if (r / "train_meta.json").exists()]
    (out_dir / "train_meta.json").write_text(json.dumps(dict(soup_of=[str(r) for r in run_dirs], base_weight=base_weight,
                                                             train_wall_s=sum(m["train_wall_s"] for m in metas),
                                                             config=metas[0]["config"] if metas else None), indent=1))
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-weight", type=float, default=0.0)
    ap.add_argument("--tag")
    ap.add_argument("--threshold", default="fixed")
    a = ap.parse_args()
    out = soup(a.runs, a.out, a.base_weight)
    if a.tag:
        from .evaluate import run, summary_line
        print(summary_line(run(out, a.tag, "open", bf16=True, mp="sub", threshold=a.threshold,
                               extra={"soup_of": a.runs, "base_weight": a.base_weight})))


if __name__ == "__main__":
    main()
