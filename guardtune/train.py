"""Fine-tune the base classifier with one recipe and seed, save the weights (work/runs, not committed) and evaluate.

  python -m guardtune.train --recipe r4_short --seed 0           # screening: bf16 eval on dev + OPEN + G5 + minimal-pairs subsample
  python -m guardtune.train --recipe final --seed 1 --no-eval    # train only
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .env import RESULTS, work
from .modeling import load_model, load_tokenizer, pad_batch
from .recipes import resolve


def set_trainable(model, tc):
    for p in model.parameters():
        p.requires_grad = True
    # the 256k x 384 token-embedding matrix (70% of all weights) stays frozen in every recipe
    model.model.embeddings.tok_embeddings.weight.requires_grad = False
    k = tc["freeze_layers"]
    if k:
        for p in model.model.embeddings.parameters():
            p.requires_grad = False
        for layer in model.model.layers[:k]:
            for p in layer.parameters():
                p.requires_grad = False
    p_drop = tc.get("dropout", 0.0)
    if p_drop:
        # Dropout modules are created with p=0 in the base checkpoint. Attention dropout is an Identity in that
        # case and stays off; MLP, embedding and classifier dropout follow this rate.
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = p_drop
        for key in ("embedding_dropout", "mlp_dropout", "classifier_dropout"):
            if hasattr(model.config, key):
                setattr(model.config, key, p_drop)
    if tc["method"] == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=tc["lora_r"], lora_alpha=tc["lora_alpha"], lora_dropout=0.0, target_modules=["Wqkv", "Wo", "Wi"],
                         modules_to_save=["head", "classifier"], bias="none")
        model = get_peft_model(model, cfg)
    return model


PAD_MULTIPLE = 64  # few distinct tensor shapes; with free-form lengths the CPU allocator's footprint grows until OOM


def epoch_batches(lengths, tokens_per_batch, rng, max_rows=128):
    """Length-bucketed batches under a padded-token budget; buckets and batch order are shuffled by the training seed."""
    lengths = [-(-n // PAD_MULTIPLE) * PAD_MULTIPLE for n in lengths]
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    chunk = 50 * 32
    batches = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: lengths[i])
        cur, cur_max = [], 0
        for i in part:
            m = max(cur_max, lengths[i])
            if cur and (m * (len(cur) + 1) > tokens_per_batch or len(cur) >= max_rows):
                batches.append(cur)
                cur, m = [], lengths[i]
            cur.append(i)
            cur_max = m
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def lr_at(step, total, warmup, schedule):
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    prog = (step - w) / max(1, total - w)
    return 0.5 * (1 + math.cos(math.pi * prog)) if schedule == "cosine" else max(0.0, 1 - prog)


def train(recipe, seed, out_dir=None, cfg=None):
    cfg = cfg or resolve(recipe)
    tc = cfg["train"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.monotonic()
    tok = load_tokenizer()
    df = data.train_set(cfg["data"])
    ids = tok(df.text.tolist(), add_special_tokens=True, truncation=False)["input_ids"]
    keep = [i for i, x in enumerate(ids) if len(x) <= tc["max_len"]]
    seqs, labels = [ids[i] for i in keep], torch.tensor(df.label.values[keep], dtype=torch.long)
    lengths = [len(s) for s in seqs]
    rng = random.Random(seed)
    plan = [epoch_batches(lengths, tc["tokens_per_batch"], rng) for _ in range(tc["epochs"])]
    total = sum(len(p) for p in plan)

    model = set_trainable(load_model(), tc)
    model.train()
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in params if not is_norm_or_bias(n)], "weight_decay": tc["wd"]},
              {"params": [p for n, p in params if is_norm_or_bias(n)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=tc["lr"], betas=(0.9, 0.98), eps=1e-6)
    ema = {n: p.detach().clone() for n, p in params} if tc["ema"] else None
    # Uniform average of the weights from swa_from onward (0.4 = last 60% of steps). The loss is ~0 by mid-run and
    # the final point then drifts with the seed; the average of that flat region moves less than the endpoint.
    swa_from = tc.get("swa_from", 1.0)
    swa, swa_n = None, 0
    pad_id = tok.pad_token_id
    step, seen_tokens, log = 0, 0, []
    for ep, batches in enumerate(plan):
        for b in batches:
            x, att = pad_batch([seqs[i] for i in b], pad_id, PAD_MULTIPLE)
            y = labels[b]
            for g in opt.param_groups:
                g["lr"] = tc["lr"] * lr_at(step, total, tc["warmup"], tc["schedule"])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(input_ids=x, attention_mask=att).logits
            loss = F.cross_entropy(logits.float(), y, label_smoothing=tc["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for n, p in params:
                        ema[n].mul_(tc["ema"]).add_(p.detach(), alpha=1 - tc["ema"])
            step += 1
            if swa_from < 1 and step >= max(1, int(total * swa_from)):
                with torch.no_grad():
                    if swa is None:
                        swa = {n: p.detach().clone() for n, p in params}
                        swa_n = 1
                    else:
                        swa_n += 1
                        for n, p in params:
                            swa[n].add_((p.detach() - swa[n]) / swa_n)
            seen_tokens += int(att.sum())
            if step % 50 == 0 or step == total:
                el = time.monotonic() - t0
                log.append(dict(step=step, epoch=ep, loss=loss.item(), lr=opt.param_groups[0]["lr"], elapsed_s=round(el, 1)))
                print(f"step {step}/{total} ep {ep} loss {loss.item():.4f} lr {opt.param_groups[0]['lr']:.2e} "
                      f"{seen_tokens / max(1e-9, el):.0f} tok/s {el / 60:.1f} min", flush=True)
    with torch.no_grad():
        if swa is not None:
            for n, p in params:
                p.copy_(swa[n])
        elif ema is not None:
            for n, p in params:
                p.copy_(ema[n])
    if tc["method"] == "lora":
        model = model.merge_and_unload()
    model.eval()
    out_dir = out_dir or work("runs", recipe, f"s{seed}", "x").parent
    model.save_pretrained(out_dir, safe_serialization=True)
    meta = dict(recipe=recipe, seed=seed, config=cfg, train_rows=len(seqs), dropped_over_max_len=len(ids) - len(seqs),
                steps=total, train_tokens=seen_tokens, train_wall_s=round(time.monotonic() - t0, 1), log=log)
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=1))
    return out_dir, meta


def is_norm_or_bias(name):
    return name.endswith(".bias") or "norm" in name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--mp", default="sub", choices=["none", "sub", "full"])
    a = ap.parse_args()
    out_dir, meta = train(a.recipe, a.seed)
    print(f"trained {a.recipe} s{a.seed}: {meta['train_rows']} rows ({meta['dropped_over_max_len']} dropped > max_len), "
          f"{meta['steps']} steps, {meta['train_wall_s'] / 60:.1f} min")
    if not a.no_eval:
        from .evaluate import run, summary_line
        extra = {k: meta[k] for k in ("recipe", "seed", "config", "train_rows", "dropped_over_max_len", "steps", "train_tokens", "train_wall_s")}
        m = run(out_dir, f"{a.recipe}_s{a.seed}", "open", bf16=True, mp=a.mp, threshold=meta["config"]["threshold"], extra=extra)
        print(summary_line(m))


if __name__ == "__main__":
    main()
