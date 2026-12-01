"""Load the pinned base classifier or a fine-tuned checkpoint, and score texts (P(INJECTION))."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .env import base_model

EVAL_MAX_LEN = 1024


def load_tokenizer():
    """Always the base tokenizer at the pinned revision (it carries the built-in obfuscation normalizer)."""
    mid, rev = base_model()
    return AutoTokenizer.from_pretrained(mid, revision=rev)


def load_model(path=None):
    if path is None:
        mid, rev = base_model()
        m = AutoModelForSequenceClassification.from_pretrained(mid, revision=rev)
    else:
        m = AutoModelForSequenceClassification.from_pretrained(str(path))
    return m.eval()


def length_batches(lengths, tokens_per_batch, max_rows=256):
    """Indices grouped by similar length so that (max length x rows) stays under the token budget."""
    order = np.argsort(lengths, kind="stable")
    batches, cur, mx = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and (max(mx, L) * (len(cur) + 1) > tokens_per_batch or len(cur) >= max_rows):
            batches.append(cur)
            cur, mx = [], 0
        cur.append(int(i))
        mx = max(mx, L)
    if cur:
        batches.append(cur)
    return batches


def pad_batch(seqs, pad_id, multiple=1):
    L = -(-max(len(s) for s in seqs) // multiple) * multiple
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[j, : len(s)] = 1
    return ids, att


@torch.inference_mode()
def score(model, tok, texts, max_len=EVAL_MAX_LEN, bf16=False, tokens_per_batch=16384):
    texts = list(texts)
    enc = tok(texts, truncation=True, max_length=max_len)["input_ids"]
    lengths = np.array([len(e) for e in enc])
    out = np.zeros(len(texts), dtype=np.float64)
    model.eval()
    for b in length_batches(lengths, tokens_per_batch):
        ids, att = pad_batch([enc[i] for i in b], tok.pad_token_id)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            logits = model(input_ids=ids, attention_mask=att).logits.float()
        out[b] = torch.softmax(logits, -1)[:, 1].double().numpy()
    return out
