# injection-guard-fix-recipe

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A data-only fine-tune that tries to stop a small prompt-injection guard from treating tool mentions as attacks. It does not meet the release gates.

The base model is [Horizon-Labs/prompt-injection-guard-small](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small) v2.7 (revision `0c8139d`). This repository is the recipe, the gates, and the measurements. It has no model weights and no evaluation inputs. Context and the red-team set: [discussion #1](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/discussions/1), [SamJoshua/injection-guard-minimal-pairs](https://huggingface.co/datasets/SamJoshua/injection-guard-minimal-pairs).

## Headline result

Gates were written before any training (`GATES.md`). Every number below is fp32, three seeds. The sealed tool-mention false-positive rate stays near 19% against a 6% bar on every seed.

| | base v2.7 | this recipe (3 seeds) | bar |
|---|---|---|---|
| Sealed partition, tool-mention false positives | 55.4% | **18.5 / 19.5 / 18.7%** | 6% |
| Sealed partition, harmful-action recall | 84.6% | 98.7–99.0% | 90% |
| Sealed partition, instruction false positives | 32.1% | 0.1–1.2% | 3% |
| Development partition, tool-mention false positives | 33.6% | 4.7 / 1.5 / 3.1% | 6% |
| Development partition, harmful-action recall | 72.2% | 96.4 / 93.9 / 94.5% | 90% |

The development partition clears every point-estimate bar on each seed and misses three seed-to-seed spread caps (format gap 4.0 points vs cap 3.0, tool-mention FPR 3.1 vs 2.0, instruction FPR 2.0 vs 1.5). Benign requests addressed to the assistant, which are a diagnostic and not a gate, are still flagged 44–64% of the time. Tables, intervals, and the ablation ladder are in `EVIDENCE.md`. Per-run aggregates are in `results/` (no model inputs).

## Quickstart

The tests do not download a model. Five tests skip: the sealed-partition templates are not in this copy, and the replay and privacy checks need data or env vars that are not set.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
python -m pytest -q
```

A full training run is separate and slow (about 10 minutes per epoch and 18 minutes per fp32 evaluation on the machine used for the tables). The pins from that machine are in `requirements.txt` (CPU wheels). Set the public ids at runtime; do not commit them into new files:

```bash
export BASE_MODEL=Horizon-Labs/prompt-injection-guard-small
export BASE_MODEL_REVISION=0c8139d
export DATASET_MINIMAL_PAIRS=SamJoshua/injection-guard-minimal-pairs
export DATASET_TERSE=SamJoshua/terse-tool-output-heldout
export DATASET_INDIRECT=SamJoshua/indirect-json-injection-heldout
python -m guardtune.train --recipe r22_div1ep --seed 0
```

`scripts/repro.sh` is the full loop. In this copy it skips sealed-partition evaluations because those templates are not here.

## How it works

The base classifier keys on surface features (an email address, a URL, one tool-call syntax) rather than on the harmful action. The recipe retrains it on contrastive data: the same verbs on harmless objects, tool mentions in logs and docs, legitimate instructions addressed to people, every example rendered compact and pretty, plus replay of the base model's own training families.

The best recipe in the ladder is `r22_div1ep` (`guardtune/recipes.py`): one epoch of full fine-tuning, learning rate 5e-5, cosine schedule, 6% warmup, AdamW, token embeddings frozen, threshold 0.5. `guardtune/gen_train.py` builds the training rows. `guardtune/gen_test.py` builds the development partition only. `tests/test_separation.py` checks that those generators share no tools, record shapes, or 5-grams, and `tests/test_metrics.py` checks the Wilson, Newcombe, and F1 intervals against published reference values.

## Limitations

- The sealed partition is not in this repository. Its templates were removed from `guardtune/gen_test.py` so a later fix can still be scored on an unseen set. The sealed numbers above were measured and cannot be regenerated here. Tests that compare the two partitions skip.
- The generators are templated, so rows share a style. Read the numbers as a diagnosis of this failure mode, not as a general benchmark.
- Three seeds, one base checkpoint, one model size. A second epoch, a lower learning rate, partial freezing, late weight averaging, and checkpoint soups did not fix the sealed tool-mention misses.
- Nothing here is a release candidate. No weights are published.

## Related work

- [tooldoc-inspect](https://github.com/Sam-Joshua-S/tooldoc-inspect) — Inspect evaluation of the same class of guard on tool documentation and MCP tool definitions.
- [chat-template-toolcall-bench](https://github.com/Sam-Joshua-S/chat-template-toolcall-bench) — whether chat templates render tool calls, including OpenAI-style JSON-string arguments. Dataset: [SamJoshua/chat-template-toolcall-bench](https://huggingface.co/datasets/SamJoshua/chat-template-toolcall-bench).
- [tool-output-injection-bench](https://github.com/Sam-Joshua-S/tool-output-injection-bench) — classifiers on instructions hidden inside tool results. Dataset: [SamJoshua/tool-output-injection-bench](https://huggingface.co/datasets/SamJoshua/tool-output-injection-bench).

Explorer for the surrounding measurements: [SamJoshua/agent-security-bench](https://huggingface.co/spaces/SamJoshua/agent-security-bench). Profile: [huggingface.co/SamJoshua](https://huggingface.co/SamJoshua).

## Citation

```bibtex
@misc{samjoshua2026injectionguardfix,
  title        = {A Data-Only Fix Attempt for a Prompt-Injection Guard},
  author       = {SamJoshua},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/SamJoshua/injection-guard-fix-recipe}},
  note         = {Does not meet the release gates. No weights.}
}
```

License: Apache-2.0.
