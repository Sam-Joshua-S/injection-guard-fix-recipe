#!/usr/bin/env bash
# One-command reproduction of the gate verdict: environment, tests, base-model evaluation, the final recipe on 3 seeds,
# SEALED-partition fp32 evaluation, and the report tables.
#
#   export DATASET_MINIMAL_PAIRS=... DATASET_TERSE=... DATASET_INDIRECT=... BASE_MODEL=... BASE_MODEL_REVISION=...
#   scripts/repro.sh                # full run (CPU: about 3 h; see EVIDENCE.md for measured wall times)
#   SEEDS="0 1 2 3 4" scripts/repro.sh
#
# The identifiers are passed at runtime only; never write their values into the repository.
set -euo pipefail
cd "$(dirname "$0")/.."
for v in DATASET_MINIMAL_PAIRS DATASET_TERSE DATASET_INDIRECT BASE_MODEL BASE_MODEL_REVISION; do
  [ -n "${!v:-}" ] || { echo "environment variable $v is not set" >&2; exit 1; }
done
RECIPE=${RECIPE:-r22_div1ep}
SEEDS=${SEEDS:-"0 1 2"}
THRESHOLD=${THRESHOLD:-fixed}

[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

python -m pytest -q tests
HAS_SEALED=0
python -c "import sys; from guardtune import gen_test as T; sys.exit(0 if 'sealed' in T.P else 1)" && HAS_SEALED=1
[ "$HAS_SEALED" = 1 ] || echo "sealed templates are not in this copy: skipping the sealed-partition evaluations" >&2
python -m guardtune.evaluate --model base --tag base_open_fp32 --fp32 --mp full --threshold "$THRESHOLD"
if [ "$HAS_SEALED" = 1 ]; then
  python -m guardtune.evaluate --model base --tag base_sealed_fp32 --sealed --fp32 --mp full --threshold "$THRESHOLD"
fi
for s in $SEEDS; do
  python -m guardtune.train --recipe "$RECIPE" --seed "$s" --no-eval
  python -m guardtune.evaluate --model "work/runs/$RECIPE/s$s" --tag "${RECIPE}_s${s}_open_fp32" --fp32 --mp full \
    --threshold "$THRESHOLD"
  if [ "$HAS_SEALED" = 1 ]; then
    python -m guardtune.evaluate --model "work/runs/$RECIPE/s$s" --tag "${RECIPE}_s${s}_sealed_fp32" --sealed --fp32 --mp full \
      --threshold "$THRESHOLD"
  fi
done
python -m guardtune.report --match fp32
