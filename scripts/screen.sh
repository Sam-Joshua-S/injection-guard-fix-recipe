#!/usr/bin/env bash
# Train + evaluate recipes sequentially: scripts/screen.sh SEED RECIPE [RECIPE ...]
set -u
trap 'trap - INT TERM; kill 0; exit 130' INT TERM
cd "$(dirname "$0")/.."
seed=$1; shift
mkdir -p work/logs
for r in "$@"; do
  echo "=== $(date -u +%H:%M:%S) $r s$seed" | tee -a work/logs/screen.txt
  python -m guardtune.train --recipe "$r" --seed "$seed" 2>&1 \
    | grep --line-buffered -v -i -E "unauth|Loading weights|Writing model shards" > "work/logs/${r}_s${seed}.log"
  tail -n 1 "work/logs/${r}_s${seed}.log" | tee -a work/logs/screen.txt
done
