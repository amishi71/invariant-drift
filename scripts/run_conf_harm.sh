#!/bin/bash
# C1: harm map on the 18 simulated signals never used in development (docs/prereg.md, confirmatory section).
# Same command as the development batch (scripts/run_robustness.sh) plus --signal-glob and --max-sig 300000.
cd "$(dirname "$0")/.."
mkdir -p results/conf_harm results/logs_conf
for s in $(seq 0 19); do
  [ -f results/conf_harm/s$s/harm_map.json ] && continue
  python3 scripts/harm_map.py --seed $s --signal-glob "data/real_cache/conf_*_valid.npz" --max-sig 300000 \
    --out-dir results/conf_harm/s$s > results/logs_conf/harm_s$s.log 2>&1
done
echo done > results/logs_conf/harm_done.txt
