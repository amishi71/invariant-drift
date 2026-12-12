#!/bin/bash
# Exploratory (NOT registered): the C1 harm map at tighter background fractions (1%, 0.1%, 0.01%, 0.003%), using all
# 10.4M events of run 396102 as background so that the tight thresholds are set by hundreds of events.
cd "$(dirname "$0")/.."
mkdir -p results/conf_harm_lowrate results/logs_conf
for s in $(seq 0 19); do
  [ -f results/conf_harm_lowrate/s$s/harm_map.json ] && continue
  python3 scripts/harm_map.py --seed $s --signal-glob "data/real_cache/conf_*_valid.npz" --max-sig 300000 \
    --rates 0.01 0.001 0.0001 0.00003 --bkg-events 10500000 \
    --out-dir results/conf_harm_lowrate/s$s > results/logs_conf/harm_lowrate_s$s.log 2>&1
done
echo done > results/logs_conf/harm_lowrate_done.txt
