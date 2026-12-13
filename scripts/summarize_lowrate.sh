#!/bin/bash
# Exploratory B1: applies the C1 rules and the harm-vs-baseline-efficiency table at each background fraction.
cd "$(dirname "$0")/.."
{
for r in 0.01 0.001 0.0001 0.00003; do
  echo "== background fraction $r"
  python3 scripts/summarize_conf_harm.py results/conf_harm_lowrate $r
done
} > results/logs_conf/lowrate_summary.log 2>&1
{
for r in 0.001 0.0001 0.00003; do
  echo "== background fraction $r"
  python3 scripts/explore_harm_vs_eff0.py results/conf_harm_lowrate $r
done
} > results/explore/harm_vs_eff0_lowrate.txt 2>&1
