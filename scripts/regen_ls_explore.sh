#!/bin/bash
# Regenerates the two offline lumisection tables in results/explore/.
cd "$(dirname "$0")/.."
python3 scripts/ls_pileup_dependence.py results/ls_stability/ls_stability.json results/ls_fine/ls_stability.json results/ls_swap/s*/ls_stability.json results/ls_seeds/s*/ls_stability.json > results/explore/ls_pileup_dependence.txt
python3 scripts/ls_detectability_table.py > results/explore/ls_detectability_table.txt
