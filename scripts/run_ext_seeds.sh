#!/bin/bash
# Development tables: extend the cross-run tail experiments from 4 to 8 VAE seeds (seeds 4-7 reuse regions 0-3).
cd "$(dirname "$0")/.."
COMMON="--source real --design pu_spline --modes three_way span --n-tune 150 --h-max 400 --skip-existing \
 --k-values 0.01 0.02 0.05 0.1 0.25 0.5 --drops 0.05 0.1 0.15 0.25 0.4 --taus 400 3000 \
 --inject-set l1_calo --requantize 0.5 --n-regions 4 --seeds 0 1 2 3 4 5 6 7"
python3 scripts/matched_far_heldout_tail.py $COMMON \
  --cache-path data/real_cache/zb398183_ordered.npz --calib-cache data/real_cache/zb396102_ordered.npz \
  --tag cross_A_to_B_tail --out-dir results/tail_h400_smallk/cross_A_to_B > results/logs_conf/ext_A_to_B.log 2>&1
python3 scripts/matched_far_heldout_tail.py $COMMON \
  --cache-path data/real_cache/zb396102_ordered.npz --calib-cache data/real_cache/zb398183_ordered.npz \
  --tag cross_B_to_A_tailsmallk --out-dir results/tail_h400_smallk/cross_B_to_A > results/logs_conf/ext_B_to_A.log 2>&1
echo done > results/logs_conf/ext_done.txt
