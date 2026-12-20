#!/usr/bin/env bash
# reproduce_all.sh -- regenerate every summary table and figure from the saved results (no retraining, no data
# download) and check each summary against the committed log. About a minute.
#   bash scripts/reproduce_all.sh
# Outputs go to results/reproduced/ (summaries) and results/reproduced/figures/ (figures); nothing tracked is changed.
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
OUT=results/reproduced
mkdir -p "$OUT/figures"
fail=0
chk() {  # name, committed copy, command...
  name="$1"; ref="$2"; shift 2
  "$@" > "$OUT/$name.txt" 2>&1 || { echo "[FAIL ] $name: command failed (see $OUT/$name.txt)"; fail=1; return; }
  if [ ! -f "$ref" ]; then echo "[ ??? ] $name: no committed copy at $ref"; return; fi
  if diff -q "$OUT/$name.txt" "$ref" > /dev/null; then echo "[ OK  ] $name matches $ref"
  else echo "[DIFF ] $name differs from $ref (see $OUT/$name.txt)"; fail=1; fi
}
chk c1_summary        results/logs_conf/c1_summary.log           $PY scripts/summarize_conf_harm.py results/conf_harm
chk c2_summary        results/logs_conf/c2_summary.log           $PY scripts/summarize_conf_c2.py results/conf_c2/burnin.json results/conf_c2/tail
chk headline_tail     results/logs_conf/headline_tail_8seeds.log $PY scripts/headline_tail.py results/tail_h400_smallk/cross_B_to_A results/tail_h400_smallk/cross_A_to_B
chk threshold_vs_k    results/explore/threshold_vs_k.txt         $PY scripts/explore_threshold_vs_k.py
chk harm_vs_eff0      results/explore/harm_vs_eff0.txt           $PY scripts/explore_harm_vs_eff0.py results/conf_harm
chk ls_pileup         results/explore/ls_pileup_dependence.txt   $PY scripts/ls_pileup_dependence.py results/ls_stability/ls_stability.json results/ls_fine/ls_stability.json results/ls_swap/s*/ls_stability.json results/ls_seeds/s*/ls_stability.json
chk ls_detectability  results/explore/ls_detectability_table.txt $PY scripts/ls_detectability_table.py
chk seed_intervals    results/explore/seed_intervals.txt         $PY scripts/seed_intervals.py
chk ls_policy         results/explore/ls_policy_table.txt        $PY scripts/ls_policy_table.py
if [ -d results/l1_validity_h400 ]; then
  $PY scripts/headline_table.py results/l1_validity_h400 > "$OUT/headline_table_h400.txt" 2>&1 \
    && echo "[ OK  ] headline_table (validity matrix) written to $OUT/headline_table_h400.txt" \
    || { echo "[FAIL ] headline_table"; fail=1; }
fi
if (export FIG_DIR="$OUT/figures"; $PY scripts/make_figures.py && $PY scripts/make_figures_b.py) > "$OUT/make_figures.txt" 2>&1; then
  echo "[ OK  ] figures written to $OUT/figures/"
else echo "[FAIL ] make_figures (see $OUT/make_figures.txt)"; fail=1; fi
[ "$fail" = 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit "$fail"
