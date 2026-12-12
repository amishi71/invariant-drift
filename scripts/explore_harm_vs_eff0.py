#!/usr/bin/env python3
"""Post-hoc exploratory (NOT registered): how the C1 harm numbers depend on the baseline signal efficiency.
  python3 scripts/explore_harm_vs_eff0.py results/conf_harm"""
import glob, json, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/conf_harm"
RATE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
data = [json.load(open(f))["rows"] for f in sorted(glob.glob(d.rstrip("/") + "/s*/harm_map.json"))]
if not data:
    raise SystemExit("no harm_map.json under " + d)
sigs = sorted({r["signal"] for rows in data for r in rows})


def med(sig, drop, key):
    v = [r[key] for rows in data for r in rows
         if r["signal"] == sig and abs(r["rate"] - RATE) < 1e-12 and abs(r["drop"] - drop) < 1e-9]
    return float(np.median(v))


tab = np.array([[med(s, 0.05, "eff_healthy"), med(s, 0.15, "eff_recal_rel"),
                 med(s, 0.25, "eff_frozen_rel"), med(s, 0.40, "eff_recal_rel")] for s in sigs])
rank = lambda x: np.argsort(np.argsort(x)).astype(float)
names = ["recal@15", "frozen@25", "recal@40"]
print(f"{len(sigs)} signals, {len(data)} seeds; Spearman correlation of baseline efficiency eff0 with:")
for j, n in enumerate(names, start=1):
    print(f"  {n:<10} rho = {np.corrcoef(rank(tab[:, 0]), rank(tab[:, j]))[0, 1]:+.2f}")
cut = float(np.median(tab[:, 0]))
lo, hi = tab[tab[:, 0] < cut], tab[tab[:, 0] >= cut]
print(f"median split at eff0 = {cut:.2f}  (n = {len(lo)} below, {len(hi)} at or above)")
for j, n in enumerate(names, start=1):
    print(f"  {n:<10} median change: below {np.median(lo[:, j]):+.1%}   at/above {np.median(hi[:, j]):+.1%}")
