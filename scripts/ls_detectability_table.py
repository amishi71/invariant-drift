#!/usr/bin/env python3
"""Lumisection-scale detectability d' (per-LS shift / healthy LS-to-LS SD) by statistic and drop: median and range over
the saved VAE seeds, for each monitored run. Offline, from results/ls_*/ls_stability.json.
  python3 scripts/ls_detectability_table.py"""
import glob, json
import numpy as np

STATS = ["resid_mean_z", "logscore_mean_z", "tail_q90", "tail_q99", "tail_q99.9"]
GROUPS = [("monitor run 396102 (calibrated on 398183)",
           sorted(glob.glob("results/ls_stability/ls_stability.json") + glob.glob("results/ls_seeds/s*/ls_stability.json"))),
          ("monitor run 398183 (calibrated on 396102)", sorted(glob.glob("results/ls_swap/s*/ls_stability.json")))]
for title, files in GROUPS:
    if not files:
        continue
    D = [json.load(open(f))["detectability"] for f in files]
    drops = sorted(D[0], key=float)
    print(f"\n{title}: {len(files)} files; d' = |per-LS shift| / healthy LS-to-LS SD; median (min-max) over VAE seeds")
    print(f"{'drop':>6}" + "".join(f"{s:>24}" for s in STATS))
    for d in drops:
        row = f"{float(d):>6g}"
        for s in STATS:
            v = np.array([x[d][s]["d_long"] for x in D])
            row += f"{np.median(v):>10.1f} ({v.min():.1f}-{v.max():.1f})".rjust(24)
        print(row)
