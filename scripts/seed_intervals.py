#!/usr/bin/env python3
"""Seed-level and region-level intervals for the main detection numbers (replaces the optimistic pooled Wilson intervals).
Per seed: detection probability of the selected k (same selection rule as headline_tail.py). Mean over seeds with a 95%
bootstrap interval over seeds (8) and over data regions (seed % 4, the real independence unit; 4 clusters, so wide).
  python3 scripts/seed_intervals.py"""
import glob, json, math, re
import numpy as np

TARGET, DROPS, NREG = 0.05, [0.1, 0.15, 0.25], 4
EXPS = [("Real, B to A", "results/tail_h400_smallk/cross_B_to_A", True), ("Real, A to B", "results/tail_h400_smallk/cross_A_to_B", True),
        ("Simulation (C2)", "results/conf_c2/tail", False)]
KINDS = [("raw", "raw log-score"), ("resid", "residual"), ("tail q90", "tail rate q90"), ("tail q99", "tail rate q99")]
rng = np.random.default_rng(0)


def wilson_lo(a, n, z=1.96):
    p = a / n; d = 1 + z * z / n
    return (p + z * z / (2 * n)) / d - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d


def kind_of(fam):
    f = re.sub(r"[^a-z0-9.]+", " ", str(fam).lower())
    if "two" not in f:
        return None
    m = re.search(r"q[0-9.]+", f)
    if "tail" in f and m:
        return "tail " + m.group(0)
    return "raw" if ("raw" in f or "log" in f) else ("resid" if "resid" in f else None)


def load(d):
    out = []
    for f in sorted(glob.glob(d + "/*seed*.json")):
        s = int(re.search(r"seed(\d+)", f).group(1))
        out += [(s, kind_of(r["family"]), r) for r in json.load(open(f))["records"]
                if kind_of(r["family"]) and r["mode"] == "three_way" and abs(r["target"] - TARGET) < 1e-9]
    return out


def select(recs, kind):
    acc = {}
    for s, kd, r in recs:
        if kd != kind:
            continue
        a = acc.setdefault(round(r["k"], 4), [0, 0, 0, 0, 0, 0])
        a[0] += 1
        if r.get("cal_far") is None:
            continue
        a[1] += 1; a[2] += r.get("val_alarms", 0); a[3] += r.get("val_n", 0)
        for v in r.get("tune", {}).values():
            a[4] += v["detect"]; a[5] += v["n"]
    cand = [(a[4] / max(a[5], 1), k) for k, a in acc.items() if a[0] == a[1] and a[3] > 0 and wilson_lo(a[2], a[3]) <= TARGET]
    return max(cand)[1] if cand else None


def boot(vals, groups=None, n=10000):
    vals = np.asarray(vals, float)
    if groups is None:
        idx = rng.integers(0, len(vals), (n, len(vals)))
        m = vals[idx].mean(1)
    else:
        ids = sorted(set(groups)); gm = np.array([vals[[g == i for g in groups]].mean() for i in ids])
        m = gm[rng.integers(0, len(gm), (n, len(gm)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


print("Detection probability (mean over seeds [95% bootstrap CI over seeds] / [CI over regions]); selected k as in headline_tail.py")
for name, d, real in EXPS:
    recs = load(d)
    if not recs:
        continue
    print(f"\n{name}: {len({s for s, _, _ in recs})} seeds")
    print(f"{'monitor':<16}{'k':>6}" + "".join(f"{'drop ' + format(x, 'g'):>34}" for x in DROPS))
    for kind, label in KINDS:
        k = select(recs, kind)
        if k is None:
            print(f"{label:<16}{'-':>6}  no k with a valid FAR"); continue
        row = f"{label:<16}{k:>6g}"
        for dr in DROPS:
            per = {}
            for s, kd, r in recs:
                if kd == kind and abs(r["k"] - k) < 1e-9 and r.get("scenarios"):
                    sc = r["scenarios"].get(f"masked drop={dr:g}")
                    if sc:
                        per[s] = sc["detect"] / sc["n"]
            seeds = sorted(per); v = [per[s] for s in seeds]
            lo, hi = boot(v)
            txt = f"{100 * np.mean(v):.0f}% [{100 * lo:.0f},{100 * hi:.0f}]"
            if real:
                rlo, rhi = boot(v, [s % NREG for s in seeds]); txt += f" / [{100 * rlo:.0f},{100 * rhi:.0f}]"
            row += txt.rjust(34)
        print(row)
