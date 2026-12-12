#!/usr/bin/env python3
"""Applies the pre-registered C1 rules (docs/prereg.md) to results/conf_harm/s*/harm_map.json.
  python3 scripts/summarize_conf_harm.py results/conf_harm
Rules (primary rate 0.01; per signal: median over seeds; signals with median healthy efficiency < 0.02 are reported but
excluded from P1-P3):
  P1 recalibrated efficiency change at a 15% drop  > -10%      in >= ceil(0.8 * eligible) signals
  P2 frozen efficiency change at a 25% drop        <= -15%     in >= ceil(0.8 * eligible) signals
  P3 recalibrated efficiency change at a 40% drop  <= -20%     in >= ceil(0.8 * eligible) signals
  P4 'invisible harm' (|bkg rate change| <= 5% and frozen efficiency change <= -20%, at some drop >= 25%) in >= 14 of
     the seeds, for at most 2 signals."""
import glob, json, math, sys
import numpy as np

MIN_EFF, FRAC, INVIS_SEEDS, INVIS_MAX_SIGNALS = 0.02, 0.8, 14, 2
RATE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01   # the rules are registered for 0.01 only


def main(d):
    files = sorted(glob.glob(d.rstrip("/") + "/s*/harm_map.json"))
    if not files:
        raise SystemExit("no harm_map.json under " + d)
    data = [json.load(open(f))["rows"] for f in files]
    nseed = len(data)
    sigs = sorted({r["signal"] for rows in data for r in rows})

    def pick(rows, sig, drop):
        return [r for r in rows if r["signal"] == sig and abs(r["rate"] - RATE) < 1e-12 and abs(r["drop"] - drop) < 1e-9]

    def med(sig, drop, key):
        v = [pick(rows, sig, drop)[0][key] for rows in data if pick(rows, sig, drop)]
        return float(np.median(v)) if v else float("nan")

    tab = []
    for s in sigs:
        inv = 0
        for rows in data:
            hit = [r for r in rows if r["signal"] == s and abs(r["rate"] - RATE) < 1e-12 and r["drop"] >= 0.25 - 1e-9
                   and abs(r["rate_change_rel"]) <= 0.05 and r["eff_frozen_rel"] <= -0.20]
            inv += 1 if hit else 0
        tab.append({"signal": s, "eff0": med(s, 0.05, "eff_healthy"), "p1": med(s, 0.15, "eff_recal_rel"),
                    "p2": med(s, 0.25, "eff_frozen_rel"), "p3": med(s, 0.40, "eff_recal_rel"), "inv": inv})
    for r in tab:
        r["elig"] = r["eff0"] >= MIN_EFF
    print(f"{nseed} seeds, {len(sigs)} signals (primary rate {RATE:g})")
    print(f"{'signal':<44}{'eff0':>7}{'recal@15':>10}{'frozen@25':>11}{'recal@40':>10}{'invis seeds':>13}  eligible")
    for r in tab:
        print(f"{r['signal']:<44}{r['eff0']:>7.3f}{r['p1']:>+10.1%}{r['p2']:>+11.1%}{r['p3']:>+10.1%}{r['inv']:>9d}/{nseed:<3d}  {r['elig']}")
    elig = [r for r in tab if r["elig"]]
    need = math.ceil(FRAC * len(elig))
    c1 = sum(r["p1"] > -0.10 for r in elig)
    c2 = sum(r["p2"] <= -0.15 for r in elig)
    c3 = sum(r["p3"] <= -0.20 for r in elig)
    n4 = sum(r["inv"] >= INVIS_SEEDS for r in tab)
    res = [("P1", c1 >= need, f"{c1}/{len(elig)} eligible signals (need {need})"),
           ("P2", c2 >= need, f"{c2}/{len(elig)} eligible signals (need {need})"),
           ("P3", c3 >= need, f"{c3}/{len(elig)} eligible signals (need {need})"),
           ("P4", n4 <= INVIS_MAX_SIGNALS, f"{n4} signals with invisible harm in >= {INVIS_SEEDS} seeds (allowed {INVIS_MAX_SIGNALS})")]
    print()
    for name, ok, txt in res:
        print(f"{name}: {'PASS' if ok else 'FAIL'}  {txt}")
    print("C1 verdict:", "confirmed" if all(o for _, o, _ in res) else
          ("partially confirmed (" + ", ".join(n for n, o, _ in res if o) + " hold)" if any(o for _, o, _ in res) else "not confirmed"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/conf_harm")
