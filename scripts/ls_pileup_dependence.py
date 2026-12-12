#!/usr/bin/env python3
"""Exploratory (offline, from the saved lumisection files; NOT registered): how much of the LS-to-LS variation of each
statistic is explained by the LS-averaged pileup, and does pileup add anything beyond a smooth trend in time? If pileup
explains little, a pileup-corrected rate alarm cannot beat a plain one.
  python3 scripts/ls_pileup_dependence.py results/ls_stability/ls_stability.json results/ls_swap/s0/ls_stability.json ..."""
import json, sys
import numpy as np

STATS = ["resid_mean_z", "logscore_mean_z", "tail_q90", "tail_q99"]


def resid_sd(X, x):
    c, *_ = np.linalg.lstsq(X, x, rcond=None)
    return float((x - X @ c).std())


def analyse(path):
    d = json.load(open(path))
    pu = np.asarray(d["pileup_per_ls"], dtype=float)
    n = np.asarray(d["healthy"]["n"], dtype=float)
    keep = n >= 0.2 * np.median(n)                      # drop very short lumisections at the ends
    pu = pu[keep]
    t = np.arange(len(pu), dtype=float)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-12)
    one = np.ones_like(pu)
    Xp = np.column_stack([one, z(pu), z(pu) ** 2])
    Xt = np.column_stack([one, z(t), z(t) ** 2])
    Xb = np.column_stack([one, z(pu), z(t), z(t) ** 2])
    out = {"n_ls": int(keep.sum()), "pu_min": float(pu.min()), "pu_max": float(pu.max()),
           "n_pu": int(len(np.unique(pu.round(2)))), "corr_pu_time": float(np.corrcoef(pu, t)[0, 1])}
    for s in STATS:
        x = np.asarray(d["healthy"][s], dtype=float)[keep]
        sd0, sp, st, sb = x.std(), resid_sd(Xp, x), resid_sd(Xt, x), resid_sd(Xb, x)
        out[s] = {"r2_pu": 1 - (sp / sd0) ** 2, "gain_pu": sd0 / sp, "gain_time": sd0 / st, "gain_pu_beyond_time": st / sb}
    return out


def main(paths):
    rows = [(p, analyse(p)) for p in paths]
    print(f"{'file':<34}{'n_LS':>5}{'pu range':>12}{'#pu':>4}{'corr(pu,t)':>11}")
    for p, o in rows:
        print(f"{p.replace('results/', '').replace('/ls_stability.json', ''):<34}{o['n_ls']:>5}{o['pu_min']:>6.1f}-{o['pu_max']:<5.1f}{o['n_pu']:>4}{o['corr_pu_time']:>11.2f}")
    print("\nSD gain = SD of the healthy per-LS series / SD after the fit (the factor by which d' would improve).")
    print(f"{'statistic':<17}{'R2(pileup, quad)':>18}{'gain: pileup':>14}{'gain: time':>12}{'pileup beyond time':>20}   (median over files)")
    for s in STATS:
        med = lambda k: float(np.median([o[s][k] for _, o in rows]))
        print(f"{s:<17}{med('r2_pu'):>18.2f}{med('gain_pu'):>14.2f}{med('gain_time'):>12.2f}{med('gain_pu_beyond_time'):>20.2f}")
    print("\nper file (R2 pileup | gain pileup | gain pileup beyond time) for the rate statistics:")
    for p, o in rows:
        print(f"{p.replace('results/', '').replace('/ls_stability.json', ''):<34}" + "   ".join(
            f"{s}: {o[s]['r2_pu']:.2f} {o[s]['gain_pu']:.2f} {o[s]['gain_pu_beyond_time']:.2f}" for s in ("tail_q90", "tail_q99")))


if __name__ == "__main__":
    main(sys.argv[1:])
