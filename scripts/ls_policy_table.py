#!/usr/bin/env python3
"""Lumisection-scale CUSUM detection at a matched false-alarm budget, across all saved VAE seeds (offline; NOT registered).
Same shift-only iid model as scripts/ls_rebaseline.py (healthy LS bootstrapped, injected LS = healthy + measured mean
shift); h is set so that the healthy P(alarm within --tcal LS) = --alpha; detection = P(alarm within --horizon LS).
Policies: 'fixed' = nominal reference with h set as if there were no cross-run offset (the deployable fixed reference);
'rebase n' = reference re-estimated from n healthy LS of the monitored run (a fault present during warm-up is not modelled).
Median (min-max) over the saved seeds, per monitored run.
  python3 scripts/ls_policy_table.py"""
import argparse, glob, json
import numpy as np

STATS = ["resid_mean_z", "logscore_mean_z", "tail_q90", "tail_q99"]
NOM = {"tail_q90": 0.1, "tail_q99": 0.01}
GROUPS = [("monitor run 396102", sorted(glob.glob("results/ls_stability/ls_stability.json") + glob.glob("results/ls_seeds/s*/ls_stability.json"))),
          ("monitor run 398183", sorted(glob.glob("results/ls_swap/s*/ls_stability.json")))]


def paths_max(Z, k):
    N, T = Z.shape
    sp = np.zeros(N); sn = np.zeros(N); run = np.zeros(N); m = np.empty((N, T))
    for t in range(T):
        sp = np.maximum(0, sp + Z[:, t] - k); sn = np.maximum(0, sn - Z[:, t] - k)
        run = np.maximum(run, np.maximum(sp, sn)); m[:, t] = run
    return m


def one(d, stat, pol, a, rng):
    x = np.asarray(d["healthy"][stat], float); sd = float(d["long_sd"][stat]); ref0 = NOM.get(stat, 0.0)
    drops = sorted(d["detectability"], key=float)
    if pol == "fixed":
        ref = np.full(a.n, ref0); refc = np.full(a.n, x.mean())
    else:
        W = rng.integers(0, len(x), (a.n, pol)); ref = x[W].mean(1); refc = ref
    mh = paths_max((x[rng.integers(0, len(x), (a.n, a.tcal))] - refc[:, None]) / sd, a.k)
    h = float(np.quantile(mh[:, -1], 1 - a.alpha))
    if pol == "fixed":
        mh = paths_max((x[rng.integers(0, len(x), (a.n, a.tcal))] - ref[:, None]) / sd, a.k)
    far = float((mh[:, a.horizon - 1] > h).mean())
    det = []
    for dr in drops:
        sh = float(d["detectability"][dr][stat]["delta"])
        mf = paths_max((x[rng.integers(0, len(x), (a.n, a.horizon))] + sh - ref[:, None]) / sd, a.k)
        det.append(float((mf[:, -1] > h).mean()))
    return far, det, drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=0.5); ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tcal", type=int, default=100); ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--n", type=int, default=4000); ap.add_argument("--warm", type=int, default=30)
    a = ap.parse_args()
    print(f"CUSUM k={a.k} LS-SD; false-alarm budget {a.alpha:g} per {a.tcal} LS; detection = P(alarm within {a.horizon} LS)")
    for title, files in GROUPS:
        if not files:
            continue
        rng = np.random.default_rng(0)
        ds = [json.load(open(f)) for f in files]
        drops = sorted(ds[0]["detectability"], key=float)
        print(f"\n{title}: {len(files)} VAE seeds; median (min-max) detection probability")
        print(f"{'statistic':<17}{'policy':<12}{'FAR@H(horizon)':>14}" + "".join(f"{'drop ' + dr:>17}" for dr in drops))
        for stat in STATS:
            for pol in ("fixed", a.warm):
                R = [one(d, stat, pol, a, rng) for d in ds]
                far = np.array([r[0] for r in R]); det = np.array([r[1] for r in R])
                row = f"{stat:<17}{('fixed' if pol == 'fixed' else 'rebase n=%d' % pol):<12}" + f"{100 * np.median(far):.0f}% ({100 * far.min():.0f}-{100 * far.max():.0f})".rjust(14)
                for j in range(len(drops)):
                    row += f"{100 * np.median(det[:, j]):>8.0f}% ({100 * det[:, j].min():.0f}-{100 * det[:, j].max():.0f})".rjust(17)
                print(row)


if __name__ == "__main__":
    main()
