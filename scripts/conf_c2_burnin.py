#!/usr/bin/env python3
"""C2 burn-in diagnostics (docs/prereg.md, stage B). Uses ONLY the calibration quarter of the SingleNeutrino simulation
(events 40,000..300,000 of conf_singleneutrino_valid.npz, which no monitoring window can contain). For each VAE seed it
trains the proxy VAE exactly as the evaluation will, then measures on those events: R^2 of the log-score on the
covariates, and the z-shift that each masked drop produces in the raw log-score and in the residual.
  python3 scripts/conf_c2_burnin.py --seeds 0 1 2 3 4 5 6 7"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.calibration_split import build_split_calibration, residualize
from src.drift_sim.real_data_injection import load_real_feature_pool
from src.injection_sets import INJECTION_SETS, inject_masked_cols

S_HIGH, S_NULL = 0.11, 0.04     # pre-registered constants (docs/prereg.md)


def siegmund_h(k, window=2500, far=0.05):
    """Gaussian i.i.d. approximation of the two-sided CUSUM threshold for a false-alarm probability `far` per window."""
    arl_one = 2.0 * window / far
    target = arl_one * 2 * k * k
    lo, hi = 1e-9, 80.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.exp(mid) - mid - 1 < target else (lo, mid)
    return 0.5 * (lo + hi) / (2 * k) - 1.166


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-cache", default="data/real_cache/conf_singleneutrino_valid.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--drops", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.25, 0.4])
    ap.add_argument("--vae-epochs", type=int, default=40)
    ap.add_argument("--design", default="pu_spline")
    ap.add_argument("--out", default="results/conf_c2/burnin.json")
    a = ap.parse_args()
    F, P, J = load_real_feature_pool(a.calib_cache)
    L = len(F) // 4
    F, P, J = F[:L], P[:L], J[:L]
    cols = INJECTION_SETS["l1_calo"]
    per = {}
    for seed in a.seeds:
        sc = build_split_calibration(F, P, J, mode="three_way", n_vae=20_000, n_reg=10_000, n_ref=10_000,
                                     seed=seed, vae_epochs=a.vae_epochs, design=a.design, n_knots=8)
        sl = slice(sc.reserved_end, L)
        s0, r0 = residualize(sc, F[sl], P[sl], J[sl])
        y0 = np.log(np.clip(s0, 1e-12, None))
        fitted = sc.calib.predict(P[sl], J[sl], np.ones(len(y0)))
        rec = {"r2": float(1 - np.var(y0 - fitted) / np.var(y0)), "n_diag": int(len(y0)), "z_raw": {}, "z_resid": {}}
        sd_raw, sd_res = float(sc.ref_logscores.std()), float(sc.ref_residuals.std())
        for d in a.drops:
            si, ri = residualize(sc, inject_masked_cols(F[sl], d, cols, 0.5), P[sl], J[sl])
            yi = np.log(np.clip(si, 1e-12, None))
            rec["z_raw"][f"{d:g}"] = float((yi.mean() - y0.mean()) / sd_raw)
            rec["z_resid"][f"{d:g}"] = float((ri.mean() - r0.mean()) / sd_res)
        per[str(seed)] = rec
        print(f"seed {seed}: R2 {rec['r2']:.3f}  z_raw {rec['z_raw']}  z_resid {rec['z_resid']}", flush=True)
    med = lambda f: float(np.median([f(r) for r in per.values()]))
    out = {"seeds": a.seeds, "per_seed": per, "constants": {"S_HIGH": S_HIGH, "S_NULL": S_NULL},
           "siegmund_h_k0.05": siegmund_h(0.05), "median": {"r2": med(lambda r: r["r2"]), "z_raw": {}, "z_resid": {}, "rho": {}}}
    for d in a.drops:
        k = f"{d:g}"
        zr, zs = med(lambda r: r["z_raw"][k]), med(lambda r: r["z_resid"][k])
        out["median"]["z_raw"][k], out["median"]["z_resid"][k] = zr, zs
        out["median"]["rho"][k] = abs(zs) / abs(zr) if abs(zr) > 0.005 else None
    cls = lambda z: "high" if abs(z) >= S_HIGH else ("null" if abs(z) <= S_NULL else "open")
    out["predicted_class"] = {"resid": {k: cls(v) for k, v in out["median"]["z_resid"].items()},
                              "raw": {k: cls(v) for k, v in out["median"]["z_raw"].items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("\nmedian R2 %.3f; Gaussian-theory h(k=0.05) = %.1f" % (out["median"]["r2"], out["siegmund_h_k0.05"]))
    print("drop   z_raw  z_resid   rho   class(resid)  class(raw)")
    for d in a.drops:
        k = f"{d:g}"
        rho = out["median"]["rho"][k]
        print(f"{k:>5} {out['median']['z_raw'][k]:+7.3f} {out['median']['z_resid'][k]:+8.3f} "
              f"{'  n/a' if rho is None else f'{rho:5.2f}'}   {out['predicted_class']['resid'][k]:<12}  {out['predicted_class']['raw'][k]}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
