#!/usr/bin/env python3
"""Two further paper figures from saved results (no retraining): F5 harm against background fraction (exploratory B1),
F6 lumisection-scale policies (exploratory, offline). Writes PNG and PDF to $FIG_DIR (default figures/).
  python3 scripts/make_figures_b.py"""
import glob, importlib.util, json, os
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.environ.get("FIG_DIR", "figures")
os.makedirs(FIG, exist_ok=True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG}/{name}.png and .pdf")


# ---- F5: harm vs background fraction
files = sorted(glob.glob("results/conf_harm_lowrate/s*/harm_map.json"))
if files:
    rows = [json.load(open(f))["rows"] for f in files]
    sigs = sorted({r["signal"] for rr in rows for r in rr})
    rates = [0.01, 0.001, 0.0001, 0.00003]

    def med(sig, rate, drop, key):
        v = [r[key] for rr in rows for r in rr if r["signal"] == sig and abs(r["rate"] - rate) < 1e-12 and abs(r["drop"] - drop) < 1e-9]
        return float(np.median(v)) if v else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, key, drop, ttl in zip(axes, ("eff_frozen_rel", "eff_recal_rel"), (0.25, 0.40),
                                  ("threshold frozen, 25% drop", "threshold recalibrated, 40% drop")):
        n_el = []
        for sg in sigs:
            ys = [100 * med(sg, r, drop, key) if med(sg, r, 0.05, "eff_healthy") >= 0.02 else np.nan for r in rates]
            ax.plot(range(len(rates)), ys, "-o", ms=2.5, lw=0.8, color="0.65")
        meds = []
        for r in rates:
            el = [sg for sg in sigs if med(sg, r, 0.05, "eff_healthy") >= 0.02]
            n_el.append(len(el))
            meds.append(100 * np.median([med(sg, r, drop, key) for sg in el]) if el else np.nan)
        ax.plot(range(len(rates)), meds, "-s", color="C3", lw=2, ms=5, label="median over eligible signals")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels([f"{100 * r:g}%\n({n} signals)" for r, n in zip(rates, n_el)], fontsize=7)
        ax.set(title=ttl, xlabel="background fraction (eligible signals)")
    axes[0].set_ylabel("median signal-efficiency change (%)")
    axes[0].legend(fontsize=7, loc="lower left")
    save(fig, "F5_harm_vs_background_fraction")

# ---- F6: lumisection-scale policies
if glob.glob("results/ls_stability/ls_stability.json"):
    spec = importlib.util.spec_from_file_location("ls_policy_table", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ls_policy_table.py"))
    pol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pol)
    a = SimpleNamespace(k=0.5, alpha=0.05, tcal=100, horizon=20, n=4000, warm=30)
    labels = {"resid_mean_z": "residual mean", "logscore_mean_z": "raw log-score mean", "tail_q90": "tail fraction q90", "tail_q99": "tail fraction q99"}
    cols = {"resid_mean_z": "C1", "logscore_mean_z": "C0", "tail_q90": "C2", "tail_q99": "C3"}
    res, fixed_far = {}, {}
    for title, fl in pol.GROUPS:
        if not fl:
            continue
        rng = np.random.default_rng(0)
        ds = [json.load(open(f)) for f in fl]
        for st in pol.STATS:
            R = [pol.one(d, st, a.warm, a, rng) for d in ds]
            res[(title, st)] = (np.array([r[1] for r in R]), R[0][2])
            fixed_far[(title, st)] = np.array([pol.one(d, st, "fixed", a, rng)[0] for d in ds])
    groups = [t for t, fl in pol.GROUPS if fl]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, g in zip(axes[:2], groups):
        for j, st in enumerate(pol.STATS):
            det, drops = res[(g, st)]
            x = np.arange(len(drops)) + (j - 1.5) * 0.15
            m = 100 * np.median(det, 0)
            ax.errorbar(x, m, yerr=[m - 100 * det.min(0), 100 * det.max(0) - m], fmt="o", ms=4, capsize=2, lw=1, color=cols[st], label=labels[st])
        ax.set_xticks(np.arange(len(drops))); ax.set_xticklabels([f"{int(float(d) * 100)}%" for d in drops])
        ax.set_title(g.replace("monitor run", "monitored run") + "\nre-baselined reference (30 LS)", fontsize=8)
        ax.set(xlabel="masked-channel drop", ylim=(-3, 103))
    axes[0].set_ylabel("P(alarm within 20 LS) (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.36, -0.17))
    w = 0.38
    for i, g in enumerate(groups):
        m = [100 * np.median(fixed_far[(g, st)]) for st in pol.STATS]
        lo = [100 * np.min(fixed_far[(g, st)]) for st in pol.STATS]
        hi = [100 * np.max(fixed_far[(g, st)]) for st in pol.STATS]
        axes[2].bar(np.arange(len(pol.STATS)) + (i - 0.5) * w, m, w, yerr=[np.array(m) - lo, np.array(hi) - m], capsize=2, label=g.replace("monitor ", ""))
    axes[2].set_xticks(range(len(pol.STATS))); axes[2].set_xticklabels([labels[s].replace(" ", "\n", 1) for s in pol.STATS], fontsize=7)
    axes[2].set_title("fixed reference calibrated on the other run\nfalse-alarm rate (no fault)", fontsize=8)
    axes[2].set(ylabel="P(alarm within 20 LS) (%)", ylim=(0, 105))
    axes[2].legend(fontsize=6)
    fig.suptitle("Lumisection scale, shift-only model, false-alarm budget 5% per 100 LS (marker = median, bars = min-max over VAE seeds)", fontsize=9, y=1.03)
    save(fig, "F6_lumisection_policies")
