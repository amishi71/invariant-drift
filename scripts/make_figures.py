#!/usr/bin/env python3
"""Paper figures from the saved result files (no retraining). Writes PNG and PDF to figures/.
  python3 scripts/make_figures.py
F1 held-out FAR vs target; F2 detection vs drop (per-seed spread); F3 harm vs drop (C1); F4 threshold vs k."""
import glob, json, math, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET = 0.05
DROPS = [0.05, 0.1, 0.15, 0.25, 0.4]
EXPS = {"Real, B to A": "results/tail_h400_smallk/cross_B_to_A",
        "Real, A to B": "results/tail_h400_smallk/cross_A_to_B",
        "Simulation (C2)": "results/conf_c2/tail"}
KINDS = [("raw", "raw log-score", "C0"), ("resid", "residual", "C1"), ("tail q90", "tail rate q90", "C2"), ("tail q99", "tail rate q99", "C3")]
FIG = os.environ.get("FIG_DIR", "figures")
os.makedirs(FIG, exist_ok=True)


def wilson(a, n, z=1.96):
    p = a / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kind_of(fam):
    f = re.sub(r"[^a-z0-9.]+", " ", str(fam).lower())
    if "two" not in f:
        return None
    m = re.search(r"q[0-9.]+", f)
    if "tail" in f and m:
        return "tail " + m.group(0)
    if "raw" in f or "log" in f:
        return "raw"
    if "resid" in f:
        return "resid"
    return None


def load(d):
    out = []
    for f in sorted(glob.glob(d + "/*seed*.json")):
        s = int(re.search(r"seed(\d+)", f).group(1))
        for r in json.load(open(f))["records"]:
            k = kind_of(r["family"])
            if k is not None and r["mode"] == "three_way":
                out.append((s, k, r))
    return out


def select(recs, kind):
    acc = {}
    for s, kd, r in recs:
        if kd != kind or abs(r["target"] - TARGET) > 1e-9:
            continue
        a = acc.setdefault(round(r["k"], 4), {"n": 0, "ok": 0, "va": 0, "vn": 0, "td": 0, "tn": 0})
        a["n"] += 1
        if r.get("cal_far") is None:
            continue
        a["ok"] += 1
        a["va"] += r.get("val_alarms", 0)
        a["vn"] += r.get("val_n", 0)
        for v in r.get("tune", {}).values():
            a["td"] += v["detect"]
            a["tn"] += v["n"]
    cand = [(a["td"] / max(a["tn"], 1), k) for k, a in acc.items()
            if a["ok"] == a["n"] and a["vn"] > 0 and wilson(a["va"], a["vn"])[0] <= TARGET]
    return max(cand)[1] if cand else None


def per_seed(recs, kind, k, name):
    v = {}
    for s, kd, r in recs:
        if kd == kind and abs(r["target"] - TARGET) < 1e-9 and abs(r["k"] - k) < 1e-9 and r.get("scenarios"):
            sc = r["scenarios"].get(name)
            if sc:
                v[s] = sc["detect"] / sc["n"]
    return np.array([v[s] for s in sorted(v)])


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s/%s.{png,pdf}" % (FIG, name))


data = {n: load(d) for n, d in EXPS.items() if glob.glob(d + "/*seed*.json")}

# F1: held-out false-alarm rate vs target
if data:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    marks = {"Real, B to A": "o", "Real, A to B": "s", "Simulation (C2)": "^"}
    for n, recs in data.items():
        acc = {}
        for s, kd, r in recs:
            if kd in ("raw", "resid") and r.get("cal_far") is not None and r.get("val_n"):
                a = acc.setdefault((kd, round(r["k"], 4), r["target"]), [0, 0])
                a[0] += r["val_alarms"]
                a[1] += r["val_n"]
        for (kd, k, t), (va, vn) in acc.items():
            lo, hi = wilson(va, vn)
            x = t * (1 + 0.04 * (list(data).index(n) - 1))
            ax.errorbar(x, va / vn, yerr=[[va / vn - lo], [hi - va / vn]], fmt=marks[n], color="C0" if kd == "raw" else "C1",
                        ms=3, alpha=0.6, lw=0.8)
    ax.plot([0.01, 0.2], [0.01, 0.2], "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="target false-alarm probability per 2500 events",
           ylabel="achieved held-out rate (pooled over seeds)", title="Held-out calibration (every k)")
    ax.plot([], [], "o", color="C0", label="raw log-score"); ax.plot([], [], "o", color="C1", label="residual")
    for n, m in marks.items():
        ax.plot([], [], m, color="gray", label=n)
    ax.legend(fontsize=6)
    save(fig, "F1_far_calibration")

# F2: detection vs drop with seed spread
if data:
    fig, axes = plt.subplots(1, len(data), figsize=(4.2 * len(data), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (n, recs) in zip(axes, data.items()):
        used = []
        for kind, label, col in KINDS:
            k = select(recs, kind)
            if k is None:
                continue
            used.append(f"{kind} k={k:g}")
            pooled, lo, hi = [], [], []
            for d in DROPS:
                v = per_seed(recs, kind, k, f"masked drop={d:g}")
                pooled.append(v.mean() if len(v) else np.nan)
                lo.append(np.percentile(v, 25) if len(v) else np.nan)
                hi.append(np.percentile(v, 75) if len(v) else np.nan)
            x = np.arange(len(DROPS))
            ax.plot(x, pooled, "-o", color=col, ms=3, label=label)
            ax.fill_between(x, lo, hi, color=col, alpha=0.12)
        ax.set_xticks(range(len(DROPS)))
        ax.set_xticklabels([f"{int(d * 100)}%" for d in DROPS])
        ax.set(title=n, ylim=(-0.02, 1.02))
        ax.set_xlabel("masked-channel drop\n(selected: " + "; ".join(used) + ")", fontsize=7)
        ax.axhline(0.05, color="gray", lw=0.6, ls=":")
    axes[0].set_ylabel("detection probability within 2500 events")
    axes[0].legend(fontsize=6, loc="upper left")
    fig.suptitle("Detection at a held-out false-alarm target of 5% (line = pooled over seeds, band = interquartile range over seeds)", fontsize=9)
    save(fig, "F2_detection_vs_drop")

# F3: harm vs drop (C1)
hf = sorted(glob.glob("results/conf_harm/s*/harm_map.json"))
if hf:
    rows = [json.load(open(f))["rows"] for f in hf]
    sigs = sorted({r["signal"] for rr in rows for r in rr})
    def med(s, d, key):
        return np.median([r[key] for rr in rows for r in rr if r["signal"] == s and abs(r["rate"] - 0.01) < 1e-12 and abs(r["drop"] - d) < 1e-9])
    drops = [0.05, 0.1, 0.15, 0.25, 0.4]
    eff0 = {s: med(s, 0.05, "eff_healthy") for s in sigs}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    cm = plt.get_cmap("viridis")
    for ax, key, ttl in zip(axes, ("eff_frozen_rel", "eff_recal_rel"), ("threshold frozen", "threshold recalibrated to 1% rate")):
        for s in sigs:
            ax.plot([d * 100 for d in drops], [100 * med(s, d, key) for d in drops], "-o", ms=2.5, lw=0.9, color=cm(eff0[s]))
        ax.set(title=ttl, xlabel="masked-channel drop (%)")
        ax.axhline(0, color="gray", lw=0.6)
    axes[0].set_ylabel("median signal-efficiency change (%)")
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1)); sm.set_array([])
    fig.colorbar(sm, ax=axes, label="healthy efficiency at 1% background", fraction=0.04)
    fig.suptitle("Harm on 18 simulated signals, 20 VAE seeds", fontsize=9)
    save(fig, "F3_harm_vs_drop")

# F4: threshold vs k
def siegmund_h(k, window=2500, far=0.05):
    target = 2.0 * window / far * 2 * k * k
    lo, hi = 1e-9, 80.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.exp(mid) - mid - 1 < target else (lo, mid)
    return 0.5 * (lo + hi) / (2 * k) - 1.166

if data:
    ks = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot(ks, [siegmund_h(k) for k in ks], "k--", label="Gaussian i.i.d. theory")
    for n, recs in data.items():
        med, lo, hi = [], [], []
        for k in ks:
            v = [r["param"] for s, kd, r in recs if kd == "resid" and abs(r["k"] - k) < 1e-9 and abs(r["target"] - TARGET) < 1e-9 and r.get("param") is not None]
            med.append(np.median(v) if v else np.nan); lo.append(min(v) if v else np.nan); hi.append(max(v) if v else np.nan)
        ax.errorbar(ks, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)], fmt="-o", ms=3, lw=1, capsize=2, label=n)
    ax.set(xscale="log", yscale="log", xlabel="CUSUM reference value k", ylabel="threshold h for 5% per 2500 events",
           title="Two-sided residual CUSUM threshold")
    ax.legend(fontsize=7)
    save(fig, "F4_threshold_vs_k")
