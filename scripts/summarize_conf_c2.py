#!/usr/bin/env python3
"""Applies the pre-registered C2 rules (docs/prereg.md) to the burn-in diagnostics and the simulation tail runs.
  python3 scripts/summarize_conf_c2.py results/conf_c2/burnin.json results/conf_c2/tail
Selection (same as headline_tail.py): per monitor, among k whose pooled held-out FAR has Wilson lower bound <= 5%, take
the k with the best detection on the separate tuning windows."""
import glob, json, math, re, sys
import numpy as np

TARGET, KREF = 0.05, 0.05
DROPS = ["0.05", "0.1", "0.15", "0.25", "0.4"]


def wilson(a, n, z=1.96):
    p = a / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kind_of(fam):
    f = re.sub(r"[^a-z0-9.]+", " ", str(fam).lower())
    if "two" not in f or "tail" in f:
        return None
    if "raw" in f or "log" in f:
        return "raw"
    if "resid" in f:
        return "resid"
    return None


def main(burn_path, tail_dir):
    burn = json.load(open(burn_path))
    files = sorted(glob.glob(tail_dir.rstrip("/") + "/*seed*.json"))
    if not files:
        raise SystemExit("no seed files in " + tail_dir)
    acc, params = {}, {}
    for f in files:
        for r in json.load(open(f))["records"]:
            kind = kind_of(r["family"])
            if kind is None or r["mode"] != "three_way" or abs(r["target"] - TARGET) > 1e-9:
                continue
            k = round(r["k"], 4)
            a = acc.setdefault((kind, k), {"seeds": 0, "ok": 0, "va": 0, "vn": 0, "td": 0, "tn": 0, "ev": {}})
            a["seeds"] += 1
            if r.get("cal_far") is None:
                continue
            a["ok"] += 1
            a["va"] += r.get("val_alarms", 0)
            a["vn"] += r.get("val_n", 0)
            params.setdefault((kind, k), []).append(r["param"])
            for v in r.get("tune", {}).values():
                a["td"] += v["detect"]
                a["tn"] += v["n"]
            for name, v in r.get("scenarios", {}).items():
                e = a["ev"].setdefault(name, [0, 0])
                e[0] += v["detect"]
                e[1] += v["n"]
    sel = {}
    for kind in ("raw", "resid"):
        cand = []
        for (kd, k), a in acc.items():
            if kd != kind or a["ok"] < a["seeds"] or a["vn"] == 0:
                continue
            lo, _ = wilson(a["va"], a["vn"])
            if lo <= TARGET:
                cand.append((a["td"] / max(a["tn"], 1), k, a))
        if cand:
            _, k, a = max(cand, key=lambda t: (t[0], t[1]))
            sel[kind] = (k, a)
    pw = lambda kind, d: (lambda e: e[0] / e[1])(sel[kind][1]["ev"]["masked drop=" + d])
    print("selected monitors (two-sided, three_way):", {k: v[0] for k, v in sel.items()})
    for kind in sel:
        k, a = sel[kind]
        print(f"  {kind:<5} k={k:<5g} FAR {a['va'] / a['vn']:.1%} | " + "  ".join(f"m={d} {pw(kind, d):4.0%}" for d in DROPS))
    out = []
    med = burn["median"]
    # H1: covariate benefit
    rho = {d: med["rho"][d] for d in ("0.05", "0.1", "0.15") if med["rho"].get(d) is not None}
    if "raw" in sel and "resid" in sel and rho:
        bad = []
        any_high = any(v >= 1.2 for v in rho.values())
        if any_high:
            for d, v in rho.items():
                if v >= 1.2:
                    pr, pa = pw("resid", d), pw("raw", d)
                    if not ((pr - pa) >= 0.05 or (pr >= 0.95 and pa >= 0.95) or (pr <= 0.08 and pa <= 0.08)):
                        bad.append(d)
            out.append(("H1 (residual beats raw where pileup explains variance)", not bad,
                        f"rho {rho}; violations at drops {bad or 'none'}"))
        elif all(v < 1.1 for v in rho.values()):
            bad = [d for d in rho if abs(pw("resid", d) - pw("raw", d)) >= 0.10]
            out.append(("H1 (residual ~ raw where pileup explains little)", not bad,
                        f"rho {rho}; |difference| >= 10 points at drops {bad or 'none'}"))
        else:
            out.append(("H1", None, f"rho {rho} in the unconstrained range (1.1-1.2) -> not evaluated"))
    # H2: threshold level
    hs = params.get(("resid", KREF), [])
    if hs:
        m = float(np.median(hs))
        out.append(("H2 (median h at k=0.05 in [50, 80])", 50 <= m <= 80,
                    f"median h = {m:.1f} over {len(hs)} seeds (Gaussian theory {burn['siegmund_h_k0.05']:.1f}; real runs 81-180)"))
    # H3: shift rule
    viol, cells = [], 0
    for kind, zkey in (("resid", "z_resid"), ("raw", "z_raw")):
        if kind not in sel:
            continue
        for d in DROPS:
            c = burn["predicted_class"][kind][d]
            p = pw(kind, d)
            if c == "high":
                cells += 1
                if p < 0.8:
                    viol.append(f"{kind}@{d}: predicted high, power {p:.0%}")
            elif c == "null":
                cells += 1
                if p > 0.2:
                    viol.append(f"{kind}@{d}: predicted null, power {p:.0%}")
    out.append(("H3 (shift rule; <= 1 violation among constrained cells)", len(viol) <= 1,
                f"{cells} constrained cells, violations: {viol or 'none'}"))
    # H4: false alarms
    far = {k: v[1]["va"] / v[1]["vn"] for k, v in sel.items()}
    out.append(("H4 (pooled held-out FAR in [3%, 7%])", all(0.03 <= v <= 0.07 for v in far.values()),
                ", ".join(f"{k} {v:.1%}" for k, v in far.items())))
    print()
    for name, ok, txt in out:
        print(f"{name}: {'n/a' if ok is None else ('PASS' if ok else 'FAIL')}  {txt}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/conf_c2/burnin.json",
         sys.argv[2] if len(sys.argv) > 2 else "results/conf_c2/tail")
