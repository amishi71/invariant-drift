"""Post-hoc exploratory: two-sided residual CUSUM threshold h vs k for the simulation and both real cross-run directions, next to Gaussian theory."""
import json, glob, math, numpy as np
def siegmund_h(k, window=2500, far=0.05):
    arl_one = 2.0 * window / far
    target = arl_one * 2 * k * k
    lo, hi = 1e-9, 80.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.exp(mid) - mid - 1 < target else (lo, mid)
    return 0.5 * (lo + hi) / (2 * k) - 1.166
def hs(pattern):
    out = {}
    for f in glob.glob(pattern):
        for r in json.load(open(f))["records"]:
            if (r["mode"] == "three_way" and abs(r["target"] - 0.05) < 1e-9
                    and r["family"] == "CUSUM two-sided, residual" and r.get("param") is not None):
                out.setdefault(round(r["k"], 3), []).append(r["param"])
    return out
sets = {"sim": hs("results/conf_c2/tail/*seed*.json"),
        "realB2A": hs("results/tail_h400_smallk/cross_B_to_A/*seed*.json"),
        "realA2B": hs("results/tail_h400_smallk/cross_A_to_B/*seed*.json")}
print("k       gauss   sim(median,max)   realB2A(med)   realA2B(med)")
for k in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5):
    row = ["%-6g %6.1f" % (k, siegmund_h(k))]
    s = sets["sim"].get(k, [])
    row.append("%7.1f,%6.1f" % (np.median(s), max(s)) if s else "      n/a")
    for n in ("realB2A", "realA2B"):
        v = sets[n].get(k, [])
        row.append("%8.1f" % np.median(v) if v else "     n/a")
    print("   ".join(row))
