"""Validity-gated detection table including tail-rate monitors: k chosen on tuning windows among k whose pooled held-out FAR is not above target."""
import glob, json, math, re, sys
TARGET = 0.05
def wilson(a, n, z=1.96):
    p = a / n; d = 1 + z * z / n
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
def short(name):
    return str(name).replace("masked drop", "m").replace("radiation tau", "rad").replace(" ", "")
for d_in in sys.argv[1:]:
    files = sorted(glob.glob(d_in.rstrip("/") + "/*seed*.json"))
    if not files:
        print("no seed files in", d_in); continue
    acc = {}
    for p in files:
        d = json.load(open(p))
        for r in d["records"]:
            kind = kind_of(r["family"])
            if kind is None or abs(r["target"] - TARGET) > 1e-9:
                continue
            a = acc.setdefault((kind, r["mode"], round(r["k"], 4)),
                               {"seeds": 0, "ok": 0, "va": 0, "vn": 0, "td": 0, "tn": 0, "ev": {}})
            a["seeds"] += 1
            if r.get("cal_far") is None:
                continue
            a["ok"] += 1
            a["va"] += r.get("val_alarms", 0); a["vn"] += r.get("val_n", 0)
            for v in r.get("tune", {}).values():
                a["td"] += v["detect"]; a["tn"] += v["n"]
            for name, v in r.get("scenarios", {}).items():
                e = a["ev"].setdefault(name, [0, 0]); e[0] += v["detect"]; e[1] += v["n"]
    print("\n== %s  (%d seed files)" % (d_in, len(files)))
    kinds = sorted({k[0] for k in acc}, key=lambda s: (s.startswith("tail"), s))
    for kind in kinds:
        for mode in ("three_way", "span"):
            ks = {k: a for (kd, m, k), a in acc.items() if kd == kind and m == mode}
            if not ks:
                continue
            elig, excl = [], []
            for k, a in sorted(ks.items()):
                if a["ok"] < a["seeds"]:
                    excl.append("%g(unach)" % k); continue
                if a["vn"] == 0:
                    excl.append("%g(no val)" % k); continue
                lo, hi = wilson(a["va"], a["vn"])
                if lo > TARGET:
                    excl.append("%g(FAR %.0f%%)" % (k, 100.0 * a["va"] / a["vn"])); continue
                elig.append((a["td"] / max(a["tn"], 1), k, a, lo, hi))
            tag = "%-9s %-9s" % (kind, mode)
            if not elig:
                print("  %s no k with a valid FAR | excluded: %s" % (tag, ", ".join(excl))); continue
            _, k, a, lo, hi = max(elig, key=lambda t: (t[0], t[1]))
            cells = "  ".join("%s %3.0f%%" % (short(n), 100.0 * v[0] / max(v[1], 1))
                              for n, v in sorted(a["ev"].items()))
            print("  %s k=%-5g FAR %4.1f%% [%4.1f,%4.1f] | %s | excluded: %s"
                  % (tag, k, 100.0 * a["va"] / a["vn"], 100 * lo, 100 * hi, cells, ", ".join(excl) or "none"))
