"""Data preparation for the confirmatory evaluation (see docs/prereg.md). Builds feature caches only;
it computes no results. Run from the repo root:
  HF_HOME=~/.cache/huggingface-local python3 scripts/build_confirmatory_caches.py
Caches: the SingleNeutrino simulation (valid and test splits) and the 18 simulated signal samples that were
not used during development (valid split). Outputs are data/real_cache/conf_*.npz.
"""
import os
import re
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from build_real_cache_cmsl1t import build_cache

SIGNALS = [
    "GluGluHTo2B_Par-MH-125", "GluGluHto2G_Par-MH-125", "GluGluHto2G_Par-MH-90",
    "GluGluHto2Tau_Par-MH-125", "GluGlutoHHto2B2WtoLNu2Q_Par-c2-0-kl-1-kt-1",
    "HHHto4B2Tau_Par-c3-0-d4-0", "HHHto6B_Par-c3-0-d4-0", "SUSYGluGluToBBHTo2B_Par-M-1200",
    "SUSYGluGluToBBHToBB_Par-M-120", "SUSYGluGluToBBHToBB_Par-M-600", "TTHTo2C_Par-MH-125",
    "TTHto2B_Par-MH-125", "VBFHTo2C_Par-MH-125", "VBFHto2B_Par-MH-125", "WtoTauto3Mu",
    "ggH-suep-decay", "haa-4b-ma15", "smj-case-A",
]


def slug(cfg):
    return re.sub(r"[^a-z0-9]+", "", cfg.lower())


jobs = [("SingleNeutrino_E-10-gun", "valid", "conf_singleneutrino_valid.npz"),
        ("SingleNeutrino_E-10-gun", "test", "conf_singleneutrino_test.npz")]
jobs += [(c, "valid", "conf_%s_valid.npz" % slug(c)) for c in SIGNALS]
assert len(SIGNALS) == 18 and len(set(slug(c) for c in SIGNALS)) == 18

failed = []
for cfg, split, out in jobs:
    if os.path.exists(os.path.join("data/real_cache", out)):
        print("exists, skipping", out)
        continue
    try:
        build_cache(cfg, split, out)
    except Exception:
        traceback.print_exc()
        failed.append((cfg, split))
print("\nfailed:", failed if failed else "none")
