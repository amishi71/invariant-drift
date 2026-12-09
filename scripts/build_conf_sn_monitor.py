#!/usr/bin/env python3
"""C2 data preparation (no results): the monitoring pool of the SingleNeutrino simulation.
Calibration (VAE, regression, reference) uses the first quarter of conf_singleneutrino_valid.npz (300,000 events, of
which the first 40,000 are the burn-in blocks). The monitoring pool is everything else: valid[300000:] + test, shuffled
once with a fixed seed (the simulation has no chronology: lumi/time/orbit are placeholders). Run from the repo root."""
import os
import numpy as np

D = "data/real_cache"
CAL = 300_000
v = np.load(os.path.join(D, "conf_singleneutrino_valid.npz"))
t = np.load(os.path.join(D, "conf_singleneutrino_test.npz"))
assert len(v["features"]) // 4 == CAL, "calibration quarter changed; update CAL and docs/prereg.md"
feats = np.concatenate([v["features"][CAL:], t["features"]])
pile = np.concatenate([v["pileup"][CAL:], t["pileup"]])
lab = np.concatenate([v["label"][CAL:], t["label"]])
perm = np.random.default_rng(12345).permutation(len(feats))
out = os.path.join(D, "conf_singleneutrino_monitor.npz")
np.savez(out, features=feats[perm], pileup=pile[perm], label=lab[perm])
print(f"wrote {out}: {len(feats)} events = {len(feats) // 2500} windows of 2500")
