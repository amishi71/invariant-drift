"""Tests for the confirmatory and reporting scripts, on tiny fake result files (no data, no training)."""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DROPS = (0.05, 0.1, 0.15, 0.25, 0.4)


def run(script, *args, cwd=ROOT, env=None):
    e = dict(os.environ, **(env or {}))
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *map(str, args)],
                          capture_output=True, text=True, cwd=cwd, env=e)


def fake_harm(path, n_seeds=4):
    sigs = [("easy", 0.95, -0.02, -0.03, -0.05), ("mid", 0.6, -0.04, -0.10, -0.08), ("hard", 0.3, -0.05, -0.12, -0.10),
            ("tiny", 0.01, -0.5, -0.5, -0.5)]
    for s in range(n_seeds):
        rows = []
        for name, e0, recal, frozen, _ in sigs:
            for d in DROPS:
                rows.append({"signal": name, "rate": 0.01, "drop": d, "eff_healthy": e0, "rate_change_rel": -0.4,
                             "eff_recal_rel": recal * d / 0.15, "eff_frozen_rel": frozen * d / 0.05})
        os.makedirs(f"{path}/s{s}", exist_ok=True)
        json.dump({"rows": rows}, open(f"{path}/s{s}/harm_map.json", "w"))


def tail_record(family, k, target, h, va, power, tune_frac=0.75):
    sc = {f"masked drop={d:g}": {"detect": int(p * 200), "n": 200} for d, p in zip(DROPS, power)}
    return {"mode": "three_way", "family": family, "k": k, "target": target, "param": h, "cal_far": target,
            "val_alarms": va, "val_n": 150, "scenarios": sc, "tune": {"t": {"detect": int(tune_frac * 80), "n": 80}}}


RESID = "CUSUM two-sided, residual"
RAW = "CUSUM two-sided, raw log-score (no regression)"
TAIL = "CUSUM two-sided, tail rate q90"


def fake_tail(path, n_seeds=4, h=65.0, tail_alarms=40, seed_tag="x"):
    os.makedirs(path, exist_ok=True)
    rng = np.random.default_rng(0)
    for s in range(n_seeds):
        recs = []
        for k in (0.05, 0.25):
            for fam, power in ((RESID, (0.0, 0.5, 0.9, 1.0, 1.0)), (RAW, (0.0, 0.4, 0.8, 1.0, 1.0)),
                               (TAIL, (0.1, 0.2, 0.3, 0.6, 1.0))):
                va = tail_alarms if fam == TAIL else 7 + int(rng.integers(0, 2))
                recs.append(tail_record(fam, k, 0.05, h + rng.normal(0, 1), va, power))
        json.dump({"records": recs}, open(f"{path}/{seed_tag}_seed{s}.json", "w"))


def test_conf_harm_rules(tmp_path):
    fake_harm(tmp_path / "harm")
    r = run("summarize_conf_harm.py", tmp_path / "harm")
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "4 seeds, 4 signals" in out
    assert "tiny" in out and "False" in out          # ineligible signal is reported, not counted
    assert "P1: PASS" in out and "P2: PASS" in out and "P3: FAIL" in out and "P4: PASS" in out
    assert "partially confirmed" in out


def test_conf_c2_summary_pass_and_fail(tmp_path):
    burn = {"siegmund_h_k0.05": 61.1,
            "median": {"r2": 0.14, "rho": {"0.05": 1.07, "0.1": 1.07, "0.15": 1.07, "0.25": 1.07, "0.4": 1.07}},
            "predicted_class": {k: {"0.05": "null", "0.1": "open", "0.15": "open", "0.25": "high", "0.4": "high"}
                                for k in ("resid", "raw")}}
    json.dump(burn, open(tmp_path / "burnin.json", "w"))
    fake_tail(tmp_path / "tail", n_seeds=8, h=65.0)
    ok = run("summarize_conf_c2.py", tmp_path / "burnin.json", tmp_path / "tail").stdout
    assert "H2 (median h at k=0.05 in [50, 80]): PASS" in ok and "H3" in ok
    fake_tail(tmp_path / "tail2", n_seeds=8, h=150.0)
    bad = run("summarize_conf_c2.py", tmp_path / "burnin.json", tmp_path / "tail2").stdout
    assert "H2 (median h at k=0.05 in [50, 80]): FAIL" in bad


def test_headline_tail_excludes_invalid_far(tmp_path):
    fake_tail(tmp_path / "tail", n_seeds=4, tail_alarms=40)       # 40/150 alarms = 27%: far above the 5% target
    r = run("headline_tail.py", tmp_path / "tail")
    assert r.returncode == 0, r.stderr
    tail_lines = [line for line in r.stdout.splitlines() if "tail q90" in line]
    assert tail_lines and all("no k with a valid FAR" in line for line in tail_lines)
    resid_lines = [line for line in r.stdout.splitlines() if line.strip().startswith("resid")]
    assert resid_lines and all("FAR" in line and "m=0.15" in line for line in resid_lines)


def test_make_figures_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    for d in ("results/tail_h400_smallk/cross_B_to_A", "results/tail_h400_smallk/cross_A_to_B", "results/conf_c2/tail"):
        fake_tail(tmp_path / d, n_seeds=3)
    fake_harm(tmp_path / "results/conf_harm", n_seeds=3)
    r = run("make_figures.py", cwd=tmp_path, env={"FIG_DIR": str(tmp_path / "figs")})
    assert r.returncode == 0, r.stderr
    for name in ("F1_far_calibration", "F2_detection_vs_drop", "F3_harm_vs_drop", "F4_threshold_vs_k"):
        assert (tmp_path / "figs" / f"{name}.png").exists()


def test_siegmund_threshold_matches_theory():
    spec = importlib.util.spec_from_file_location("conf_c2_burnin", os.path.join(ROOT, "scripts", "conf_c2_burnin.py"))
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except (ImportError, OSError) as e:      # torch missing or broken in this environment
        pytest.skip(f"cannot import the burn-in script's dependencies: {e}")
    assert abs(mod.siegmund_h(0.05) - 61.1) < 0.3
    assert abs(mod.siegmund_h(0.5) - 9.7) < 0.2
