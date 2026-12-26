"""Tests for the lumisection, seed-interval and low-rate reporting scripts, on tiny fake inputs (no data, no training)."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS = ["resid_mean_z", "logscore_mean_z", "tail_q90", "tail_q99", "tail_q99.9"]


def run(script, *args, cwd):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *map(str, args)],
                       capture_output=True, text=True, cwd=cwd)
    assert r.returncode == 0, r.stderr
    return r.stdout


def fake_ls(path, seed=0, n_ls=200):
    """Pileup explains resid_mean_z strongly and nothing else."""
    rng = np.random.default_rng(seed)
    pu = 63 + rng.uniform(-1, 1, n_ls)
    healthy = {"n": [20000] * n_ls}
    for s in STATS:
        healthy[s] = (rng.normal(0, 0.01, n_ls)).tolist()
    healthy["resid_mean_z"] = (0.1 * (pu - 63) + rng.normal(0, 0.01, n_ls)).tolist()
    long_sd = {s: float(np.std(healthy[s])) for s in STATS}
    det = {d: {s: {"delta": m * long_sd[s], "d_long": m} for s in STATS} for d, m in (("0.05", 0.0), ("0.25", 20.0))}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"pileup_per_ls": pu.tolist(), "healthy": healthy, "long_sd": long_sd, "detectability": det}, f)


def line(text, start):
    return next(x for x in text.splitlines() if x.startswith(start))


def test_pileup_dependence_finds_the_dependent_statistic(tmp_path):
    fake_ls(tmp_path / "a" / "ls_stability.json")
    out = run("ls_pileup_dependence.py", tmp_path / "a" / "ls_stability.json", cwd=tmp_path)
    assert float(line(out, "resid_mean_z").split()[1]) > 0.9
    assert float(line(out, "tail_q99 ").split()[1]) < 0.1


def test_detectability_table_reports_median_and_range(tmp_path):
    for i, s in enumerate(("s1", "s2")):
        fake_ls(tmp_path / "results" / "ls_swap" / s / "ls_stability.json", seed=i)
    out = run("ls_detectability_table.py", cwd=tmp_path)
    assert "2 files" in out
    assert "20.0 (20.0-20.0)" in line(out, "  0.25")


def test_policy_table_detects_large_shift_at_about_nominal_far(tmp_path):
    fake_ls(tmp_path / "results" / "ls_swap" / "s0" / "ls_stability.json")
    out = run("ls_policy_table.py", "--n", 2000, cwd=tmp_path)
    cells = line(out, "tail_q99         rebase").split()
    pct = [int(c.rstrip("%")) for c in cells if c.endswith("%")]
    far, small, large = pct
    assert far <= 10 and small <= 10 and large == 100


def test_seed_intervals_means_and_selected_k(tmp_path):
    d = tmp_path / "results" / "tail_h400_smallk" / "cross_A_to_B"
    os.makedirs(d)
    for seed, hits in enumerate((100, 200)):
        rec = {"family": "CUSUM two-sided, residual", "mode": "three_way", "target": 0.05, "k": 0.01, "cal_far": 0.05,
               "val_alarms": 7, "val_n": 150, "tune": {"t": {"detect": 60, "n": 80}},
               "scenarios": {f"masked drop={x:g}": {"detect": hits, "n": 200} for x in (0.1, 0.15, 0.25)}}
        with open(d / f"x_seed{seed}.json", "w") as f:
            json.dump({"records": [rec]}, f)
    out = run("seed_intervals.py", cwd=tmp_path)
    row = line(out, "residual")
    assert row.split()[1] == "0.01" and "75% [50,100]" in row


def test_summarize_lowrate_runs_every_fraction(tmp_path):
    scripts = tmp_path / "scripts"
    os.makedirs(scripts)
    shutil.copy(os.path.join(ROOT, "scripts", "summarize_lowrate.sh"), scripts)
    for name in ("summarize_conf_harm.py", "explore_harm_vs_eff0.py"):
        (scripts / name).write_text("import sys\nprint('ran', sys.argv[2])\n")
    os.makedirs(tmp_path / "results" / "logs_conf")
    os.makedirs(tmp_path / "results" / "explore")
    subprocess.run(["bash", str(scripts / "summarize_lowrate.sh")], check=True, cwd=tmp_path)
    summary = (tmp_path / "results" / "logs_conf" / "lowrate_summary.log").read_text()
    harm = (tmp_path / "results" / "explore" / "harm_vs_eff0_lowrate.txt").read_text()
    assert summary.count("ran ") == 4 and harm.count("ran ") == 3
