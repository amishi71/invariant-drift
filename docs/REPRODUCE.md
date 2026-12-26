# Reproducing the results

## 0. From the repository alone (about a minute; no data, no training)

    bash scripts/reproduce_all.sh

Regenerates the C1 and C2 summaries, the validity-gated detection tables (8 seeds), the threshold-versus-k table, the
harm-versus-efficiency table and all figures, and checks each summary against the committed log. Outputs go to
`results/reproduced/`. Everything it reads is tracked in git.

## 1. Environment

Python 3.9 on macOS (arm64) was used for the results; the exact package versions are pinned in `requirements.txt`
(regenerate with `python3 scripts/pin_requirements.py` inside the environment). Put the Hugging Face cache on a local
disk: `export HF_HOME=~/.cache/huggingface-local`. PyROOT is needed only to rebuild the JetHT cache
(`scripts/build_real_cache_pyroot.py`, in a separate environment); the L1T pipeline does not use it.

## 2. Data (public; about 15 GB of disk including downloads)

CMS Open Data record 30558 (JetHT, 2016) and `CERN/anomaly_detection_cmsl1t` (CC0, a mirror of Zenodo
10.5281/zenodo.21787779). From the repository root:

    python3 build_real_cache_cmsl1t.py
    python3 scripts/build_l1_ordered_cache.py --config ZB_run396102 --out data/real_cache/zb396102_ordered.npz
    python3 scripts/build_l1_ordered_cache.py --config ZB_run398183 --out data/real_cache/zb398183_ordered.npz
    python3 l1_cache_inspect.py data/real_cache/zb396102_ordered.npz data/real_cache/zb398183_ordered.npz
    python3 scripts/build_confirmatory_caches.py      # SingleNeutrino and the 18 untouched signals (data preparation only)
    python3 scripts/build_conf_sn_monitor.py          # C2 monitoring pool

The authors' train/valid/test partitions are a random split over both runs, so the ordered caches merge all
partitions and sort by (run, orbit, bx). The cache keeps the dataset's own `order` column (position in the authors'
split, -1 for events their preprocessing removed); it is not monotone in time, which `l1_cache_inspect.py` reports
and which is expected.

## 3. Experiments (measured on the author's laptop after the caches exist)

| Step | Command | Time |
| --- | --- | --- |
| Cross-run tail tables, 8 seeds | `bash scripts/run_ext_seeds.sh` | about 1 min per seed per direction |
| L1 validity matrix | `bash scripts/run_l1_validity_h400.sh` | the longest step |
| Lumisection stability and development harm map (20 seeds) | `bash scripts/run_robustness.sh` | hours |
| C1: harm map on 18 untouched signals | `bash scripts/run_conf_harm.sh` | about 30 s per seed |
| C2 stage B (burn-in diagnostics) | `python3 scripts/conf_c2_burnin.py --seeds 0 1 2 3 4 5 6 7` | minutes |
| C2 evaluation | see `docs/prereg.md` (confirmatory section) for the exact command | about 1.5 min per seed |
| Anything else (baseline, held-out tables, diagnostics) | `bash scripts/final_run.sh full` | hours |

Exploratory analyses (not registered):

| Step | Command | Time |
| --- | --- | --- |
| Harm at tighter background fractions | `bash scripts/run_conf_harm_lowrate.sh`, then `bash scripts/summarize_lowrate.sh` | about 17 min per seed |
| Lumisection pileup dependence and detectability (offline) | `bash scripts/regen_ls_explore.sh` | minutes |
| Lumisection policy table (offline) | `python3 scripts/ls_policy_table.py` | minutes |
| Seed- and region-level intervals | `python3 scripts/seed_intervals.py` | under a minute |

Seeds beyond the number of regions reuse a region with a new VAE, so the script warns "8 seeds but only 4 regions";
that is intended (4 regions x 2 VAEs).

## 4. Tables and figures

    bash scripts/reproduce_all.sh

## 5. Pre-registration and tags

| Tag | Contents |
| --- | --- |
| `v1.1-event-scale-results` | event-scale results with the A/B/C verdicts logged |
| `v1.1.1-evidence-complete` | every result folder the pre-registration cites |
| `v2-conf-frozen` | frozen method and registration for the confirmatory runs (C1, C2) |
| `v3-final` | code state before the stale threshold log was regenerated |
| `v3.0.1-final` | `reproduce_all.sh` passes from a clean checkout |

Earlier checkpoints: `pre-freeze-ls-rebaseline`, `v1-l1-validity`.

`docs/prereg.md` holds the registrations, deviations and results log.
