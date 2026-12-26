# Invariant Drift

**Calibration-residual monitoring for learned anomaly triggers**

A learned anomaly trigger can go silently miscalibrated as beam conditions, pileup, or detector state shift underneath it, with nothing flagging it until it has been mis-triggering for a while. This project is two independent, complementary ways of noticing that, evaluated on synthetic data, on CMS Open Data (2016 JetHT) and on two real zero-bias runs from the public CMS L1T anomaly-detection dataset, with controlled injected drift:

1. **Sequential change-point detection** on a scalar calibration residual
   (anomaly score regressed against pileup/multiplicity and expected
   luminosity trends): CUSUM, Page-Hinkley and BOCPD implemented here,
   compared against ADWIN and KSWIN from `river`, and against simple
   tail-rate monitors that resemble existing rate monitoring.
2. **Adaptive conformal inference (ACI)** for online threshold recalibration
   from simulated control-stream feedback plus delayed offline validation,
   with online false discovery rate control (LORD, SAFFRON). This component
   is synthetic-only so far.

An AXOL1TL-style proxy VAE stands in for the real trigger's anomaly score. This project does **not** use the deployed AXOL1TL or CICADA models or their scores, and nothing here is a CMS result. It builds on
[cms-streaming-shift-detection](https://github.com/amishi71/cms-streaming-shift-detection),
this project's predecessor, reusing its frozen-reference CUSUM/Page-Hinkley
logic and XRootD streaming infrastructure.

## Status

**Summary.** This repository evaluates monitors for the anomaly score of a learned
trigger under injected detector drift, with a held-out matched-false-alarm
protocol on two real L1 zero-bias runs. Main findings: (1) matching the
false-alarm rate in sample understates it (1.6x on the synthetic control), and
calibration does not transfer between runs (thresholds 1.1-2.2x larger at small
k); (2) at event scale the score monitors detect masked-channel drops of 15% or
more (73-100%), while 5-10% drops are unreliable and depend on the VAE; (3) a
plain tail-rate monitor is weaker at event scale for 15-25% drops but comparable
or better at lumisection scale up to 25%; (4) the calibration residual does not
beat the raw score on L1 (covariates explain about 14% of the score variance);
(5) harm depends on the operating point and, at realistic background fractions,
is concentrated in the frozen-threshold case. It is not a deployed tool, and the
score is a proxy for the real trigger's.

Research prototype. The L1 evaluation was **pre-registered**
([docs/prereg.md](docs/prereg.md); every deviation is logged there). Tag
`v1.1.1-evidence-complete` contains every result folder the pre-registration
cites; `v1.1-event-scale-results` is the earlier state with the A/B/C verdicts;
`v2-conf-frozen` freezes the method and predictions of the confirmatory tests;
`v3.0.1-final` is the state that reproduces from a clean checkout.

**What the L1 evidence supports.** Two real zero-bias runs (396102 = "A",
398183 = "B"), cross-run, 8 VAE seeds (4 data regions, each used by 2 VAEs), 2500-event windows, held-out
false-alarm target 5%, thresholds set on windows from the monitored run,
detector started at fault onset. A cell is reported only if its pooled
false-alarm rate is not statistically above 5%. Detection probability for a
masked-channel drop of the stated size:

| Direction | Monitor (best valid k, chosen on tuning windows) | 5% | 10% | 15% | 25% | 40% |
| --------- | ------------------------------------------------ | --- | --- | --- | --- | --- |
| B to A | raw log-score CUSUM, two-sided | 0% | 48% | 90% | 100% | 100% |
| B to A | calibration-residual CUSUM, two-sided | 0% | 50% | 92% | 100% | 100% |
| B to A | tail-rate CUSUM, q90 | 20% | 36% | 38% | 65% | 100% |
| B to A | tail-rate CUSUM, q99 | 16% | 33% | 50% | 68% | 51% |
| A to B | raw log-score CUSUM, two-sided | 7% | 53% | 96% | 100% | 100% |
| A to B | calibration-residual CUSUM, two-sided | 27% | 3% | 73% | 100% | 100% |
| A to B | tail-rate CUSUM, q90 | 1% | 2% | 2% | 71% | 100% |
| A to B | tail-rate CUSUM, q99 | 5% | 18% | 36% | 57% | 43% |

Radiation-like gain decay (tau = 400 and 3000) is detected at 100% by the
score and q90 monitors in both directions; q99 reaches only 32-48% at tau = 3000.

**Uncertainty.** Pooled Wilson intervals treat windows as independent and are
optimistic. `scripts/seed_intervals.py` gives intervals over the 8 seeds (and over
the 4 data regions); see `results/explore/seed_intervals.txt`. Mean over seeds
[95% bootstrap interval over seeds]: B to A at a 15% drop, residual 92% [83, 99],
raw 90% [80, 98], tail q99 50% [40, 60]; A to B at 15%, raw 96% [89, 100],
residual 73% [49, 91]; at a 10% drop, B to A raw 48% [24, 74] and A to B residual
3% [1, 4].

**Figures** (regenerate with `python3 scripts/make_figures.py` and
`python3 scripts/make_figures_b.py`): held-out calibration
`figures/F1_far_calibration.png`; detection against drop with seed spread
`figures/F2_detection_vs_drop.png`; harm against drop for 18 signals
`figures/F3_harm_vs_drop.png`; the threshold against k for the simulation and both
real directions `figures/F4_threshold_vs_k.png`; harm against background fraction
`figures/F5_harm_vs_background_fraction.png` (exploratory); and lumisection-scale
policies `figures/F6_lumisection_policies.png` (exploratory, offline).

- **Pre-registered hypotheses.** A (a fault where a score monitor reaches
  power >= 0.8 while every tail-rate variant stays < 0.5): on the 4 registered
  seeds it holds at the 15% drop in both directions and at no other fault.
  B (the best tail-rate monitor matches the score monitors everywhere):
  rejected. C (methodology results stand): supported. With 8 seeds (a
  development update) the best tail-rate variant reaches about 50% at a 15%
  drop in B to A (q99, interval [40, 60]) against 92% [83, 99] for the score,
  so the "< 0.5" criterion cannot be resolved there; in A to B it still holds
  (best tail-rate 36%, score 96%).
- **Detection is strong from a 15% drop upward (73-100%).** Below that it is
  unreliable, non-monotone and direction-dependent (compare the 5% and 10%
  columns above; the 10% column moved by up to 20 points between 4 and 8
  seeds). The blind-spot location depends on the run pair and the VAE.
- **The calibration residual does not beat the raw log-score on L1.** Raw is
  better in the A to B direction at 10-15%, they tie in B to A. The residual
  only helped on JetHT, where pileup varies; both L1 runs have a nearly flat
  mean pileup (about 64).
- **Held-out calibration holds on L1:** achieved false-alarm rate 3-8% at a 5%
  target in the validity matrix.
- **In-sample false-alarm matching understates the true rate by about 1.6x.**
  Synthetic control: CUSUM 0.048 in-sample vs 0.079 on fresh windows
  (ADWIN 0.047 vs 0.043).
- **Exploratory (not pre-registered):** the two-sided residual threshold equals
  the larger of the two one-sided thresholds in every seed, inflating it
  1.1-8.1x over the smaller branch (largest at k = 0.01). Real-run thresholds
  are about 1.1-2.2x the simulation's at k <= 0.1 and within about 15% at
  k >= 0.25: the signature of low-frequency variation, not of heavy tails. In
  i.i.d. data detection follows the measured shift (power about
  Phi(s sqrt(N) - 1.645); 0.87 predicted and 0.83 observed at a 10% drop in the
  simulation); an earlier rule, s > h/N + k, was too conservative. Post hoc, and
  untested on the real runs.
- **Harm map (20 VAE seeds, simulated signal samples, proxy only).** The
  pre-registered "invisible harm" criterion was met in 2 of 20 seeds per
  signal (14 required), so it is not claimed. Median effect of a masked drop
  with the threshold frozen vs recalibrated to a 1% background rate
  (SUSY M=350 / VBF H to tautau): at 15%, signal efficiency -12% / -16% frozen,
  -4% / -6.5% recalibrated; at 25%, -22% / -27% frozen, -11% / -15% recalibrated;
  at 40%, -38% / -42% frozen, -32% / -36% recalibrated. The background rate
  moves down, not up (-36% at a 15% drop).
- **Confirmatory tests** (registered before running; tag `v2-conf-frozen`).
  C2, the SingleNeutrino simulation (8 VAE seeds): all four predictions hold.
  The residual ties the raw score because the covariates explain only about
  14% of the score variance; the threshold at k = 0.05 is 68, close to
  Gaussian theory (61) and well below the real runs (81-180); detection
  follows the measured shifts; the false-alarm rate is 4.6-4.7%. C1, 18
  untouched signals (20 seeds): partially confirmed. Recalibration limits harm
  at a 15% drop (15 of 18 signals, no slack) and invisible harm is not found,
  but the registered 25% and 40% harm levels hold only for signals of moderate
  or low baseline efficiency (10 and 8 of 18): the eight signals with a healthy
  efficiency of 0.78 or more lose little.
- **Operating point (exploratory, not registered).** The harm map was repeated at
  background fractions of 0.1%, 0.01% and 0.003% (production anomaly triggers run
  much tighter than 1%). The 1% block reproduces the registered counts. At the
  tighter fractions harm is concentrated in the frozen-threshold case (a 25%
  drop costs at least 15% of the efficiency for 17/17, 13/13 and 10/11 eligible
  signals), while recalibrating to the same background fraction recovers or
  improves the efficiency (the registered 40% harm after recalibration holds for
  5/17, 0/13 and 0/11 signals). With this proxy score, 7 of the 18 signals are
  below 2% efficiency at 0.003%.
- **Lumisection scale (exploratory, offline, shift-only model).** With a fixed
  reference calibrated on the other run, the lumisection monitors almost always
  false-alarm (median 82-100% within 20 lumisections at a budget of 5% per 100;
  the q99 rate monitor varies from 0 to 100% across VAE seeds). With a reference
  re-estimated from 30 healthy lumisections, the tail-fraction (rate) monitors
  detect 5-25% drops within 20 lumisections at nearly every seed (q90 also at
  40%; q99 collapses at 40% for some seeds), while the score-mean monitors have
  VAE-dependent blind spots at 5-10% drops (minimum over seeds 0-7%). A pileup
  correction would change the rate monitors' detectability by only 4% (q99) to
  23% (q90). At this scale a plain rate monitor is hard to beat for drops up
  to 25%; the score statistics add value at larger drops, where q99 fails.

## Retractions and corrections

- An earlier "ADWIN detects ramp drift 17% faster than CUSUM" result came from
  a seed-overlap bug. Re-run out of sample with CUSUM's k tuned on separate
  trials, CUSUM was faster than ADWIN in 5 of 6 seeds (censored latency 303 vs
  364 events). CUSUM's fresh-window false-alarm rate is still higher
  (0.063 vs 0.043), so the comparison is not exactly matched. See
  [docs/BASELINE_COMPARISON.md](docs/BASELINE_COMPARISON.md).
- Results from threshold searches capped at 80 are invalid (cap artifact);
  those folders are not in the repository. The reference runs use a cap of 400.
- Strict threshold transfer (thresholds from the calibration run) failed its
  gate for k <= 0.1 (false-alarm rate 11-78% at a 5% target); it holds only
  at k >= 0.25 (raw) or k = 0.5 (residual), where power for 5-15% drops is at
  or near the null rate.
- The November note that a fixed q99 reference false-alarms 1.1% at lumisection
  scale came from one VAE seed; across seeds it varies from 0 to 100%
  (docs/prereg.md).

## Earlier JetHT results (offline features)

The pipeline started synthetic-only. CUSUM, ADWIN and BOCPD were then run on
real CMS Open Data (8.8M cached 2016 JetHT events, record 30558, provenance
checked against CERN's checksums) with controlled injected drift.
**Not yet run on real data:** Page-Hinkley, KSWIN, and the ACI/LORD/SAFFRON layer.

**Headline finding.** The proxy score responds to degradation
non-monotonically: moderate or slow degradation lowers it, severe, fast damage
raises it. At a matched held-out false-alarm rate a one-sided high-score
monitor catches only the severe regime; a monitor locked to the opposite
direction fails the other way; a direction-blind two-sided CUSUM on the
calibration residual catches both, strongly on synthetic data and modestly on
real data. The same sign flip reappears on the L1 runs (the residual's zero
crossing is near a 10% masked drop). On JetHT, real-data power for subtle
failures is limited by slow, pileup-related variation of the residual (window
means vary about 4x more than independent noise would), comparable to the
signal.

**Calibration caveat.** On real JetHT background the default CUSUM (k = 0.5,
h = 8) false-alarms in 66-68% of 5000-event windows, against 41% for ideal
Gaussian residuals, mainly from a 4% scale mismatch (held-out std 1.04x the
in-sample reference) plus the pileup-related variation. Every comparison is
therefore made at a matched false-alarm rate, with thresholds calibrated on
one set of windows and the achieved rate verified on independent ones.
Full breakdown: **[docs/REAL_DATA_VALIDATION.md](docs/REAL_DATA_VALIDATION.md)**.

## Quickstart

```
pip install -r requirements.txt
python main.py                          # small defaults, ~20-30s on CPU, synthetic data
python main.py --n-burn-in 5000 --n-events 3000 --n-trials 15 --vae-epochs 80
pytest tests/ -v                        # 107 tests
```

`main.py`'s default pipeline (burn-in, all four drift scenarios, the
radiation-damage case study, throughput benchmark) runs on synthetic data and
is the fast path for iterating on detector logic.

JetHT real-data validation:
```
python3 scripts/real_data_sweep.py --seed 0
python3 scripts/aggregate_real_sweep.py results/real_seeds/*.json
```

Held-out, matched-false-alarm comparison (run the synthetic control first; it
must come out nominal):
```
python scripts/real_heldout_residual_stats.py --source synthetic --plot
python scripts/matched_far_heldout.py --source synthetic --seeds 0 1 2
python scripts/real_heldout_residual_stats.py --plot
python scripts/matched_far_heldout.py --source real --seeds 0 1 2
```

Regenerate every summary table and figure from the saved results and check them
against the committed logs (about a minute, no data needed); see
[docs/REPRODUCE.md](docs/REPRODUCE.md) for the full order (caches, experiments,
tables, figures), and `bash scripts/clean_checkout_test.sh` for a from-scratch check:
```
bash scripts/reproduce_all.sh
```

Re-print the L1 results from the saved outputs (about two minutes, no
retraining), then the validity-gated tables:
```
bash scripts/final_run.sh show
python3 scripts/headline_table.py results/l1_validity_h400
python3 scripts/headline_tail.py results/tail_h400_smallk/cross_B_to_A results/tail_h400_smallk/cross_A_to_B
```
`bash scripts/final_run.sh full` and `scripts/run_l1_validity_h400.sh` re-run
the experiments (long-running). The L1 caches are built with
`build_real_cache_cmsl1t.py` and `scripts/build_l1_ordered_cache.py`, and
checked for chronological order with `l1_cache_inspect.py`. Protocol details:
[docs/L1_EVALUATION_PROTOCOLS.md](docs/L1_EVALUATION_PROTOCOLS.md).

## Layout

```
src/
  proxy_vae.py            AXOL1TL-style proxy VAE on jet/MET/HT/multiplicity features
  residual.py, residual_models.py   calibration residual (score vs pileup/mult/lumi regression)
  calibration_split.py    burn-in with separate VAE / regression / reference blocks
  matched_far.py          vectorised CUSUM first-passage, threshold calibration to a target
                           false-alarm rate, drift injection, Wilson intervals
  rate_monitors.py        tail-rate (exceedance-indicator) monitors
  injection_sets.py       drift injections by cache layout (JetHT vs L1T)
  feature_extraction_cmsl1t.py   L1T feature extractor
  stream_loader.py, real_pipeline.py, kinematics.py, evaluation.py, benchmark.py
  detectors/              cusum, page_hinkley, bocpd, adwin, kswin
  conformal/              aci.py (adaptive conformal), fdr.py (LORD, SAFFRON)
  drift_sim/              gradual, abrupt, radiation_damage, real_data_injection
main.py                   end-to-end orchestration on synthetic data
build_real_cache_cmsl1t.py, l1_cache_inspect.py, validate_extraction.py
scripts/                  sweeps, held-out matched-FAR (matched_far_heldout*.py), L1 validity
                           matrix (run_l1_validity*.sh), lumisection stability (ls_*.py), harm map
                           (harm_map.py), reporting (headline_table.py, headline_tail.py,
                           seed_intervals.py), confirmatory runs (conf_*, summarize_conf_*),
                           reproduce_all.sh; index in scripts/README.md
figures/                  paper figures F1-F6 (scripts/make_figures.py, make_figures_b.py)
tests/                    pytest suite, 107 tests
LICENSE                   MIT (code); the data are CC0
docs/
  prereg.md               pre-registration, gates, deviations and results log
  REPRODUCE.md            order of cache builds, experiments, tables and figures
  L1_EVALUATION_PROTOCOLS.md   how L1 calibration and evaluation windows are built
  FINDINGS.md             bugs found and design decisions made during development
  REAL_DATA_VALIDATION.md JetHT validation results and reproduction steps
  BASELINE_COMPARISON.md  matched-false-alarm comparison vs. Page-Hinkley/ADWIN/KSWIN
  ABSTRACT.md             draft abstract (not yet updated to the L1 results)
```

## Results summary (JetHT, offline features, unless stated)

All detection figures are at a matched held-out false-alarm rate of about 5%
per 2500 events. Per-configuration detail: docs/REAL_DATA_VALIDATION.md.

| Check | Result |
| ----- | ------ |
| Masked-channel, 40% drop, real JetHT | two-sided residual CUSUM 20-38% (k=0.1); oracle down-only 61-67%; one-sided up-only 1%; ADWIN 3%; BOCPD 0% |
| Masked-channel, 40% drop, synthetic control | two-sided 93-99%; down-only 98-99%; up-only 0% |
| Severe radiation damage (tau=400), real JetHT | two-sided CUSUM 100%, ADWIN 100%, up-only 99-100%, down-only 4-9%, BOCPD 0% |
| Slow radiation damage (tau=3000), real JetHT | oracle down-only 57-60%; two-sided 6-37% (depends on k); ADWIN 7-9%; up-only 2-3%; BOCPD 2% |
| Default-CUSUM false-alarm rate (h=8), 5000-event windows | real 66-68%; synthetic 29-41%; ideal Gaussian 41% |
| ADWIN vs. CUSUM, synthetic ramp drift (corrected) | out of sample, tuned k: CUSUM faster in 5/6 seeds (censored latency 303 vs 364 events); the earlier 17% ADWIN advantage was a seed-overlap bug |
| Python per-event cost (us / events per s) | CUSUM 1.33 / 751k; Page-Hinkley 1.60 / 626k; ADWIN 3.61 / 277k; BOCPD 106 / 9.4k; KSWIN 258 / 3.9k |
| Adaptive (ACI) vs. fixed threshold recall | ACI trades recall for calibration guarantees by design (FINDINGS.md); synthetic only |

## Known limitations

- **No untouched real run exists.** The public L1T dataset has only two
  zero-bias runs (396102, 398183); both were used for development. The
  confirmatory tests use untouched simulated signals (C1) and an independent
  simulated background (C2): new data, but not a new real run.
- Both L1 runs have a nearly flat mean pileup (about 64), so pileup decay
  across a fill is not tested on L1.
- Thresholds are set on windows from the monitored run, and detectors are
  started at fault onset. Both are easier than deployment (the strict-transfer
  gate failed for small k, see above).
- Eight VAE seeds in the main L1 tables (the four data regions are each used
  twice, so the seeds are not independent data), one VAE family, feature-level
  injected faults, and per-seed detection at a 15% drop varies from 14% to
  100% in some experiments; the pooled Wilson intervals are optimistic (use the
  seed-level intervals in `results/explore/seed_intervals.txt`).
- Harm estimates use simulated signal samples and a proxy score. At the tightest
  background fraction (0.003%) the thresholds rest on about 310 background events,
  and the figure itself assumes a trigger budget of order 1 kHz out of 40 MHz,
  which has not been checked against the AXOL1TL and CICADA documentation.
- No real fault episode: every fault is injected at feature level, and the
  lumisection analyses are bootstrap simulations of a shift-only model.
  Continuous monitoring on the ordered stream is not evaluated.
- Analyses after the registered ones are exploratory and labelled as such in
  docs/prereg.md.
- `real_object_stream()`'s live-XRootD/EOS path is untested against a live
  endpoint; all real-data work uses locally cached feature pools.
- The gradual-drift scenarios and the ACI/LORD/SAFFRON layer are synthetic-only.
- JetHT features are offline-reconstructed. The L1T features are real Level-1
  trigger objects (hardware integers) from 2025 running, but the anomaly
  score comes from a proxy VAE, not from AXOL1TL or CICADA.

For the full list of bugs found and design decisions made while building this,
see [docs/FINDINGS.md](docs/FINDINGS.md).

## Data and attribution

This is not a CMS result. It uses public data only:

- CMS Open Data record 30558 (2016 JetHT), DOI 10.7483/OPENDATA.CMS.8ALJ.MQSO.
- `CERN/anomaly_detection_cmsl1t` on Hugging Face, a mirror of Zenodo record
  10.5281/zenodo.21787779 (license CC0-1.0): Level-1 trigger objects from the
  2025 proton-proton zero-bias runs 396102 and 398183, plus simulated signal
  samples and a simulated SingleNeutrino background. Produced with
  `bb511/adl1t_datamaker` (commit `16dcaac`).
