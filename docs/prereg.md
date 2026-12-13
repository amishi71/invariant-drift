# Pre-registration (written 2026-11-12, before baseline results exist)

Monitors (same streams, same injections, matched held-out FAR 0.05 per T=2500):
 M1 raw log-score CUSUM; M2 spline-residual CUSUM;
 M3 tail-rate CUSUM on exceedance indicators at healthy quantiles q90, q99, q99.9.
Injections: l1_calo masked drop of 5, 10, 15, 25, 40%, seeds 0-3, cross-run B->A and A->B.
Protocol: calibrate on drift-free windows, verify FAR on independent windows, h-max 400.
Cells still unachievable at cap 400 are reported as detector failures, not dropped.

Hypotheses:
 A: for some injected fault, M1 or M2 has power >= 0.8 while every M3 variant has power < 0.5
    at matched FAR.
 B: the best M3 variant matches or beats M1/M2 on every fault tested.
 C: methodology results stand regardless (cap artifact, in-sample FAR understated ~1.6x).
Harm (if Phase 4 is reached): a fault is harmful if signal efficiency at a threshold recalibrated
 to a fixed 1% healthy background rate drops >10% relative, or the frozen-threshold background
 rate changes >20% relative. Signal efficiency is on simulated samples (proxy only).
No change to faults, magnitudes, FAR or thresholds after results are seen.
Deviations will be logged here with a reason.

## Deviations and additions (logged 2026-11-12, after event-scale results were seen)
- k grid for the tail-rate comparison extended to 0.01 and 0.02 after observing that tail shifts are small per event.
  The first tail run (k >= 0.05) is superseded by results/tail_h400_smallk.
- Added lumisection-scale stability/detectability (scripts/ls_stability.py) and a harm map (scripts/harm_map.py)
  after seeing event-scale results. Neither was part of the original comparison.
- The raw and residual detection numbers for the 15% and 40% drops (cross B->A) were known before this file was committed.
- The harm criterion is applied as written; its "bandwidth" flag also counts a background-rate DECREASE, which is
  not a bandwidth problem. Frozen and recalibrated signal efficiencies are reported separately.

## Robustness gates (logged 2026-11-12, BEFORE running them)
- Gate 1 (strict transfer, results/strict): "fixed reference transfers" is accepted only if achieved held-out FAR
  is <= 2x target (<= 10% at the 5% target) in BOTH directions. Otherwise it is reported as falsified.
- Gate 2 (fine signed LS grid, results/ls_fine): for every drop 5-40%, at least one statistic has |shift|/LS-SD >= 3.
  Any grid drop where a statistic is < 3 is reported as that statistic's blind spot (signed shifts read, not d').
- Gate 3 (harm map, 20 VAE seeds): "invisible harm" = |bkg-rate change| <= 5% AND frozen efficiency loss >= 20% at
  the 1% operating rate. Claimed as a finding only if it occurs in >= 70% of seeds at some drop >= 25% (per signal).
  Otherwise reported as "k of 20 VAE realisations".

## Gate results (2026-11-12)
- Gate 1: FAILED for k <= 0.1 (FAR 11-78% at 5% target); met only at k >= 0.25 (raw) / k = 0.5 (residual).
- Gate 2: PASSED (min best-statistic d' = 3.9 on the fine grid, seed 0). Zero crossings: residual ~9.5%, q90 ~20%.
- Gate 3: pending (20-seed batch).

## Gate refinements (2026-11-12)
- Gate 1: passing settings are raw two-sided k=0.25 (FAR 8%/6%) and residual k=0.5 (6%/4%). At those settings power for 5-15% drops is
  at or near the null FAR (15%: 14%/35% raw k=0.25); only >=25% drops are detected (100% at k=0.25). Residual offset (0.069) is ~2x raw log-score (0.035).
- Gate 2 (seeds 0-2, default drops): best-statistic d' >= 4.0 at every tested drop, but the residual-mean shift at 10% ranges -0.000 to +0.063
  across VAE seeds: blind-spot location is VAE-dependent. q90 ~20% crossing seen in seed 0 only.

## LS re-baselining experiment (logged 2026-11-12, BEFORE running; exploratory)
- Policies: fixed reference; reference re-estimated from first n_warm in {1,5,30} healthy LS of the monitored run.
- Matched FAR: CUSUM (k=0.5 SD) threshold set so healthy P(alarm within 100 LS) = 5%. Detection = P(alarm within 20 LS).
- A policy "recovers" if detection of a 15% drop >= 80% at matched FAR (some statistic). Absorption (fault present during warm-up) is
  reported for every policy. Model limits: iid bootstrap of healthy LS, additive-shift faults, sigma from the monitored run.

## LS re-baselining results (2026-11-12, seed 0, shift-only iid model)
- Strict fixed reference false-alarms: resid mean FAR 100%, logscore 100%, q90 98.9%, q99 1.1% (5% budget per 100 LS).
- Fixed q99 detects 5-25% drops at 100%, blind at 40% (3-14%). Re-baselined q90 (n=30) detects 5-40% at 100% (fill-length budget).
- n<=5 LS baselines are unusable at fill-length budget; fault present during warm-up is absorbed (~0%) for all re-baselined monitors.
- Pre-registered "recovers" criterion (15% drop >=80%) met by re-baselined resid/q90 (n>=5) and by fixed q99; the criterion does not discriminate between policies.

## Results of the pre-registered comparison (logged 2026-12-07, after all event-scale tail results were seen)
Source: results/tail_h400_smallk (cross_B_to_A, cross_A_to_B), seeds 0-3, window 2500, target FAR 0.05, h-max 400, l1_calo injection.
Scoring rule: k is chosen on separate tuning windows; a cell counts only if the pooled held-out FAR has Wilson lower bound <= 5%.
scripts/headline_tail.py implements this rule and was written AFTER the results were seen (reporting filter; no change to faults, magnitudes, FAR or thresholds).
- Hypothesis A: HOLDS at the 15% masked drop in both directions, and at no other fault.
  B->A: M1 84%, M2 86%, best M3 44% (q99). A->B: M1 100% (k=0.05), M2 80% [77,82] (point estimate at the cutoff), best M3 30% (q99).
  At 25% drops the best M3 reaches 58% (B->A) and 67% (A->B), so the "< 0.5" half of A fails there.
- Hypothesis B: REJECTED in both directions. M3 matches M1/M2 only for 40% drops and radiation damage (q90 100%), and at 10% in B->A (33% vs 30%).
- Hypothesis C: supported (synthetic baseline: CUSUM FAR 0.048 in-sample vs 0.079 on fresh windows).
- Limits of this evidence: thresholds are set on windows from the monitored run (not the strict-transfer setting that failed Gate 1 for k <= 0.1);
  detectors start at fault onset; 4 VAE seeds; one VAE family; two runs; injected faults in feature space.
- Exploratory observations, NOT pre-registered: (i) detection at 5-10% drops is direction-dependent and non-monotone (two-sided residual, three_way: 0/30/86% in B->A vs 15/2/80% in A->B at 5/10/15% drops);
  (ii) the two-sided residual threshold equals the larger of the two one-sided thresholds in every seed, inflating it 1.1-8.1x over the smaller branch (largest at k=0.01);
  (iii) heuristic: a shift s is detectable within N events roughly when s > h/N + k. Untested beyond N=2500.

## Confirmatory evaluation: C1 (untouched signals) and C2 (SingleNeutrino simulation)
Registered 2026-12-08, BEFORE any result exists on these data.

**Status at registration.** Only data preparation has been run (`scripts/build_confirmatory_caches.py`, which builds `data/real_cache/conf_*.npz`, and
`scripts/build_conf_sn_monitor.py`). No score, threshold, efficiency or detection probability has been computed on any `conf_*` file.

**Why this exists.** The public L1T dataset contains only two real zero-bias runs (396102, 398183). Both were used throughout development: the ordered
caches hold the train, valid and test partitions (10,363,769 and 10,523,867 events) and the four evaluation regions are quarters of the whole run. No untouched real
run exists. These tests therefore use data never used in development and are labelled for what they are: **C1** is new simulated signal samples (real new data for the
harm claims); **C2** is an independent simulated background (a mechanism test, NOT a replication on real data).

**Frozen method.** Tag `v2-conf-frozen`, created after this entry, `scripts/{run_conf_harm.sh, build_conf_sn_monitor.py, conf_c2_burnin.py, summarize_conf_harm.py,
summarize_conf_c2.py}` and the `--signal-glob` option of `scripts/harm_map.py` are committed. The method is the evaluation protocol of tag `v1.1.1-evidence-complete`: proxy VAE
(n_vae 20,000, n_reg 10,000, n_ref 10,000, 40 epochs), design `pu_spline`, `l1_calo` injection with requantization 0.5, 2500-event windows, target false-alarm probability 0.05 per
window, h-max 400, k chosen on separate tuning windows, and a cell counted only if its pooled held-out false-alarm rate has Wilson lower bound <= 5%. Nothing is tuned between the tag and the runs.
Per-branch thresholds, offset re-baselining, an N = 5000 window test, other scorers, ARL curves and anything not listed below are exploratory and will be labelled as such.

### C1: harm map on 18 simulated signals not used in development
- **Data.** `conf_*_valid.npz` for: GluGluHTo2B_Par-MH-125, GluGluHto2G_Par-MH-125, GluGluHto2G_Par-MH-90, GluGluHto2Tau_Par-MH-125, GluGlutoHHto2B2WtoLNu2Q_Par-c2-0-kl-1-kt-1,
  HHHto4B2Tau_Par-c3-0-d4-0, HHHto6B_Par-c3-0-d4-0, SUSYGluGluToBBHTo2B_Par-M-1200, SUSYGluGluToBBHToBB_Par-M-120, SUSYGluGluToBBHToBB_Par-M-600, TTHTo2C_Par-MH-125, TTHto2B_Par-MH-125,
  VBFHTo2C_Par-MH-125, VBFHto2B_Par-MH-125, WtoTauto3Mu, ggH-suep-decay, haa-4b-ma15, smj-case-A (each subsampled to at most 300,000 events per seed).
- **Procedure.** Identical to the development harm map (`scripts/run_robustness.sh`): calibrate on the first quarter of run 398183, background = random events of run 396102, rates 0.01 and 0.001,
  drops 5/10/15/25/40%, primary rate 0.01, 20 VAE seeds (0-19), via `scripts/run_conf_harm.sh`. The harm criterion is unchanged.
- **Predictions** (development values in brackets: medians over 20 seeds for SUSY M=350 / VBF H to tautau). Per signal, medians over seeds at rate 0.01. Signals whose median healthy
  efficiency is < 0.02 are reported but excluded from P1-P3. "Holds" means in at least ceil(0.8 x eligible signals) signals.
  - **P1** recalibrated-threshold efficiency change at a 15% drop is greater than -10% (dev: -4.0% / -6.5%).
  - **P2** frozen-threshold efficiency change at a 25% drop is <= -15% (dev: -22.3% / -27.2%).
  - **P3** recalibrated-threshold efficiency change at a 40% drop is <= -20% (dev: -31.8% / -36.3%).
  - **P4** the "invisible harm" criterion (|background-rate change| <= 5% and frozen efficiency change <= -20% at some drop >= 25%) is met in >= 14 of 20 seeds for at most 2 signals (dev: 2 of 20 seeds for both).
- **Verdict.** `scripts/summarize_conf_harm.py` applies these rules. C1 is "confirmed" only if P1-P4 all hold; otherwise the paper states which fail.
- **Limits.** All signals share the same VAEs and background, so they are not independent tests; P4 depends on the background response only. Signals are simulated and the score is a proxy.

### C2: SingleNeutrino simulation as an independent background (mechanism test)
- **Data.** Calibration: first 300,000 events of `conf_singleneutrino_valid.npz` (VAE, regression, reference use its first 40,000; events 40,000-299,999 are used only by the burn-in diagnostics).
  Monitoring pool: `conf_singleneutrino_monitor.npz` = valid[300000:] + test, shuffled once with seed 12345 (1,700,000 events = 680 windows). The simulation has no chronology (lumi, time, orbit and run are placeholders).
- **Design.** 250 calibration / 150 validation / 200 evaluation / 80 tuning windows (all 680 slots), mode `three_way` only (the simulation is exchangeable, and `span` needs spare slots), 8 VAE seeds (0-7) on the same
  monitoring pool with windows re-drawn per seed (so the seeds are not independent data), the other settings as in the frozen method. k grid 0.01 0.02 0.05 0.1 0.25 0.5.
- **Stage B (before evaluation).** `scripts/conf_c2_burnin.py` trains the same VAEs on the calibration blocks and measures, on events 40,000-299,999 only, the R^2 of the log-score on the covariates and the z-shift that each masked drop
  produces in the raw log-score and in the residual. Its output `results/conf_c2/burnin.json` is committed before the evaluation is run and fixes the predicted class of every cell: with S_HIGH = 0.11 and S_NULL = 0.04, a monitor
  whose measured |shift| at a drop is >= S_HIGH is predicted "high", <= S_NULL "null", otherwise "open". (Basis: Gaussian i.i.d. theory gives h(k=0.05) = 61.1 for a 5% per-window false-alarm probability, so a shift s should be detectable
  within N = 2500 events roughly when s > h/N + k = 0.0745; S_HIGH = 1.5x and S_NULL = 0.5x that, rounded.)
- **Hypotheses** (evaluated by `scripts/summarize_conf_c2.py`; "power" = pooled detection probability of the selected k at the stated drop; rho = |residual shift| / |raw shift|, median over seeds):
  - **H1 covariate benefit.** If rho >= 1.2 at a drop of 5, 10 or 15%, the residual monitor's power exceeds the raw monitor's by >= 5 points there (unless both >= 95% or both <= 8%). If rho < 1.1 at all three, the two differ by < 10 points at all three.
  - **H2 threshold level.** The median two-sided residual threshold h at k = 0.05 (target 0.05) lies in [50, 80] (real L1 runs: 81 to 180).
  - **H3 shift rule.** Among the cells (monitor x drop) classed "high" or "null", at most one violates the prediction ("high" needs power >= 0.8, "null" needs power <= 0.2).
  - **H4 calibration.** The pooled held-out false-alarm rate of the selected monitors lies in [3%, 7%].
  Tail-rate monitors are reported descriptively; no prediction is made for them.

### Reporting and deviations
All seeds and all outcomes are reported, failed predictions with the same prominence as passed ones. Any deviation from this entry is logged below with its date and reason BEFORE the affected result is looked at.
The 8-seed extension of the development tables is a precision improvement on existing claims, not part of this confirmatory registration.

#### Deviation log (confirmatory)
(none yet)
- Post-hoc note (2026-12-08, written after the C2 results were seen; NOT registered): exploratory item (iii) above ("a shift s is roughly detectable within N events when s > h/N + k") was too conservative: in the simulation a residual shift of +0.055 at a 10% drop (below h/N + k = 0.0745) was detected 79-83% of the time. In i.i.d. data power is approximately Phi(s*sqrt(N) - 1.645) (0.87 predicted, 0.83 observed). To be tested on the real runs with the measured window-mean inflation factor kappa.
- Post-hoc exploratory (2026-12-09, after C2 results; NOT registered): two-sided residual CUSUM threshold h vs k (target 0.05 per 2500 events, scripts/explore_threshold_vs_k.py, results/explore/threshold_vs_k.txt). The simulation is within ~10-20% of Gaussian theory at all k; the real runs are 1.1x the simulation at k >= 0.25 but 1.2-2.2x at k <= 0.1, the signature of low-frequency variation rather than heavy tails. 4 seeds per real direction; B->A and A->B differ.

#### Confirmatory results (logged 2026-12-09)
- C1 (18 untouched signals, 20 VAE seeds, results/conf_harm, results/logs_conf/c1_summary.log): P1 PASS (15/18, exactly the required count; failures gghsuepdecay -23.3%, glugluhto2gparmh125 -13.0%, glugluhto2gparmh90 -14.4%), P2 FAIL (10/18), P3 FAIL (8/18), P4 PASS (0 signals with invisible harm in >= 14 seeds). Verdict: partially confirmed. No signal was ineligible (lowest healthy efficiency 0.042). All 8 signals failing P2 have median healthy efficiency >= 0.78.
- C2 (SingleNeutrino simulation, 8 VAE seeds, results/conf_c2, results/logs_conf/c2_summary.log): H1 PASS (rho 1.07; residual and raw differ by 6, 4 and 0 points at 5, 10 and 15% drops), H2 PASS (median h at k=0.05 is 68.2; Gaussian theory 61.1; real runs 81-180), H3 PASS (6 constrained cells, no violations), H4 PASS (pooled held-out false-alarm rate 4.7% raw, 4.6% residual). Verdict: all four hold. H1 and H3 constrained only easy cells (see text above).
- Post-hoc exploratory (NOT registered): C1 harm vs baseline efficiency (scripts/explore_harm_vs_eff0.py, results/explore/harm_vs_eff0.txt).

#### Development update and late notes (logged 2026-12-10)
- Development update (NOT part of the registration): the cross-run tail tables were extended from 4 to 8 VAE seeds (seeds 4-7 are VAE replicates on regions 0-3; scripts/run_ext_seeds.sh; results/logs_conf/headline_tail_8seeds.log). The registered A/B/C verdicts above were scored on 4 seeds and are not changed. With 8 seeds, hypothesis A at the 15% drop: B to A, score 90-92% against a best tail-rate variant (q99) of about 50%, which is borderline for the "< 0.5" criterion; A to B, score 96% (raw) and 73% (residual) against a best tail-rate variant of 36%. Hypothesis B remains rejected. The residual's 15% detection in A to B is now 73%, below 0.8 (the raw score's is 96%).
- Late note: the note on haa-4b-ma15 and on the double launch of the C2 evaluation was meant to be logged before the C1 results were viewed. It was not committed at that time and is logged now, after the C1 results were seen. haa-4b-ma15 was already in the registered C1 list and was kept; no analysis choice depended on it. It carries overlaid pile-up: each event is merged with a real zero-bias event drawn from the validation and test splits of runs 396102 and 398183 (dataset card). The C2 evaluation was launched twice: the first launch completed all 8 seeds, the second skipped them (--skip-existing) and only re-aggregated, overwriting results/logs_conf/c2_tail.log. The first launch had a malformed flag (--h-max400), probably ignored; --h-max defaults to 400 and the largest threshold used was 200.
- Late note: the 8 C2 seed result files (results/conf_c2/tail) were not tracked when the C2 and C1 results were logged (an oversight) and are committed on 2026-12-10, as produced by the runs of 2026-12-09.
- Regenerated 2026-12-10: results/explore/threshold_vs_k.txt was first produced with 4 seeds per real direction and is regenerated with 8 (scripts/reproduce_all.sh flagged the difference from a clean checkout). The real-run medians moved by less than 10; the conclusion is unchanged (real thresholds within about 15% of the simulation's at k >= 0.25, roughly 1.1 to 2.2 times larger at k <= 0.1).

#### Exploratory (NOT registered; logged 2026-12-10 before running): harm at tighter background fractions
- The C1 harm map at background fractions 1%, 0.1%, 0.01% and 0.003% (scripts/run_conf_harm_lowrate.sh; all 10.4M events of run 396102 as background; the same 18 signals; 20 seeds). Motivation: production anomaly triggers run at much tighter fractions than 1% (about 0.003% if the budget is of order 1 kHz out of 40 MHz; to be checked against the AXOL1TL and CICADA documentation). No predictions are made. The registered rules P1-P3 are applied at each rate with the same definitions (exploratory); signals whose healthy efficiency is below 0.02 at that rate are excluded; P4 (the rate-change criterion) is not evaluated below 0.1% because the background rate is then estimated from only a few hundred to a thousand events.

#### Exploratory (NOT registered; 2026-12-10; offline, from the saved lumisection files): pileup dependence and lumisection-scale detectability
- scripts/ls_pileup_dependence.py, scripts/ls_detectability_table.py, results/explore/ls_pileup_dependence.txt, results/explore/ls_detectability_table.txt. Per-lumisection pileup spans only 62.7-64.7 (run 396102) and 61.0-65.0 (run 398183). Median over files (quadratic fit, in sample): pileup explains 7% (tail q99), 17% (residual mean), 33% (tail q90) and 37% (raw log-score mean) of the healthy LS-to-LS variance; correcting for it would raise d' by 1.04, 1.10, 1.23 and 1.26. A smooth time trend adds nothing. Per-lumisection d' (median over VAE seeds): the means dominate from a 15% drop; the tail fractions are comparable at 5-10% and far less VAE-dependent (at a 10% drop on run 396102 the minimum over seeds is 0.0 for the residual mean and 3.2-4.4 for the tail fractions). One VAE seed per file; d' is detectability of a per-lumisection shift, not a detection delay.

#### Exploratory B1 results (logged 2026-12-13; rates and rules as announced on 2026-12-10; NOT registered)
- results/conf_harm_lowrate (20 seeds, 18 signals, background = all 10.4M events of run 396102; the batch took about 5.6 hours); summaries in results/logs_conf/lowrate_summary.log and results/explore/harm_vs_eff0_lowrate.txt. The 1% block reproduces the registered C1 counts exactly (P1 15/18, P2 10/18, P3 8/18, P4 0).
- Eligible signals (healthy efficiency >= 0.02): 18 at 1%, 17 at 0.1%, 13 at 0.01%, 11 at 0.003%. P2 (frozen threshold, 25% drop, change <= -15%) holds at 0.1% (17/17), 0.01% (13/13) and 0.003% (10/11). P3 (recalibrated threshold, 40% drop, change <= -20%) fails at every fraction below 1%: 5/17, 0/13, 0/11; at 0.003% the recalibrated change at a 40% drop is positive for 10 of 11 eligible signals (up to +12.6%). P1 holds at every fraction.
- Reading: at tighter fractions the harm is concentrated in the frozen-threshold case; recalibration to the same background fraction recovers or improves the efficiency, so the registered P3 result is specific to the 1% fraction. At 0.003%, 7 of 18 signals have healthy efficiency below 0.02 with this proxy score. Caveats: thresholds come from the same background sample; the 0.003% threshold rests on about 310 background events; the score is a proxy.

#### Exploratory (NOT registered; 2026-12-13; offline): lumisection-scale policies across all saved VAE seeds
- scripts/ls_policy_table.py, results/explore/ls_policy_table.txt; the same shift-only iid model as scripts/ls_rebaseline.py (healthy lumisections bootstrapped, additive shift, fault absent during warm-up); budget 5% per 100 lumisections, detection = alarm within 20. With a fixed reference calibrated on the other run, the monitors false-alarm in most cases (median 82-100% within 20 lumisections for the mean and q90 statistics); the q99 rate monitor varies from 0 to 100% across VAE seeds (median 25% on run 396102, 100% on run 398183). With a reference re-estimated from 30 healthy lumisections the rate monitors detect 5-25% drops at nearly every seed; q99 collapses at a 40% drop for some seeds; the score-mean monitors have blind spots at 5-10% drops (minimum over seeds 0-7%).
- Correction: the entry of 2026-11-12 reported a fixed q99 false-alarm rate of 1.1%; that came from the seed-0 file and does not hold across seeds.
