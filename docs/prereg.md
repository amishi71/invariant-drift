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
