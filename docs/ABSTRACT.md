# Abstract (working draft)

**Author:** Amishi Agrawal

Learned anomaly triggers are trained on past data and then run while detector conditions change. I evaluate monitors
for the anomaly score of such a trigger under injected detector drift, using a protocol that separates calibration,
validation, tuning and evaluation windows and compares monitors at a matched false-alarm rate. The score comes from a
proxy variational autoencoder on 12 summary features, not from AXOL1TL or CICADA, and the data are two public 2025 CMS
Level-1 zero-bias runs, with simulated background and signals for tests registered before evaluation.

Matching the false-alarm rate in sample understated it on a synthetic control (0.048 against 0.079 on fresh windows),
and calibration did not transfer reliably between runs. Over 2,500-event windows, score-based CUSUM monitors detected
masked-channel drops of 15% in 73% to 96% of windows and drops of 25% or more in all of them, while 5% to 10% drops
were unreliable. A covariate-corrected residual showed no consistent advantage over the raw log-score. Simple
tail-rate monitors were weaker at this scale for drops of 15% to 25%, but an exploratory lumisection-scale simulation
with re-baselined references found them comparable or better up to 25%. Of two registered confirmatory tests, one
(simulated background) met all four predictions and the other (18 unused signals) met two of four: the size of the
efficiency loss seen in development did not generalise to easily selected signals. Faults are injected at feature
level and no real fault episode is tested.
