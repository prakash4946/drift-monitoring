# drift-monitoring

Production ML models decay silently when the live data distribution moves
away from the training distribution. This project implements two classic
drift detectors from scratch — **Population Stability Index (PSI)** and the
**two-sample Kolmogorov–Smirnov (KS) test** — plus an alert policy, and
scores the detector itself over labelled simulated production windows.

All data are **synthetic**: four simulated product-analytics features
(age, income, session minutes, clicks per session). A drift parameter
shifts the production distribution (younger, higher-income users with
shorter sessions), mimicking e.g. a marketing-channel change.

## Approach

- `src/data.py` — reference distribution and production windows with a
  controllable drift strength in [0, 1]; `simulate_windows` produces
  half clean / half drifted windows with ground-truth labels.
- `src/drift.py` — PSI with quantile bins of the reference and floored
  proportions; KS statistic via empirical CDFs and an asymptotic p-value
  from the Kolmogorov distribution series; per-feature report; alert
  policy (PSI < 0.10 stable, < 0.25 warning, ≥ 0.25 alert; a window fires
  on any alert or ≥ 2 warnings).
- `demo.py` — evaluates the detector over 60 simulated windows and prints
  per-feature reports for one drifted and one clean window.

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                       # writes results.json
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

Detector over 60 simulated windows (30 clean, 30 drifted with strength
0.15–0.85, 600 rows each, reference n=4000):

| Metric | Value |
|---|---|
| Precision | 1.0 |
| Recall | 0.9 |
| F1 | 0.9474 |
| TP / FP / FN / TN | 27 / 0 / 3 / 30 |

For an example strongly drifted window (strength 0.85) the alert fired,
with the largest PSI on `clicks_per_session` (PSI 2.4859, KS
0.5659). The example clean window did not alert
(max PSI 0.0277).

## Limitations

- Synthetic data with a single, smooth drift direction; real drift is
  messier (seasonality, label delay, schema changes).
- PSI bands (0.10/0.25) are industry rules of thumb, not calibrated to a
  downstream model's actual performance loss.
- Univariate detectors only: correlation-structure drift between features
  is invisible here. A production system would add multivariate checks
  (e.g. a domain classifier) and tie alerts to model-quality metrics.
- KS p-values are asymptotic and, at these sample sizes, almost always
  "significant" — the PSI effect size is the more useful alert signal.

The 3 missed windows are the subtlest drifts: the policy deliberately
requires a clear PSI signal, so very weak drift passes until it grows.
