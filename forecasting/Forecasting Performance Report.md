# Feeder Reserve forecast benchmark

## Decision

Use **slot trend adjustment** as the default October forecaster. It improved every June–September frozen-month replay over the 56-day seasonal baseline. The original baseline remains available via `--model baseline`. The below-20% target was not reached across those windows.

| Window | Original WAPE | Selected WAPE | Absolute gain | Relative reduction |
|---|---:|---:|---:|---:|
| June 2026 | 22.55% | 22.51% | 0.04 pp | 0.16% |
| July 2026 | 39.65% | 35.44% | 4.22 pp | 10.64% |
| **August 2026** | **24.38%** | **23.18%** | **1.20 pp** | **4.91%** |
| **September 2026** | **21.77%** | **21.39%** | **0.38 pp** | **1.76%** |
| Equal-window mean | 27.09% | 25.63% | 1.46 pp | 5.39% |

The August-only winner was the 50% baseline / 50% boosted residual blend at 21.50%. It lost to the original baseline in June and September. The compact boosted model had the best July score, 31.82%, and was worse than the seasonal baseline in the other three windows.

## Protocol and project inspection

The supplied workspace contained the design, documents and data. There was no runnable forecasting pipeline or Git checkout. The original method was reconstructed from its published recipe and reproduced to the reported precision before selecting a replacement. The previous design's 88/100 and 17/20 are internal rubric estimates and do not measure forecast performance.

The input contract uses a feeder meter and naive IST interval-end timestamp. The output predicts `Int-kWh-I` on its supplied scale, without applying the master multiplying factor. WAPE is `sum(abs(actual - forecast)) / sum(abs(actual))` over the same available labels, with no per-feeder averaging. The interval ending at 00:00 belongs to the preceding calendar day and is available at issue. Direct multi-step forecasts use a single freeze time, the start of the forecast month. Future actual readings and coverage do not enter features. The dataset has no ingestion times, so availability by timestamp is an explicit replay assumption. October exact keys are used only to join evaluated predictions after inference. The committee holds October actuals.

June and July served as development windows for the short-window and tree recipes. August and September provide chronological backtests with held-out labels at each issue. These periods were already used to measure the original baseline, so this is not independent hidden-test evidence. The matched labelled row counts were 3,540,233 in June, 3,650,381 in July, 3,679,329 in August and 2,577,159 in September. Report September on the observed subset because a source batch is missing. Official Data Guide, pp. 7 and 12.

## Controlled comparison

Times describe the measured execution path, excluding source input load unless stated. Equal-window mean weights each monthly score equally. Worst is the largest monthly score.

| Method | June | July | August | September | Mean | Worst | Runtime | Generalization risk |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 56-day seasonal median | 22.55% | 39.65% | 24.38% | 21.77% | 27.09% | 39.65% | Seasonal | Stale levels during rapid regime changes |
| 7-day lag + fallback | 23.41% | 39.94% | 26.40% | 23.00% | 28.19% | 39.94% | Seasonal plus lag lookup | Recent observations only cover a small part of the horizon |
| 28-day lag + fallback | 31.65% | 43.89% | 30.16% | 26.98% | 33.17% | 43.89% | Seasonal plus lag lookup | Single readings carry event effects |
| 14/56-day profile blend | 23.67% | 35.98% | 24.22% | 23.34% | 26.80% | 35.98% | Seasonal | Short-window sampling noise and gaps |
| 21/42/56-day profile blend | 22.22% | 38.23% | 23.37% | 22.06% | 26.47% | 38.23% | Seasonal | Improvement varies with coverage and window |
| Recency-weighted slot ratio | 22.25% | 35.80% | 23.01% | 21.48% | 25.63% | 35.80% | Seasonal | Similar average with higher worst-window error |
| **Slot trend adjustment** | **22.51%** | **35.44%** | **23.18%** | **21.39%** | **25.63%** | **35.44%** | Seasonal, 5.58 s October forecast | Abrupt shifts and sparse recent support |
| Histogram boosting, all features | 26.83% | 35.93% | 23.52% | 24.12% | 27.60% | 35.93% | Boosting, 5.3–6.1 s fit | Fitted cross-feeder patterns shift across months |
| Histogram boosting, compact and shallower | 34.62% | 31.82% | 26.04% | 22.62% | 28.77% | 34.62% | Boosting, 2.8–3.8 s fit | Largest June degradation |
| 50% baseline / 50% boosted residual | 22.78% | 37.44% | 21.50% | 21.88% | 25.90% | 37.44% | Boosting plus blend | August gain did not transfer |
| 25% baseline / 75% boosted residual | 24.45% | 36.58% | 21.89% | 22.77% | 26.42% | 36.58% | Boosting plus blend | Greater dependence on the unstable learner |
| Chronologically calibrated trend multiplier | 25.39% | 33.77% | 24.25% | 21.50% | 26.23% | 33.77% | Seasonal plus earlier replays | Tuning extrapolated too aggressively in June |

**Measured timing.** The reference and three profile candidates shared 7.66–7.73 s per month for snapshot/profile construction on the local single-thread run. The selected October profile took 5.58 s and key loading, CSV writing and verification took 16.66 s with the labelled panel already loaded. Boosting used four threads on an AMD EPYC 7H12 host. Building origin features took 72.45–100.32 s per window in independent cold backtests before in-memory reuse was added. Joint monthly inference across residual, compact, baseline, adaptive, ensembles and lag variants took 21.63–23.86 s. Fit runtimes exclude those shared steps.

**Selection rationale.** The selected policy scales the 56-day weekday-slot forecast by a bounded, damped recent/older slot ratio. It compares medians from the latest 14 and preceding 42 days. The adjustment is applied when recent coverage exceeds 40%, clipped to a ratio of 0.55–1.65, and damped with a fixed 0.55 gain. It reuses the existing hierarchy fallback and has no extra data dependency. The adaptive alternative's mean differs by less than 0.01 pp from the selected method. The selected method improves July's worst-window error by another 0.37 pp and passed a targeted dropout check. This result is too close to establish a meaningful difference in average WAPE between the two trend variants.

**Tuning and stopping.** The boosted trials used a weighted L1 residual objective with 100 trees/31 leaves and a combined smaller-feature/85-tree/15-leaf ablation. The latter changes both depth capacity and features, so its result cannot establish individual feature importance. The blends used fixed weights. A final exploratory test chose multipliers 0–1.5 in steps of 0.25 on the mean WAPE of fully resolved earlier origins starting in February, then evaluated the next origin. It chose 1.5 in June–September and hurt June and August. Given the unstable additional gains, the fixed policy was retained. LightGBM and CatBoost were unavailable. The code provides an optional LightGBM backend, which was not benchmarked. No LightGBM performance is claimed.

## Which errors matter

The highest-demand quartile contributed **57.0% in August and 50.3% in September** of baseline absolute error. The lowest-demand quartile generated **20.7% and 26.6%**, including reported zero loads that generated **14.6% and 19.8%**. All-zero cohorts have undefined WAPE and are summarised by absolute-error share. The ten worst feeders accounted for **20.6% of August and 11.8% of September** baseline error. Feeders with over seven days of stale history had high WAPE and represented roughly 9% of errors in both months. Days with hour or calendar effects cannot be reliably ascribed to weather, festivals, outages or topology changes from these files alone.

| Matched segment | August baseline → selected | September baseline → selected |
|---|---:|---:|
| Upper demand quartile | 20.44% → 20.10% | 16.10% → 15.55% |
| Highest 5% of demand | 14.21% → 14.29% | 15.29% → 14.96% |
| Weekdays | 23.96% → 23.46% | 22.65% → 22.21% |
| Weekends | 25.26% → 22.58% | 19.59% → 19.34% |
| 18:00–22:00 IST | 20.81% → 20.59% | 19.35% → 18.75% |
| First forecast week | 22.19% → 23.53% | 16.35% → 15.84% |
| Day 22 onward | 24.46% → 23.13% | 28.78% → 28.71% |
| History under 50% coverage | 71.14% → 71.11% | 52.38% → 52.35% |
| Lowest demand quartile | 186.12% → 171.70% | 234.20% → 236.04% |

Large adjacent changes (≥0.5 in supplied units when both labels were available) had baseline WAPE of 48.98% in August and 48.38% in September, accounting for about 11% and 13% of total error. A frozen month forecaster cannot observe the future trigger for a ramp. The trend adjustment reduced the signed normalised August bias from **+12.45% to +4.56%**. July's bias remained **+28.38%**, down from **+32.92%**. For 818 feeders with at least 90% coverage in all five months from May through September, mean recorded import fell from **1.398 in June to 1.119 in July**, about 20%. The shift persists on a stable roster. The available fields cannot establish its cause. September bias increased to **+2.04%** from **+1.08%**. MAE moved from 0.274 to 0.260 in August and from 0.244 to 0.240 in September. August RMSE rose from 1.183 to 1.194, showing the largest misses remain sensitive. September RMSE fell from 0.691 to 0.667.

**Stress test.** Withheld the last seven days of history for a seeded random 25% of substation groups from both baseline and trend calculations. Evaluated the same labels in both variants. Whole-window WAPE went from 25.05% to 23.61% in August and 22.24% to 21.75% in September. Affected-subset WAPE went from 34.37% to 33.00% and from 23.85% to 22.66%. These are single-seed synthetic-history tests. They support robustness to this scenario and leave broader coverage shifts unverified.

## Export and submission status

The selected forecaster was executed across all **3,771,493 requested October keys**. The verified CSV has one finite, nonnegative prediction per distinct source key with unchanged ordering, expected column names, UTF-8 encoding and naive IST. The large output is a private derivative. The reproduction command uses the official CSV contract. The normal CLI verified the full export in 23.1 seconds after input load. Optional Parquet writing requires PyArrow and was not tested on this host. The rules specify that the committee gives the actual response time limit if it asks for a prediction file. No time limit or hidden October score was supplied. Official Data Guide, pp. 12 and 16.

The scoring pipeline is ready to rerun. A full Stage 2 submission also needs a working demonstrated application integrating a trained model, private code-only repository with the team's chosen licence, final PDF deck, technical note and demo video. These materials and portal submission are outside this benchmark. The trained CPU residual route remains available for prototype integration, with the verified seasonal forecaster as the default for accuracy. If making a trained model the final decision path, report its own scores and show how the application chooses when to use it. Official Stage 2 Submission Guide.

## Reproduce

See [runner instructions](README.md). `backtest --baseline-only` reproduces reference and seasonal candidates, `backtest` adds CPU boosting comparisons and `stress` checks grouped history loss and `calibrate` repeats the earlier-window tuning experiment. The source dataset and private export must stay outside any submission repository. The five forecast regression tests cover feature isolation, training-origin limits, stress-test history masking, the exact-key export and the metric formula.
