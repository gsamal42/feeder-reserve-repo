# Feeder Reserve forecasting runner

This directory contains the code for a direct, frozen-month 15-minute forecast for Statement 1. Put only code and approved documentation in the submission repository. Keep the challenge dataset, private experiment outputs, predictions and any trained weights in approved storage outside the checkout. The source directory is read-only for all commands.

## Environment

Python 3.12 on Linux. Create a virtual environment and install the pinned CPU dependencies. The bundled reader for the supplied Parquet input files requires Linux `libzstd.so.1`. To use the standard PyArrow reader and write Parquet predictions, install `forecasting/requirements-arrow.txt`. To benchmark the optional LightGBM backend, install the optional requirements file. The benchmarks used the scikit-learn backend with the bundled local reader.

From the checkout root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r forecasting/requirements.txt
python -m unittest forecasting.test_forecast -v
```

Use an approved external directory containing the original `train`, `val`, `test` and `reference` trees. Read only those inputs needed by each command. Provide at least 4 GB of spare RAM and use a 4-thread CPU run as the initial benchmark. The estimate includes the labelled panel, several feature grids and validation results held in memory.

## Reproduce

The four validation origins are June 1 through September 1, 2026. Each issue is frozen at 00:00 IST, using the boundary value that covers the previous day's final interval. The forecasts cover the entire month with no within-month refresh.

```bash
export DATA_DIR=/path/to/approved/data
export ARTIFACT_DIR=/path/to/approved/private/artifacts
python -m forecasting.run --data-dir "$DATA_DIR" backtest --baseline-only
python -m forecasting.run --data-dir "$DATA_DIR" --threads 4 \
  backtest --output "$ARTIFACT_DIR/backtest.json"
python -m forecasting.run --data-dir "$DATA_DIR" \
  stress --output "$ARTIFACT_DIR/stress.json"
python -m forecasting.run --data-dir "$DATA_DIR" \
  calibrate --output "$ARTIFACT_DIR/calibration.json"
```

The seasonal-only command includes the reference baseline, published lag rules and deterministic profile variants. The second command adds pooled L1 residual models and fixed ensembles. Historical labels from November 2025 onward are sampled from only fully resolved months preceding each issue. Every training origin uses features constructed at its own cutoff. The feature space includes calendar, slot shape, trend, support, age, peers and exact lags. The fit uses raw-scale absolute error by weighing normalised residuals by their feeder scale and the inverse sampling fraction. `--backend lightgbm` invokes the same validation protocol when that dependency is installed.

## October forecast

```bash
python -m forecasting.run --data-dir "$DATA_DIR" \
  forecast --output "$ARTIFACT_DIR/TEAMID_S1_predictions.csv"

# Optional exact comparison with the original baseline
python -m forecasting.run --data-dir "$DATA_DIR" \
  forecast --model baseline --output "$ARTIFACT_DIR/BASELINE_S1_predictions.csv"
```

Replace TEAMID with the team ID. Use the team's final filename when responding to a committee request. The CSV path has been validated end to end. The CLI also accepts a `.parquet` path and uses PyArrow for the Parquet writer. October test keys are used only to gather the precomputed forecast. The export preserves exact original key order, checks for duplicate or out-of-window requests, and verifies all values and keys again before publishing the file atomically. The target and prediction are on the supplied scale. Keep any file private and submit via the organiser-approved channel only when requested.

## Rules and declarations

The rules require a working application with a trained model, a private code-only repository, a licence and dependency/AI disclosures, an original final deck, technical note and demo video. The runner supports a trained model mode via `forecast --model residual`. Its held-out scores should be reported if it is shown in a prototype. The default slot trend forecast won the stability comparison. See the [forecasting report](<Forecasting Performance Report.md>) for measured scores. 

Dependency licences: NumPy and SciPy BSD-3-Clause, scikit-learn BSD-3-Clause, threadpoolctl BSD-3-Clause, PyArrow Apache-2.0, LightGBM MIT, and Zstandard BSD-3-Clause or GPL-2.0. The bundled reader dynamically links the system Zstandard library. Record transitive libraries and their licences in the submission environment. AI use: OpenAI Codex was used to assist with source-code development, debugging, and technical documentation drafting.