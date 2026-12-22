# Feeder Reserve

Feeder Reserve forecasts recorded active import energy on Odisha's 11 kV feeders at 15-minute resolution. Its default slot trend adjustment runs at one monthly cutoff and improves over the 56-day seasonal profile in four chronological backtests. The local planning application runs the default forecast and a trained histogram-boosted residual comparator. The prototype shows aggregate outcomes and the committee interface exports exact requested keys.

## Install and run from the code-only release

Use Python 3.12 and a CPU Linux machine with system `libzstd.so.1`. Data are read from an approved external directory containing the original train, val, test and reference trees. Allow 4 GB of RAM for local reproduction. Use the documented optional PyArrow dependency if running on another Parquet encoding or generating Parquet output.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r submission/requirements.txt
export DATA_DIR=/approved/path/to/statement_1
export ARTIFACT_DIR=/approved/path/to/private-artifacts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python -m unittest forecasting.test_forecast -v
python -m submission.prototype.replay --data-dir "$DATA_DIR" --output "$ARTIFACT_DIR/replay.json"
python -m submission.prototype.dashboard --snapshot "$ARTIFACT_DIR/replay.json" --output "$ARTIFACT_DIR/feeder-reserve.html"
```

Open the generated HTML in a browser. On a terminal-only host use:

```bash
python -m submission.prototype.review --snapshot "$ARTIFACT_DIR/replay.json" --model selected
python -m submission.prototype.review --snapshot "$ARTIFACT_DIR/replay.json" --model trained
```

Use the June–September tabs to compare outcomes, and use **Trained model comparison** in August to inspect the trained candidate. The HTML has no network requests or meter records. It contains aggregates derived from the supplied data and should stay outside the code repository. Share only reviewed charts and video under the data-use terms.

Run `sh submission/reproduce.sh "$DATA_DIR" "$ARTIFACT_DIR"` for the validation and replay sequence. [Forecasting Performance Report](forecasting/Forecasting%20Performance%20Report.md) explains the diagnostic cohorts and candidate selection. Full forecasting commands are in [forecasting/README.md](forecasting/README.md).

## Committee request

```bash
python -m forecasting.run --data-dir "$DATA_DIR" \
  forecast --output "$ARTIFACT_DIR/TEAMID_S1_predictions.csv"
python -m submission.tools.verify_export --data-dir "$DATA_DIR" \
  --forecast "$ARTIFACT_DIR/TEAMID_S1_predictions.csv"
```

Use your registered team ID and the committee's requested format and response window. The expected verification is 3,771,493 unique, finite, nonnegative predictions with the original keys and the columns `METER_CODE,INTERVAL_END_TIME,pred_kwh_import`. Pass `--expected-rows 0` to `verify_export` if checking a different-sized hidden test set, and install `forecasting/requirements-arrow.txt` if the committee requests `.parquet`. The October WAPE is unavailable. The frozen 56-day baseline can still be run with `forecast --model baseline`. No grid-control or procurement write path is present.

## Dependencies and declarations

See [third-party and AI declarations](submission/DECLARATIONS.md). The code licence in the release restates the organisers' limited evaluation rights. The team lead should confirm ownership and approval of that notice before publishing the repository.
