"""Generate aggregate-only application inputs from the frozen forecasting runner."""
from datetime import date
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import tempfile

import numpy as np

from forecasting.evaluation import score
from forecasting.features import Snapshot
from forecasting.model import predict_day
from forecasting.panel import following_month, load_panel, slot
from forecasting.run import fit_models
from forecasting.seasonal import seasonal_predictions

MONTHS = tuple(date(2026, month, 1) for month in (6, 7, 8, 9))
DEMO_DATE = date(2026, 8, 1)
# Bound the demo to a fixed fleet cohort with strong data available before issue.
HISTORY_DAYS = 28
MIN_HISTORY = .995
OBSERVED_MIN = .98
BLOCK = 8
PEAK = slice(72, 88)


def paired_intervals(actual, forecasts):
    measured = np.isfinite(actual)
    denominator = np.nansum(np.abs(actual), axis=0, dtype="float64")
    totals = {name: np.abs(pred - actual).sum(axis=0, where=measured, dtype="float64")
              for name, pred in forecasts.items()}
    denominator = denominator.reshape(-1, 96).sum(axis=1)
    return denominator, {name: error.reshape(-1, 96).sum(axis=1)
                         for name, error in totals.items()}


def weekly_bootstrap(windows, draws=2000):
    """Paired circular seven-day blocks within each observed month."""
    rng = np.random.default_rng(2027)
    outcomes = []
    for den, old, new in windows:
        days = len(den)
        offsets = np.arange(7)
        bases = rng.integers(days, size=(draws, (days + 6) // 7))
        sampled = ((bases[..., None] + offsets) % days).reshape(draws, -1)[:, :days]
        outcomes.append(100 * (old[sampled] - new[sampled]).sum(axis=1) / den[sampled].sum(axis=1))
    interval = np.quantile(np.stack(outcomes).mean(axis=0), [.025, .975])
    return [round(float(value), 3) for value in interval]


def planning(actual, series, roster, month):
    """Aggregate same observed cells, with a fixed pre-issue roster."""
    days = actual.shape[1] // 96
    actual = actual[roster].reshape(-1, days, 96)
    observed = np.isfinite(actual)
    observed_by_day = observed.mean(axis=(0, 2))
    eligible = observed_by_day >= OBSERVED_MIN
    real = np.nansum(actual, axis=0, dtype="float64")
    forecasts = {
        name: np.sum(pred[roster].reshape(-1, days, 96), axis=0, where=observed, dtype="float64")
        for name, pred in series.items()
    }
    idx = int(np.argmax(eligible))
    daily = {}
    for name, pred in forecasts.items():
        signed = pred[:, PEAK].sum(axis=1) - real[:, PEAK].sum(axis=1)
        real_peak = real.max(axis=1)
        timing = np.abs(pred.argmax(axis=1) - real.argmax(axis=1)) * 15
        error = np.abs(pred.max(axis=1) - real_peak)
        daily[name] = {
            "peak_mae": round(float(error[eligible].mean()), 2),
            "peak_timing_minutes": round(float(timing[eligible].mean()), 2),
            "window_mae": round(float(np.abs(signed[eligible]).mean()), 2),
            "window_bias": round(float(signed[eligible].mean()), 2),
        } if eligible.any() else {}
    record = {"cohort": int(roster.sum()), "days": int(eligible.sum()), "period": month,
              "peak": daily}
    if eligible.any():
        record["sample"] = {
            "day": idx + 1, "coverage": round(float(observed_by_day[idx]), 4),
            "actual": real[idx].reshape(-1, BLOCK).sum(axis=1).round(1).tolist(),
            "forecasts": {name: pred[idx].reshape(-1, BLOCK).sum(axis=1).round(1).tolist()
                          for name, pred in forecasts.items()},
        }
    return record


def replay(panel, include_trained=True, threads=4):
    windows = []
    rows = {}
    for issue in MONTHS:
        print(f"Replaying {issue:%Y-%m} at a frozen cutoff", flush=True)
        start, stop = slot(issue), slot(following_month(issue))
        state = Snapshot.build(panel, start)
        selected = seasonal_predictions(panel, state, ("slot_trend",))["slot_trend"]
        weekdays = (start // 96 + np.arange((stop - start) // 96)) % 7
        forecasts = {
            name: profile[weekdays].transpose(1, 0, 2).reshape(len(panel.meters), -1)
            for name, profile in {"baseline": state.baseline, "selected": selected}.items()
        }
        if issue == DEMO_DATE and include_trained:
            models, fit_times, feature_s = fit_models(panel, issue, "hist", threads, ["residual"])
            elapsed = perf_counter()
            forecasts["trained"] = np.concatenate([
                predict_day(state, horizon, models)["residual"] for horizon in range(len(weekdays))
            ], axis=1)
            trained_run = {"algorithm": "Histogram gradient boosting", "fit_s": round(fit_times["residual"], 2),
                           "features_s": round(feature_s, 2), "inference_s": round(perf_counter() - elapsed, 2)}
        actual = panel.values[:, start + 1:stop + 1]
        mask = np.isfinite(actual)
        results = {name: score(actual[mask], pred[mask]) for name, pred in forecasts.items()}
        denom, errors = paired_intervals(actual, forecasts)
        windows.append((denom, errors["baseline"], errors["selected"]))
        month = issue.isoformat()[:7]
        roster = np.isfinite(panel.values[:, start - HISTORY_DAYS*96 + 1:start + 1]).mean(axis=1) >= MIN_HISTORY
        if roster.sum() < 50:
            raise ValueError(f"Too few group members to publish {month} aggregate")
        rows[month] = {"scores": results, "planning": planning(actual, forecasts, roster, month)}
    return {"months": rows, "trained_run": trained_run if include_trained else None,
            "weekly_bootstrap_pp": weekly_bootstrap(windows)}


def save_snapshot(result, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seasonal-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("Thread count must be positive")
    panel = load_panel(args.data_dir, date(2026, 10, 1))
    save_snapshot(replay(panel, not args.seasonal_only, args.threads), args.output)
    print("Reviewed aggregates ready", flush=True)


if __name__ == "__main__":
    main()
