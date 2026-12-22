"""Chronological validation and challenge prediction export."""
import argparse
from datetime import date
import importlib.util
import json
from pathlib import Path
import re
import time

import numpy as np

from .evaluation import score, segment_scores
from .features import Snapshot, causal_lookup
from .model import BLIND_MONTHS, WARMUP_EVAL, Recipe, fit, predict_day, train_data
from .panel import KEYS, PREDICTION, following_month, load_panel, read, slot, time_indices
from .seasonal import SEASONAL_MODELS, seasonal_predictions

# June and July are the development windows. August and September are confirmation.
WINDOWS = (*WARMUP_EVAL, *BLIND_MONTHS)
ENSEMBLE = {"blend50": (0.5, "residual"), "blend75": (0.75, "residual")}
RECIPES = {"residual": ("all", 100, 31), "compact": ("compact", 85, 15)}


def recipe_for(name, backend, threads):
    features, iterations, leaves = RECIPES[name]
    return Recipe(backend, features, iterations, leaves, threads=threads)


def aggregate_segments(y, pred, meters, steps, state, ramp=None):
    err = np.abs(pred.astype("float64") - y)
    meter_errors = np.bincount(meters, weights=err, minlength=len(state.level))
    total_error = err.sum()
    lo, hi, tail = np.quantile(y, (.25, .75, .95))
    day_of_week = (state.cutoff // 96 + steps // 96 + 2) % 7
    masks = {
        "weekend": day_of_week >= 5, "weekday": day_of_week < 5,
        "peak_18_to_22": (steps % 96 >= 72) & (steps % 96 < 88),
        "upper_quartile_actual": y >= hi, "top_5pct_actual": y >= tail,
        "lower_quartile_actual": y <= lo, "zero_actual": y == 0,
        "first_week": steps < 7 * 96, "last_week_plus": steps >= 21 * 96,
        "history_coverage_under_half": state.availability[meters] < .5,
        "stale_over_7_days": state.age[meters] > 7,
    }
    if ramp is not None:
        masks.update({"ramp_ge_0p5": ramp >= .5, "ramp_lt_0p5": ramp < .5})
    results = segment_scores(y, pred, masks)
    results["top_10_meter_error_share"] = (
        float(np.sort(meter_errors)[-10:].sum() / total_error) if total_error else 0.0
    )
    return results


def fit_models(panel, issue, backend, threads, names, cache=None):
    if not names:
        return {}, {}, 0.0
    begin = time.perf_counter()
    data = train_data(panel, issue, cache=cache)
    elapsed = time.perf_counter() - begin
    models = {}
    training = {}
    for name in names:
        recipe = recipe_for(name, backend, threads)
        estimator, indices, seconds = fit(data, recipe)
        models[name] = (estimator, indices, recipe)
        training[name] = seconds
        print(f"{issue} {name} trained on {len(data[1]):,} sampled rows in {seconds:.1f}s", flush=True)
    return models, training, elapsed


def add_ensembles(preds):
    for name, (weight, source) in ENSEMBLE.items():
        if source in preds:
            preds[name] = (1 - weight) * preds["baseline"] + weight * preds[source]


def backtest(panel, backend="hist", threads=4, months=WINDOWS, names=("residual", "compact")):
    output = {}
    training_cache = {}
    for issue in months:
        print(f"{issue} preparing frozen forecast", flush=True)
        begin, end = slot(issue), slot(following_month(issue))
        models, training, feature_seconds = fit_models(panel, issue, backend, threads, names, training_cache)
        start = time.perf_counter()
        state = Snapshot.build(panel, begin)
        seasonal = seasonal_predictions(panel, state)
        actual_matrix = panel.values[:, begin + 1:end + 1]
        forecasts = {}
        for horizon in range((end - begin) // 96):
            preds = predict_day(state, horizon, models)
            add_ensembles(preds)
            weekday = (begin // 96 + horizon) % 7
            preds.update({name: profile[weekday] for name, profile in seasonal.items()})
            times = begin + horizon * 96 + np.arange(1, 97)
            for lag in (7, 28):
                previous = causal_lookup(panel.values, begin, times, lag)
                preds[f"lag{lag}"] = np.where(np.isfinite(previous), previous, preds["baseline"])
            for name, prediction in preds.items():
                forecasts.setdefault(name, []).append(prediction)
        seconds = time.perf_counter() - start
        meter, step = np.where(np.isfinite(actual_matrix))
        actual = actual_matrix[meter, step]
        results = {
            "train_feature_seconds": feature_seconds, "fit_seconds": training,
            "inference_all_seconds": seconds, "models": {},
        }
        previous = actual_matrix[meter, np.maximum(step - 1, 0)]
        ramp = np.where(step > 0, np.abs(actual - previous), np.nan)
        for name, days in forecasts.items():
            pred = np.concatenate(days, axis=1)[meter, step]
            results["models"][name] = score(actual, pred)
            results["models"][name]["segments"] = aggregate_segments(actual, pred, meter, step, state, ramp)
        print(issue, {k: round(100 * v["wape"], 3) for k, v in results["models"].items()}, flush=True)
        output[issue.isoformat()[:7]] = results
    return output


def trend_calibration(panel):
    """Test a prior-window WAPE fit without changing the production policy."""
    weights = np.arange(7) * .25
    prior_scores = []
    result = {}
    for month in range(2, 10):
        issue = date(2026, month, 1)
        begin, end = slot(issue), slot(following_month(issue))
        state = Snapshot.build(panel, begin)
        trend = seasonal_predictions(panel, state, ("slot_trend",))["slot_trend"]
        actual = panel.values[:, begin + 1:end + 1]
        meters, steps = np.where(np.isfinite(actual))
        index = ((begin // 96 + steps // 96) % 7, meters, steps % 96)
        base = state.baseline[index]
        adjustment = trend[index] - base
        selected = int(np.argmin(np.mean(prior_scores, axis=0))) if prior_scores else 4
        scores = [score(actual[meters, steps], np.maximum(0, base + w * adjustment))["wape"]
                  for w in weights]
        prior_scores.append(scores)
        result[issue.isoformat()[:7]] = {
            "grid": weights.tolist(), "wape": scores,
            "selected_weight": float(weights[selected]), "selected_wape": scores[selected],
        }
    return result


def gap_stress(panel, months=BLIND_MONTHS):
    """Keep realized label keys fixed while withholding a week of group history."""
    from dataclasses import replace

    groups = np.unique(panel.groups)
    rng = np.random.default_rng(2027)
    affected = np.isin(panel.groups, rng.choice(groups, len(groups) // 4, replace=False))
    result = {}
    for issue in months:
        begin, end = slot(issue), slot(following_month(issue))
        altered = panel.values[:, :begin + 1].copy()
        altered[affected, begin - 7 * 96 + 1:begin + 1] = np.nan
        masked = replace(panel, values=altered)
        state = Snapshot.build(masked, begin)
        trends = seasonal_predictions(masked, state, ("slot_trend",))
        actual_matrix = panel.values[:, begin + 1:end + 1]
        meter, step = np.where(np.isfinite(actual_matrix))
        key = ((begin // 96 + step // 96) % 7, meter, step % 96)
        actual = actual_matrix[meter, step]
        mask = affected[meter]
        window = {}
        for name, profile in {"baseline": state.baseline, **trends}.items():
            predicted = profile[key]
            window[name] = {"all": score(actual, predicted),
                            "affected": score(actual[mask], predicted[mask])}
        result[issue.isoformat()[:7]] = window
    return result


def full_month(panel, issue, selection, backend, threads):
    recipe_name = ENSEMBLE[selection][1] if selection in ENSEMBLE else selection
    names = [recipe_name] if recipe_name in RECIPES else []
    models, _, _ = fit_models(panel, issue, backend, threads, names)
    state = Snapshot.build(panel, slot(issue))
    ndays = (following_month(issue) - issue).days
    if selection == "baseline" or selection in SEASONAL_MODELS:
        profile = (state.baseline if selection == "baseline"
                   else seasonal_predictions(panel, state, (selection,))[selection])
        return np.concatenate([profile[(state.cutoff // 96 + d) % 7]
                               for d in range(ndays)], axis=1)
    days = []
    for horizon in range(ndays):
        preds = predict_day(state, horizon, models)
        add_ensembles(preds)
        days.append(preds[selection])
    return np.concatenate(days, axis=1)


def gather(panel, issue, forecast, test):
    """Preserve the exact original key values and order from the request."""
    meter = panel.meter_indices(test[KEYS[0]])
    interval = time_indices(test[KEYS[1]]) - slot(issue) - 1
    if len(interval) == 0 or np.any(interval < 0) or np.any(interval >= forecast.shape[1]):
        raise ValueError("Requested test keys fall outside the forecast window")
    flat = meter * forecast.shape[1] + interval
    if np.unique(flat).size != flat.size:
        raise ValueError("Duplicate requested test keys")
    answers = forecast[meter, interval]
    if not np.isfinite(answers).all() or np.any(answers < 0):
        raise ValueError("Invalid predictions")
    return answers


def write_prediction_file(path, test, answers):
    """Publish atomically after validating a round-trip read."""
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".staging-", delete=False) as staged:
        temp = Path(staged.name)
    try:
        if path.suffix == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            columns = {**test, PREDICTION: answers}
            pq.write_table(pa.table(columns), temp, compression="zstd")
            check = pq.read_table(temp)
            if check.column_names != list(columns) or check.num_rows != len(answers):
                raise ValueError("Prediction Parquet schema or row count mismatch")
            for name, expected in columns.items():
                if not np.array_equal(check[name].to_numpy(zero_copy_only=False), expected):
                    raise ValueError(f"Prediction Parquet round-trip mismatch in {name}")
        else:
            import csv

            stamps, time_ids = np.unique(test[KEYS[1]], return_inverse=True)
            times = [str(stamp).replace("T", " ") for stamp in
                     np.datetime_as_string(stamps, unit="s")]
            with temp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow((*KEYS, PREDICTION))
                writer.writerows((meter, times[index], answer)
                                 for meter, index, answer in zip(test[KEYS[0]], time_ids, answers))
            with temp.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                if next(reader) != [*KEYS, PREDICTION]:
                    raise ValueError("Prediction CSV header mismatch")
                count = 0
                for count, row in enumerate(reader, start=1):
                    i = count - 1
                    if (row[0] != test[KEYS[0]][i] or row[1] != times[time_ids[i]]
                            or np.float32(row[2]) != answers[i]):
                        raise ValueError("Prediction CSV round-trip mismatch")
                if count != len(answers):
                    raise ValueError("Prediction CSV count mismatch")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


DEFAULT_MODEL = "slot_trend"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("hist", "lightgbm"), default="hist")
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("backtest")
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--baseline-only", action="store_true")
    stress = commands.add_parser("stress")
    stress.add_argument("--output", type=Path)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--output", type=Path)
    forecast = commands.add_parser("forecast")
    forecast.add_argument("--model", choices=("baseline", "adaptive", *SEASONAL_MODELS, *RECIPES, *ENSEMBLE),
                          default=DEFAULT_MODEL)
    forecast.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.threads < 1:
        parser.error("--threads must be positive")
    if options.backend == "lightgbm" and importlib.util.find_spec("lightgbm") is None:
        parser.error("LightGBM is unavailable. Install the optional pinned backend or use --backend hist.")
    issue = date(2026, 10, 1)
    started = time.perf_counter()
    panel = load_panel(options.data_dir, issue)
    print(f"Loaded labelled panel in {time.perf_counter() - started:.1f}s", flush=True)
    if options.command in ("backtest", "stress", "calibrate"):
        if options.command == "backtest":
            names = () if options.baseline_only else ("residual", "compact")
            metrics = backtest(panel, options.backend, options.threads, names=names)
        else:
            metrics = gap_stress(panel) if options.command == "stress" else trend_calibration(panel)
            print(json.dumps(metrics, indent=2))
        if options.output:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            options.output.write_text(json.dumps(metrics, indent=2) + "\n")
    else:
        if not re.fullmatch(r"[A-Za-z0-9_-]+_S1_predictions\.(parquet|csv)", options.output.name):
            parser.error("Use <TeamID>_S1_predictions.parquet or <TeamID>_S1_predictions.csv")
        workspace = Path(__file__).resolve().parent.parent
        if options.output.resolve().is_relative_to(workspace):
            parser.error("Place private predictions outside the code workspace")
        start = time.perf_counter()
        pred = full_month(panel, issue, options.model, options.backend, options.threads)
        test = read(options.data_dir / "test/feeder_load_survey/2026-10.parquet", KEYS)
        answers = gather(panel, issue, pred, test)
        write_prediction_file(options.output, test, answers)
        print(f"Verified {len(answers):,} exact, finite prediction rows in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
