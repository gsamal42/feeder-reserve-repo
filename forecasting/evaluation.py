"""Aggregate WAPE and error attribution on the same observed keys."""
import numpy as np


def score(actual, forecast):
    actual, forecast = np.asarray(actual, dtype="float64"), np.asarray(forecast, dtype="float64")
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("Metrics require nonempty, finite, matched targets and predictions")
    error = forecast - actual
    denominator = np.abs(actual).sum()
    return {
        "n": len(actual),
        "wape": float(np.abs(error).sum() / denominator) if denominator else None,
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "bias": float(error.sum() / denominator) if denominator else None,
    }


def segment_scores(actual, forecast, segments):
    total = np.abs(forecast - actual).sum(dtype="float64")
    result = {}
    for name, mask in segments.items():
        if mask.any():
            result[name] = score(actual[mask], forecast[mask])
            error = np.abs(forecast[mask] - actual[mask]).sum(dtype="float64")
            result[name]["error_share"] = float(error / total) if total else 0.0
    return result
