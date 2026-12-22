"""Fit pooled residual models on earlier, fully resolved month origins."""
from dataclasses import dataclass
from datetime import date
import time

import numpy as np

from .features import FEATURES, Snapshot
from .panel import following_month, slot

FIRST_TRAIN_ORIGIN = date(2025, 11, 1)
BLIND_MONTHS = (date(2026, 8, 1), date(2026, 9, 1))
WARMUP_EVAL = (date(2026, 6, 1), date(2026, 7, 1))
FEATURE_SETS = {
    "all": np.arange(len(FEATURES)),
    "compact": np.array([i for i, name in enumerate(FEATURES)
                         if name not in {"slot_sin", "slot_cos", "weekend", "lag_std",
                                         "lag7", "lag14", "lag21", "lag28", "lag35", "lag56",
                                         "slot_median7", "slot_median28", "slot_median84",
                                         "daily_median7", "daily_median28", "daily_median84"}]),
}


@dataclass(frozen=True)
class Recipe:
    backend: str
    features: str = "all"
    iterations: int = 100
    leaves: int = 31
    rate: float = 0.075
    threads: int = 4


def training_month(panel, origin, per_day):
    begin = slot(origin)
    end = slot(following_month(origin))
    state = Snapshot.build(panel, begin)
    rng = np.random.default_rng(begin + 2027)
    matrices, residuals, weights = [], [], []
    for horizon in range((end - begin) // 96):
        first = begin + horizon * 96 + 1
        actual = panel.values[:, first:first + 96]
        eligible = np.flatnonzero(np.isfinite(actual))
        if not len(eligible):
            continue
        sample = rng.choice(eligible, min(per_day, eligible.size), replace=False)
        meter, _ = np.unravel_index(sample, actual.shape)
        anchor, _, x = state.day(horizon)
        scale = state.level[meter]
        matrices.append(x.reshape(-1, x.shape[-1])[sample])
        residuals.append((actual.ravel()[sample] - anchor.ravel()[sample]) / scale)
        weights.append(scale * (eligible.size / sample.size))
    if not matrices:
        raise ValueError(f"No eligible training targets in {origin:%Y-%m}")
    return np.concatenate(matrices), np.concatenate(residuals), np.concatenate(weights)


def train_data(panel, issue, per_day=1400, cache=None):
    """Each origin contributes only after all of its target slots have resolved."""
    cache = {} if cache is None else cache
    origin = FIRST_TRAIN_ORIGIN
    months = []
    while following_month(origin) <= issue:
        if origin not in cache:
            cache[origin] = training_month(panel, origin, per_day)
        months.append(cache[origin])
        origin = following_month(origin)
    if not months:
        raise ValueError("No past training origins with resolved labels")
    return tuple(np.concatenate(parts) for parts in zip(*months))


def fit(data, recipe):
    x, y, w = data
    selected = FEATURE_SETS[recipe.features]
    start = time.perf_counter()
    if recipe.backend == "lightgbm":
        import lightgbm as lgb
        estimator = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=recipe.iterations,
            num_leaves=recipe.leaves, learning_rate=recipe.rate, min_child_samples=120,
            deterministic=True, force_col_wise=True, n_jobs=recipe.threads,
            random_state=2027, verbosity=-1,
        )
    elif recipe.backend == "hist":
        from sklearn.ensemble import HistGradientBoostingRegressor
        estimator = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=recipe.iterations, max_leaf_nodes=recipe.leaves,
            learning_rate=recipe.rate, min_samples_leaf=120, early_stopping=False,
            random_state=2027,
        )
    else:
        raise ValueError(f"Unknown backend {recipe.backend}")
    # Equalise the learning and benchmarking thread caps across environments.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=recipe.threads):
        estimator.fit(x[:, selected], y, sample_weight=w)
    return estimator, selected, time.perf_counter() - start


def predict_day(state, horizon, models):
    anchor, adaptive, x = state.day(horizon)
    flat = x.reshape(-1, x.shape[-1])
    predictions = {"baseline": anchor, "adaptive": adaptive}
    from threadpoolctl import threadpool_limits

    for name, (estimator, selected, recipe) in models.items():
        with threadpool_limits(limits=recipe.threads):
            residual = estimator.predict(flat[:, selected]).reshape(anchor.shape)
        predictions[name] = np.maximum(0, anchor + state.level[:, None] * residual)
    return predictions
