"""Shorter-history variants tested against the original 56-day profile."""
import numpy as np

from .features import choose, median, profile, safe_history

SEASONAL_MODELS = ("short_blend", "slot_trend", "multiscale")


def seasonal_predictions(panel, state, names=SEASONAL_MODELS):
    """Build week-slot matrices once per origin using historical observations."""
    history, days = safe_history(panel, state.cutoff, 56)
    baseline = state.baseline
    prototypes = {}

    def short_profile(days_to_use):
        return profile(history[:, -days_to_use:], days[-days_to_use:],
                       panel.groups, panel.divisions)[0]

    if "short_blend" in names:
        prototypes["short_blend"] = .65 * short_profile(14) + .35 * baseline
    if "multiscale" in names:
        prototypes["multiscale"] = (
            .50 * short_profile(21) + .20 * short_profile(42) + .30 * baseline
        )
    if "slot_trend" in names:
        recent = history[:, -14:]
        older = history[:, :-14]
        if older.shape[1]:
            ratio = median(recent, axis=1) / np.maximum(.03, median(older, axis=1))
            ratio = choose(np.clip(ratio, .55, 1.65), 1.0)
            ratio = np.where(np.isfinite(recent).mean(axis=1) > .4, ratio, 1.0)
            prototypes["slot_trend"] = baseline * (1 + .55 * (ratio - 1))
        else:
            prototypes["slot_trend"] = baseline
    return prototypes
