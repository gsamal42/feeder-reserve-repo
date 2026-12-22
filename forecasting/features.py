"""Point-in-time, direct month-ahead features."""
from dataclasses import dataclass
import warnings

import numpy as np

SLOTS = 96


def nanreduce(function, values, axis):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(empty|All-NaN|Degrees of freedom).*")
        return function(values, axis=axis)


def median(values, axis):
    return nanreduce(np.nanmedian, values, axis)


def grouped_medians(values, group):
    result = np.full_like(values, np.nan)
    for index in np.unique(group):
        selected = group == index
        result[selected] = median(values[selected], axis=0)
    return result


def choose(primary, secondary):
    return np.where(np.isfinite(primary), primary, secondary)


def profile(history, indices, groups, divisions):
    """Documented 56-day baseline and weekday availability."""
    typical = median(history, axis=1)
    fallback = choose(typical, grouped_medians(typical, groups))
    fallback = choose(fallback, grouped_medians(typical, divisions))
    fallback = choose(fallback, median(typical, axis=0))
    fallback = np.nan_to_num(fallback, nan=0.0)
    counts, profiles = [], []
    for weekday in range(7):
        selected = history[:, indices % 7 == weekday]
        count = np.isfinite(selected).sum(axis=1)
        counts.append(count)
        profiles.append(np.where(count >= 2, median(selected, axis=1), fallback))
    return np.stack(profiles), np.stack(counts)


def safe_history(panel, cutoff, days):
    # The earliest interval end is one slot after the inclusive left calendar edge.
    # The boundary at cutoff ends the previous day and is safe at issue.
    day_indices = np.arange(max(0, cutoff // SLOTS - days), cutoff // SLOTS)
    timetable = day_indices[:, None] * SLOTS + np.arange(1, SLOTS + 1)
    return panel.values[:, timetable], day_indices


def causal_lookup(values, cutoff, times, lag):
    source = times - lag * SLOTS
    valid = (source >= 0) & (source <= cutoff)
    return np.where(valid, values[:, np.clip(source, 0, cutoff)], np.nan)


@dataclass
class Snapshot:
    panel: object
    cutoff: int
    baseline: np.ndarray
    counts: np.ndarray
    level: np.ndarray
    horizon_scale: np.ndarray
    slot_stats: tuple
    daily_stats: tuple
    availability: np.ndarray
    age: np.ndarray
    peer_scale: np.ndarray
    peer_profiles: np.ndarray

    @classmethod
    def build(cls, panel, cutoff):
        history, days = safe_history(panel, cutoff, 84)
        if not len(days):
            raise ValueError("An issue needs at least one past calendar day")
        recent56 = history[:, -56:]
        baseline, counts = profile(recent56, days[-56:], panel.groups, panel.divisions)
        with np.errstate(invalid="ignore"):
            level = np.clip(baseline.mean(axis=(0, 2)), 0.03, None)
        coverage = np.isfinite(recent56).mean(axis=(1, 2))
        daily = median(history, axis=2)
        available = np.isfinite(history).any(axis=2)
        last_day = np.where(available, days[None, :], -10000).max(axis=1)
        age = np.minimum(300, cutoff // SLOTS - last_day - 1)
        windows = (7, 14, 28, 56, 84)
        slot_stats = tuple(median(history[:, -n:], axis=1) for n in windows)
        daily_stats = tuple(median(daily[:, -n:], axis=1) for n in windows)
        recent_profile = choose(slot_stats[1], slot_stats[2])
        profile_scale = median(recent56, axis=(1, 2))
        recent_scale = median(history[:, -14:], axis=(1, 2))
        ratio = np.clip(recent_scale / np.maximum(profile_scale, 0.05), 0.55, 1.65)
        peer_scale = grouped_medians(ratio, panel.divisions)
        return cls(panel, cutoff, baseline, counts, level, recent_profile, slot_stats,
                   daily_stats, coverage, age, peer_scale,
                   np.stack([grouped_medians(day, panel.groups) for day in baseline]))

    def day(self, day_number, with_features=True):
        x = self.cutoff // SLOTS + day_number
        day_times = x * SLOTS + np.arange(1, SLOTS + 1)
        anchor = self.baseline[x % 7]
        if not with_features:
            return anchor
        level = self.level[:, None]
        lags = [causal_lookup(self.panel.values, self.cutoff, day_times, lag)
                for lag in (7, 14, 21, 28, 35, 56)]
        recent = self.horizon_scale
        # Retain established weekday shape while allowing a recent per-slot level shift.
        recent_ratio = np.clip(recent / np.maximum(self.slot_stats[3], 0.03), .55, 1.65)
        recent_ratio = choose(recent_ratio, 1.0)
        recent_weights = np.clip(self.availability[:, None] * (1 - self.age[:, None] / 21), 0, 1)
        adaptive = anchor * (1 + .65 * recent_weights * (recent_ratio - 1))
        quarter = np.arange(SLOTS)
        near_lags = np.stack(lags)
        lag_median = median(near_lags, axis=0)
        lag_spread = nanreduce(np.nanstd, near_lags, axis=0)
        peer_season = self.peer_profiles[x % 7]
        features = np.broadcast_arrays(
            anchor / level, adaptive / level, np.log(level),
            quarter / SLOTS, np.sin(2 * np.pi * quarter / SLOTS),
            np.cos(2 * np.pi * quarter / SLOTS), (x + 2) % 7,
            (x + 2) % 7 >= 5, day_number, self.counts[x % 7] / 8,
            self.availability[:, None], self.age[:, None], self.peer_scale[:, None],
            peer_season / level, lag_median / level, lag_spread / level,
            *(lag / level for lag in lags),
            *(stat / level for stat in self.slot_stats),
            *(stat[:, None] / level for stat in self.daily_stats),
        )
        return anchor, adaptive, np.stack(features, axis=-1).astype("float32", copy=False)


FEATURES = ("anchor", "adaptive", "log_scale", "slot", "slot_sin", "slot_cos",
            "weekday", "weekend", "horizon", "weekday_support", "coverage56",
            "age", "division_trend", "substation_profile", "lag_median", "lag_std",
            *(f"lag{lag}" for lag in (7, 14, 21, 28, 35, 56)),
            *(f"slot_median{n}" for n in (7, 14, 28, 56, 84)),
            *(f"daily_median{n}" for n in (7, 14, 28, 56, 84)))
