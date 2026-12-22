"""Read statement 1 data and preserve the supplied interval keys."""
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

EPOCH = np.datetime64("2025-10-01T00:00", "us")
STEP = 15 * 60 * 1_000_000
KEYS = ("METER_CODE", "INTERVAL_END_TIME")
LABEL = "Int-kWh-I"
PREDICTION = "pred_kwh_import"


def slot(day: date) -> int:
    return (day - date(2025, 10, 1)).days * 96


def following_month(day: date) -> date:
    return date(day.year + (day.month == 12), day.month % 12 + 1, 1)


def time_indices(times):
    offsets = np.asarray(times).astype("datetime64[us]").astype("int64") - EPOCH.astype("int64")
    if np.any(offsets % STEP):
        raise ValueError("Unaligned 15-minute timestamp")
    return offsets // STEP


def read(path, columns):
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        if error.name != "pyarrow":
            raise
        from .local_parquet import read as read_local

        return read_local(path, columns)

    table = pq.read_table(path, columns=list(columns))
    return {name: table[name].to_numpy(zero_copy_only=False) for name in columns}


@dataclass
class Panel:
    meters: np.ndarray
    groups: np.ndarray
    divisions: np.ndarray
    values: np.ndarray

    def meter_indices(self, codes):
        codes = np.asarray(codes, dtype=str)
        indices = np.searchsorted(self.meters, codes)
        if np.any(indices >= len(self.meters)) or np.any(self.meters[indices] != codes):
            raise ValueError("Survey keys contain a meter absent from the master")
        return indices


def load_panel(root: Path, labels_through: date):
    """Read labelled partitions before labels_through, excluding any later rows."""
    fields = (*KEYS[:1], "circle", "division", "substation")
    master = read(root / "reference" / "feeder_master.parquet", fields)
    codes = np.asarray(master[KEYS[0]], dtype=str)
    order = np.argsort(codes)
    meters = codes[order]
    if len(meters) == 0 or len(np.unique(meters)) != len(meters):
        raise ValueError("Master must have unique meter keys")
    hierarchy = list(zip(*(master[field][order] for field in fields[1:])))
    _, groups = np.unique(hierarchy, axis=0, return_inverse=True)
    _, divisions = np.unique([path[:2] for path in hierarchy], axis=0, return_inverse=True)
    panel = Panel(meters, groups, divisions,
                  np.full((len(meters), slot(labels_through) + 1), np.nan, dtype="float32"))
    files = sorted(path for split in ("train", "val")
                   for path in (root / split / "feeder_load_survey").glob("*.parquet")
                   if path.stem < str(labels_through)[:7])
    if not files:
        raise ValueError("No labelled Parquet files found")
    for path in files:
        data = read(path, (*KEYS, LABEL))
        meter = panel.meter_indices(data[KEYS[0]])
        time = time_indices(data[KEYS[1]])
        if np.any(time < 0) or np.any(time > slot(labels_through)):
            raise ValueError(f"Unexpected time range in {path.name}")
        target = np.asarray(data[LABEL], dtype="float32")
        if np.any(~np.isfinite(target)) or np.any(target < 0):
            raise ValueError(f"Invalid target in {path.name}")
        flat = meter * panel.values.shape[1] + time
        if np.unique(flat).size != flat.size or np.any(np.isfinite(panel.values[meter, time])):
            raise ValueError(f"Duplicate labelled keys in {path.name}")
        panel.values[meter, time] = target
    return panel
