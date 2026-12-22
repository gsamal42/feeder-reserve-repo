"""Independently validate an existing committee CSV without rewriting it."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from forecasting.panel import KEYS, PREDICTION, read


def verify_export(data_dir, forecast, expected_rows=3_771_493):
    start = time.perf_counter()
    test = read(data_dir / "test/feeder_load_survey/2026-10.parquet", KEYS)
    times, indices = np.unique(test[KEYS[1]], return_inverse=True)
    stamps = [value.replace("T", " ") for value in np.datetime_as_string(times, unit="s")]
    _, meters = np.unique(test[KEYS[0]], return_inverse=True)
    key_index = meters * len(times) + indices
    count = len(key_index)
    if (expected_rows is not None and count != expected_rows) or np.unique(key_index).size != count:
        raise ValueError("Unexpected October test key count or duplicate input keys")
    with forecast.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != [*KEYS, PREDICTION]:
            raise ValueError("Invalid forecast header")
        read_count = 0
        for read_count, row in enumerate(rows, start=1):
            index = read_count - 1
            correct = (len(row) == 3 and index < count and row[0] == test[KEYS[0]][index]
                       and row[1] == stamps[indices[index]])
            if not correct:
                raise ValueError(f"Key/shape mismatch at data row {read_count}")
            value = float(row[2])
            if value < 0 or not np.isfinite(value):
                raise ValueError(f"Invalid prediction at data row {read_count}")
        if read_count != count:
            raise ValueError("Missing prediction rows")
    with forecast.open("rb") as stream:
        digest = sha256()
        for page in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(page)
    return {"rows": count, "unique_keys": count, "bytes": forecast.stat().st_size,
            "sha256": digest.hexdigest(), "verify_s": round(time.perf_counter() - start, 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=3_771_493,
                        help="Expected test key count (pass 0 to skip fixed-count check).")
    args = parser.parse_args()
    expected = None if args.expected_rows == 0 else args.expected_rows
    print(json.dumps(verify_export(args.data_dir, args.forecast, expected_rows=expected), indent=2))
