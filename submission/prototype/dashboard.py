"""Render the reviewed aggregate planning application as a stand-alone local page."""
import argparse
import json
from pathlib import Path

MONTHS = ("2026-06", "2026-07", "2026-08", "2026-09")
LABELS = {"baseline": "56-day baseline", "selected": "Slot trend", "trained": "Trained residual"}
PALETTE = {"baseline": "#72849b", "selected": "#00796b", "actual": "#182b43", "trained": "#8b4c12"}


def safe_payload(snapshot):
    safe = {"months": {}}
    for month in MONTHS:
        entry = snapshot["months"][month]
        plan = entry["planning"]
        if plan["cohort"] < 50:
            raise ValueError("Insufficient aggregation")
        scores = {name: {key: values[key] for key in ("n", "wape")}
                  for name, values in entry["scores"].items() if name in LABELS}
        row = {"scores": scores, "cohort": int(plan["cohort"]), "days": int(plan["days"]),
               "peak": {name: {key: vals[key] for key in ("peak_mae", "peak_timing_minutes", "window_mae")
                               if key in vals} for name, vals in plan["peak"].items() if name in LABELS}}
        if "sample" in plan:
            sample = plan["sample"]
            def points(values):
                if len(values) != 12:
                    raise ValueError("Demo plots must use 12 aggregated two-hour blocks")
                return [round(float(value), 1) for value in values]
            row["sample"] = {"day": int(sample["day"]), "coverage": float(sample["coverage"]),
                             "actual": points(sample["actual"]),
                             "forecasts": {name: points(vals) for name, vals in sample["forecasts"].items()
                                           if name in LABELS}}
        safe["months"][month] = row
    run = snapshot.get("trained_run")
    if run:
        safe["fit_s"] = round(float(run["fit_s"]), 1)
    return json.dumps(safe, allow_nan=False).replace("<", "\\u003c")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = safe_payload(json.loads(args.snapshot.read_text()))
    template = Path(__file__).with_name("dashboard.html").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("/* AGGREGATE_PAYLOAD */{}", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
