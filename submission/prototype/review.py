"""Open an offline terminal view of the planning replay and trained comparison."""
import argparse
import json
from pathlib import Path

from .dashboard import LABELS, MONTHS, safe_payload


def render(snapshot, month, model):
    public = json.loads(safe_payload(snapshot))
    period = public["months"][month]
    if model not in period["scores"]:
        raise ValueError("This snapshot does not have a trained run for the requested month")
    metric = period["scores"]
    sample = period.get("sample")
    plan = period["peak"][model]
    lines = [
        "Feeder Reserve  |  Local planning review",
        f"Issue: {month}-01 00:00 IST  |  {metric[model]['n']:,} observed keys",
        f"Mode: {LABELS[model]}  |  WAPE {metric[model]['wape']:.2%}",
        f"Reference: 56-day baseline  |  WAPE {metric['baseline']['wape']:.2%}",
        f"Planning: {period['cohort']} pre-issue cohort meters; {period['days']} eligible days",
    ]
    if model == "trained":
        lines.append(f"Trained estimator fit: {public['fit_s']:.1f} s  |  Comparison only")
    if plan:
        lines.append(f"Evening energy MAE: {plan['window_mae']:,.1f} supplied units")
    if sample:
        i = 9
        lines.append(
            f"First eligible day, 18:00–20:00 total: "
            f"observed {sample['actual'][i]:,.1f}, forecast {sample['forecasts'][model][i]:,.1f}"
        )
    lines.append("Aggregate evidence only. Confirm units and scope before operational use.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--month", choices=MONTHS, default="2026-08")
    parser.add_argument("--model", choices=LABELS, default="selected")
    args = parser.parse_args()
    print(render(json.loads(args.snapshot.read_text()), args.month, args.model))
