#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    printf '%s\n' 'Usage: sh submission/reproduce.sh /approved/data /approved/private-output' >&2
    exit 2
fi
data_dir=$1
artifact_dir=$2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p "$artifact_dir"
python -m unittest forecasting.test_forecast submission.prototype.test_dashboard -v
python -m forecasting.run --data-dir "$data_dir" --threads 4 backtest --output "$artifact_dir/backtest.json"
python -m forecasting.run --data-dir "$data_dir" stress --output "$artifact_dir/stress.json"
python -m submission.prototype.replay --data-dir "$data_dir" --output "$artifact_dir/replay.json"
python -m submission.prototype.dashboard --snapshot "$artifact_dir/replay.json" --output "$artifact_dir/feeder-reserve.html"

python -m forecasting.run --data-dir "$data_dir" forecast     --output "$artifact_dir/REFERENCE_S1_predictions.csv"
python -m submission.tools.verify_export --data-dir "$data_dir"     --forecast "$artifact_dir/REFERENCE_S1_predictions.csv"
