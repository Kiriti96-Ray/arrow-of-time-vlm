#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-python}
"$py" experiment.py train --objective label-pair --start 1024 --count 128 --epochs 2 --out runs/raw_pair_train
for setting in raw_pair original bf16_track; do
    case "$setting" in
        raw_pair) opts=(--adapter runs/raw_pair_train/adapter);;
        original) opts=(--adapter "${V1_ADAPTER:-Kiriti-Ray/arrow-of-time-vlm}");;
        bf16_track) opts=(--precision bf16 --track);;
    esac
    "$py" experiment.py eval --start 30000 --count 128 "${opts[@]}" --out "runs/fresh_$setting"
done
