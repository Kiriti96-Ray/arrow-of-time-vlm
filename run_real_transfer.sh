#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-python}
archive=${1:?Supply the DAVIS-2017-trainval-480p.zip archive}
adapter=runs/track_train/adapter
for setting in original track_lora fused; do
    case "$setting" in
        original) opts=(--adapter "${V1_ADAPTER:-Kiriti-Ray/arrow-of-time-vlm}");;
        track_lora) opts=(--adapter "$adapter" --track);;
        fused) opts=(--adapter "$adapter" --track --motion-head "$adapter");;
    esac
    "$py" real_transfer.py "$archive" "${opts[@]}" --out "runs/real_$setting.json"
done
