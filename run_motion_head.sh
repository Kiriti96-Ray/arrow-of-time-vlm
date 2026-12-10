#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-python}
adapter=runs/track_train/adapter
"$py" experiment.py eval --track --adapter "$adapter" --start 1024 --count 128 --out runs/head_fit
"$py" motion_head.py runs/head_fit/scores.json "$adapter/motion_head.json"
for setting in fused fused_static; do
    opts=(--track --adapter "$adapter" --motion-head "$adapter")
    if [[ $setting = fused_static ]]; then opts+=(--first-frame); fi
    "$py" experiment.py eval "${opts[@]}" --start 30000 --count 128 --out "runs/fresh_$setting"
done
