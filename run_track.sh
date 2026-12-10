#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-python}
run() {
    name=$1
    shift
    "$py" experiment.py "$@" --out "runs/$name"
}
run track_train train --track --objective label-pair --start 1024 --count 128 --epochs 2
run fresh_raw eval --start 30000 --count 128
for setting in track_only adapted adapted_static; do
    opts=()
    case "$setting" in
        track_only) opts=(--track);;
        adapted) opts=(--track --adapter runs/track_train/adapter);;
        adapted_static) opts=(--track --first-frame --adapter runs/track_train/adapter);;
    esac
    run "fresh_$setting" eval --start 30000 --count 128 "${opts[@]}"
done
