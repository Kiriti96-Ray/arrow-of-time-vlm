#!/usr/bin/env bash
set -eu
python_bin=${PYTHON_BIN:-python}
export PYTORCH_ENABLE_MPS_FALLBACK=1
run() {
    target=$1
    shift
    "$python_bin" experiment.py "$@" --out "runs/$target"
}
run teacher eval --precision bf16 --start 0 --count 64
run bf16 eval --precision bf16 --start 10000 --count 64
run nf4 eval --precision nf4 --start 10000 --count 64
run paired train --start 0 --count 64 --objective paired --teacher runs/teacher/scores.json
run tuned eval --adapter runs/paired/adapter --start 10000 --count 64
run ce train --start 0 --count 64 --objective ce
run ce_eval eval --adapter runs/ce/adapter --start 10000 --count 64
run static eval --adapter runs/paired/adapter --first-frame --start 10000 --count 64
