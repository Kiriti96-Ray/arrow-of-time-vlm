#!/usr/bin/env bash
set -eu
python_bin=${PYTHON_BIN:-python}
export PYTORCH_ENABLE_MPS_FALLBACK=1
for condition in nf4_pointwise bf16_ce bf16_paired; do
    precision=${condition%_*}
    objective=${condition#*_}
    "$python_bin" experiment.py train --start 0 --count 64 --precision "$precision" --objective "$objective" --teacher runs/teacher/scores.json --out "runs/$condition"
    "$python_bin" experiment.py eval --start 10000 --count 64 --precision "$precision" --adapter "runs/$condition/adapter" --out "runs/${condition}_eval"
done
