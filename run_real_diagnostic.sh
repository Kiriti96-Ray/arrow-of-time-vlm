#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-python}
out=runs/real_diagnostic/evals

run_eval() {
    name=$1
    shift
    if [[ ! -f "$out/$name.json" ]]; then
        "$py" real_diagnostic.py "$@" --out "$out/$name.json"
    fi
}

run_eval bf16 --precision bf16
run_eval nf4 --precision nf4
run_eval packed --precision nf4 --packed
run_eval first_frame --precision nf4 --first-frame
run_eval v1 --precision nf4 --adapter runs/paired/adapter
run_eval track_only --precision nf4 --track
run_eval track_lora --precision nf4 --track --adapter runs/track_train/adapter
run_eval fused --precision nf4 --track --adapter runs/track_train/adapter --motion-head runs/track_train/adapter
run_eval bf16_track_lora --precision bf16 --track --adapter runs/multiseed/bf16_s17_train/adapter
run_eval bf16_fused --precision bf16 --track --adapter runs/multiseed/bf16_s17_train/adapter --motion-head runs/multiseed/bf16_s17_train/adapter
"$py" summarize_real_diagnostic.py --runs-dir "$out" --out results/real_diagnostic
