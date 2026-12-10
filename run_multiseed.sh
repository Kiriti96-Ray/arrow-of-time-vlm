#!/usr/bin/env bash
set -eu
py=${PYTHON_BIN:-python}
archive=${1:-runs/DAVIS-2017-trainval-480p.zip}

for precision in nf4 bf16; do
    for seed in 17 23 31; do
        tag="${precision}_s${seed}"
        train_dir="runs/multiseed/${tag}_train"
        head_dir="runs/multiseed/${tag}_head_fit"
        adapted_dir="runs/multiseed/${tag}_adapted"
        fused_dir="runs/multiseed/${tag}_fused"
        real_lora="runs/multiseed/${tag}_real_lora.json"
        real_fused="runs/multiseed/${tag}_real_fused.json"

        if [[ $precision = nf4 && $seed = 17 && -f runs/fresh_adapted/scores.json && -f runs/fresh_fused/scores.json ]]; then
            adapter=runs/track_train/adapter
        else
            adapter="$train_dir/adapter"
            if [[ ! -f "$train_dir/scores.json" ]]; then
                "$py" experiment.py train --precision "$precision" --track --objective label-pair --start 1024 --count 128 --epochs 2 --seed "$seed" --out "$train_dir"
            fi
            if [[ ! -f "$head_dir/scores.json" ]]; then
                "$py" experiment.py eval --precision "$precision" --track --adapter "$adapter" --start 1024 --count 128 --out "$head_dir"
            fi
            if [[ ! -f "$adapter/motion_head.json" ]]; then
                "$py" motion_head.py "$head_dir/scores.json" "$adapter/motion_head.json"
            fi
            if [[ ! -f "$adapted_dir/scores.json" ]]; then
                "$py" experiment.py eval --precision "$precision" --track --adapter "$adapter" --start 30000 --count 128 --out "$adapted_dir"
            fi
            if [[ ! -f "$fused_dir/scores.json" ]]; then
                "$py" experiment.py eval --precision "$precision" --track --adapter "$adapter" --motion-head "$adapter" --start 30000 --count 128 --out "$fused_dir"
            fi
            if [[ -f "$archive" ]]; then
                if [[ ! -f "$real_lora" ]]; then
                    "$py" real_transfer.py "$archive" --precision "$precision" --adapter "$adapter" --track --out "$real_lora"
                fi
                if [[ ! -f "$real_fused" ]]; then
                    "$py" real_transfer.py "$archive" --precision "$precision" --adapter "$adapter" --track --motion-head "$adapter" --out "$real_fused"
                fi
            fi
        fi
    done
done
