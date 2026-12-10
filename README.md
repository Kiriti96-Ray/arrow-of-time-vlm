# Arrow of Time VLM

A reproducible experiment on how decoder weight precision affects motion-direction judgments in Qwen2.5-VL-3B-Instruct. The input is video plus a natural-language question. Each source has a forward and reversed version, a motion question whose answer flips, and a shape question whose answer stays fixed.

[Trained adapter](https://huggingface.co/Kiriti-Ray/arrow-of-time-vlm) · [Held-out scores](results/README.md) · [Research plan](PLAN.md) · [Base model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

## Pilot result

On 64 held-out generated scenes, the BF16 base answered both motion directions correctly for 6 pairs, the NF4 base for 7, and the NF4 paired adapter for 4. All three solved both shape questions on all 64 pairs. The observed paired change from the NF4 base to the trained adapter was −4.7 percentage points (source-bootstrap 95% interval −10.9 to +1.6). The experiment does not support a quantization-specific recovery claim. Only 7/64 training motion pairs qualified for the teacher loss.

## Reproduce the synthetic pilot

Use a fresh Python environment and install the requirements. A first run downloads the pinned 7.5 GB base checkpoint. The script selects CUDA, Apple MPS, or CPU. Keep train and evaluation seed ranges disjoint. Each training source supplies four labeled clip/question combinations.

```bash
python -m pip install -r requirements.txt
python experiment.py eval --precision bf16 --start 0 --count 64 --out runs/teacher
python experiment.py eval --precision bf16 --start 10000 --count 64 --out runs/bf16
python experiment.py eval --precision nf4 --start 10000 --count 64 --out runs/nf4
python experiment.py train --objective paired --teacher runs/teacher/scores.json --start 0 --count 64 --out runs/paired
python experiment.py eval --adapter runs/paired/adapter --start 10000 --count 64 --out runs/tuned
python analyze.py runs/bf16/scores.json runs/nf4/scores.json
python analyze.py runs/nf4/scores.json runs/tuned/scores.json
```

Use `--objective ce` for ordinary supervised tuning or `--objective pointwise --teacher runs/teacher/scores.json` for per-clip margin distillation. The same examples, optimizer and parameter budget apply. Add `--first-frame` to an evaluation to repeat each clip's first frame in place of motion. The deterministic generator places one object on a plain background. Half the balanced scenes follow a closed loop whose forward and reverse versions share both endpoints. Initial position can be predictive for the straight-line scenes, so even perfect accuracy would need a static-frame control and testing on natural videos.

## Quantization and adapter use

Decoder attention and MLP linear weights are rounded blockwise to the NF4 codebook using one absolute-maximum scale per 64 weights. The reference implementation reconstructs these into BF16 for local matrix multiplication. The visual pathway, embeddings and output head retain BF16 precision. The stored PEFT adapter targets query and value projections in the final six language layers. Loading it on the original BF16 model changes the evaluated system. Use the default NF4 reconstruction in the evaluation command. No low-bit runtime memory or speedup claim follows from this pilot.

Strict pair accuracy counts a source only when both directions are answered correctly. The evaluation scores retain per-source two-choice logit margins and correctness for paired comparisons. See the research plan for the real-video pilot, matched ablations and transfer protocol.

Qwen model use and derivative weights are subject to the bundled [Qwen research license](LICENSE-QWEN).

Add `--packed` to an NF4 command to store two weights per byte plus a float32 scale per 64 weights (4.5 bits per targeted weight). This portable implementation reconstructs one matrix at each linear call and can be slower than the reference path. Both paths use the same codebook and scale computation.

## Try a clip

`predict.py` accepts an animated GIF or a directory of PNG/JPEG frames sorted by filename. It samples eight frames and scores the two supplied answers. Use zero-padded filenames in a frame directory.

```bash
python predict.py examples/clockwise.gif 'Which shape is moving?' circle square --adapter Kiriti-Ray/arrow-of-time-vlm
```

Run `bash run_pilot.sh` for the ordinary NF4 adapter and static-frame control alongside the main pilot. Once it finishes, `bash run_ablations.sh` fits the NF4 pointwise and BF16 adapter controls. Both scripts accept a Python interpreter path through `PYTHON_BIN`.
