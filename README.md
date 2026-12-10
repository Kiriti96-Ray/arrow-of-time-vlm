# Arrow of Time VLM

**Does 4-bit decoder quantization break temporal directionality in vision-language models—or was the base model already direction-blind?**

This repository investigates frame-order reversal sensitivity in `Qwen2.5-VL-3B-Instruct` across controlled synthetic videos, multi-seed ablations, a pre-registered 314-source natural-video diagnostic split, a one-shot 390-pair external transfer benchmark (`RTime-QA`), and a portable packed-NF4 memory and latency benchmark.

[Paper/Research Plan](PLAN.md) · [Track-Conditioned Protocol](TRACK.md) · [v1 Adapter (HF)](https://huggingface.co/Kiriti-Ray/arrow-of-time-vlm) · [v2 Track Adapter + Head (HF)](https://huggingface.co/Kiriti-Ray/arrow-of-time-vlm-track)

---

## Key Takeaways

1. **No quantization-induced arrow-of-time collapse**: On both synthetic (`6/64` BF16 vs `7/64` NF4 strict pairs) and natural video (`11/314` BF16 vs `20/314` NF4 on `VLM4D+TempCompass`; `20/390` BF16 vs `19/390` NF4 on `RTime-QA`), the unadapted BF16 model already performs near random on per-clip motion direction (`~50%` clip accuracy, predicting the exact same label forwards and backwards on `90–94%` of pairs).
2. **Paired distillation alone cannot bootstrap from a weak teacher**: On synthetic training clips, the BF16 teacher chose the same direction forward and backward on `57/64` sources (mean `|Δmargin| = 0.059`), leaving only `7/64` pairs eligible for teacher distillation.
3. **Explicit trajectory conditioning + a 9-parameter motion head solves synthetic motion (`128/128`) but exposes camera-motion limits on natural video**: Adding foreground-centroid tracking and a signed logit residual raises strict pair accuracy on the 314-source natural-video diagnostic from `6.4%` to `17.8%` (`+11.46 pp` over v1, 95% CI `[+6.37, +16.56]`, `motion − invariant = +16.90 pp`), yet deterministic track geometry alone reaches `25.8%` (`81/314`) and fails when camera panning sweeps static backgrounds opposite to object/viewer motion.
4. **Packed 4.5-bit NF4 matches reference NF4 logits exactly (`0.000e+00` max diff)** while cutting decoder linear storage from `5292.2 MiB` to `1488.6 MiB` (`−71.9%`) and Apple MPS driver memory from `~7628 MiB` to `~4516 MiB`, at a `~4.2×` single-clip (`~3.1×` paired-batch) latency tradeoff from per-matmul dequantization.

![Strict pair accuracy across benchmarks and packed NF4 memory vs latency](examples/results_overview.png)

---

## Visual Walkthrough: Forward vs. Reversed Pairs

Every evaluation presents the **forward** clip and its **time-reversed** counterpart with identical option sets (counterbalanced across sources) and scores strict **pair accuracy**—requiring *both* directions to be answered correctly.

<table>
  <tr>
    <td width="50%">
      <img src="examples/synthetic_loop.gif" alt="Synthetic closed-loop pair (ID 30008)" width="100%"/>
      <br/>
      <strong>Synthetic closed loop (ID 30008):</strong> First and last frames match identically, ruling out endpoint shortcuts. NF4 base fails both clips; track-conditioned LoRA + 9-parameter motion head solves <code>128/128</code> held-out scenes.
    </td>
    <td width="50%">
      <img src="examples/real_bear_success.gif" alt="Real DAVIS bear moving left vs right" width="100%"/>
      <br/>
      <strong>Natural video success (VLM4D / DAVIS <code>bear</code>):</strong> Under a relatively steady camera, temporal-median subtraction tracks the bear cleanly. Base BF16/NF4 predict <code>left</code> for both directions; the fused model recovers <code>left / right</code>.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="examples/real_ego_failure.gif" alt="Camera-motion failure on Ego4D clip_284" width="100%"/>
      <br/>
      <strong>Camera-motion failure (VLM4D / Ego4D <code>clip_284</code>):</strong> When the camera turns right, stationary background walls sweep left across the screen—inverting both the naive tracker and the fused residual (<code>left / right</code> instead of <code>right / left</code>).
    </td>
    <td width="50%">
      <img src="examples/rtime_stairs.gif" alt="External transfer failure on RTime-QA #86" width="100%"/>
      <br/>
      <strong>External transfer (RTime-QA #86):</strong> Free-form event order descriptions (<em>walking down stairs</em> vs. <em>walking backward up</em>) go beyond 2D centroid displacement. All models remain near chance (<code>4.1%–7.4%</code> strict pair accuracy across <code>390</code> pairs).
    </td>
  </tr>
</table>

---

## Benchmark Results

### 1. Stage 1 — Synthetic Pilot & Ablations (`64` held-out scenes, seeds `10000–10063`)

All conditions trained on seeds `0–63` (1 epoch, 128 updates) and evaluated on unseen seeds `10000–10063` ([full tables](results/README.md) · [contrasts](results/contrasts.json)).

| Condition | Motion Pairs | Shape Pairs | Line Motion | Loop Motion |
| --- | ---: | ---: | ---: | ---: |
| BF16 base | 6/64 | 64/64 | 2/32 | 4/32 |
| NF4 base (reference roundtrip) | 7/64 | 64/64 | 0/32 | 7/32 |
| NF4 + paired teacher adapter (`v1`) | 4/64 | 64/64 | 0/32 | 4/32 |
| NF4 + CE adapter | 4/64 | 64/64 | 2/32 | 2/32 |
| NF4 + pointwise teacher adapter | 2/64 | 64/64 | 0/32 | 2/32 |
| BF16 + CE adapter | 5/64 | 64/64 | 4/32 | 1/32 |
| BF16 + paired teacher adapter | 4/64 | 64/64 | 2/32 | 2/32 |
| Paired adapter, first frame repeated | 0/64 | 64/64 | 0/32 | 0/32 |

### 2. Track-Conditioned LoRA, Trajectory Head, & Multi-Seed Precision Comparison

Trained on synthetic sources `1024–1151` (2 epochs, 512 updates) with temporal-median foreground coordinate prompts (`--track --objective label-pair`), evaluated on `128` fresh synthetic sources (`30000–30127`) and `14` eligible `DAVIS 2017` sequences ([track results](results/track/README.md) · [multi-seed summary](results/multiseed/README.md)).

| System (Seed 17) | Synth Motion | Synth Straight | Synth Loop | Synth Shape | DAVIS-14 Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| NF4 base, video only | 3/128 | 0/64 | 3/64 | 126/128 | — |
| Published `v1` adapter | 3/128 | 0/64 | 3/64 | 128/128 | 0/14 |
| Label-pair LoRA, video only | 6/128 | 5/64 | 1/64 | 128/128 | — |
| BF16 base + coordinates | 17/128 | 16/64 | 1/64 | 127/128 | — |
| NF4 base + coordinates | 16/128 | 16/64 | 0/64 | 125/128 | — |
| NF4 track-conditioned LoRA | 40/128 | 39/64 | 1/64 | 128/128 | 0/14 |
| **NF4 track LoRA + fitted motion head (`v2`)** | **128/128** | **64/64** | **64/64** | **128/128** | **2/14** |
| Static first-frame controls (LoRA / Fused) | 2/128 | 2/64 | 0/64 | 128/128 | — |
| Deterministic track geometry | 128/128 | 64/64 | 64/64 | — | 9/14 |

**Multi-seed BF16 vs. NF4 aggregate (`seeds 17, 23, 31`)**:
- **NF4**: synthetic LoRA `31.0% ± 5.9%` (`40`, `47`, `32/128`), synthetic fused `100.0%` (`128/128` all 3), DAVIS-14 LoRA `4.8%` (`0`, `0`, `2/14`), DAVIS-14 fused `33.3%` (`2`, `6`, `6/14`).
- **BF16**: synthetic LoRA `27.3% ± 10.2%` (`43`, `42`, `20/128`), synthetic fused `100.0%` (`128/128` all 3), DAVIS-14 LoRA `2.4%` (`0`, `0`, `1/14`), DAVIS-14 fused `40.5%` (`5`, `5`, `7/14`).

### 3. Stage 2 — Pre-Registered Real-Video Diagnostic (`314` sources, `71` invariant controls)

Evaluated on `314` unique source-disjoint natural videos across `VLM4D` (`137 davis` excluding DAVIS-14, `50 youtube-vos`, `32 ego4d`) and paired `TempCompass` (`51 direction`, `44 attribute_change`) with `71` matched reversal-invariant control questions ([full stratified tables & CIs](results/real_diagnostic/README.md)).

| System | Motion Pairs | Motion % | Clip % | Invariant Pairs | DAVIS (`n=137`) | YouTube-VOS (`n=50`) | Ego4D (`n=32`) | TempCompass (`n=95`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 base, video only | 11/314 | 3.5% | 50.2% | 33/71 | 0.7% | 4.0% | 0.0% | 8.4% |
| NF4 reference base, video only | 20/314 | 6.4% | 51.4% | 32/71 | 6.6% | 6.0% | 0.0% | 8.4% |
| NF4 packed base, video only | 20/314 | 6.4% | 51.4% | 32/71 | 6.6% | 6.0% | 0.0% | 8.4% |
| NF4 base, first frame repeated | 11/314 | 3.5% | 49.0% | 29/71 | 2.9% | 8.0% | 0.0% | 3.2% |
| Published `v1` adapter | 20/314 | 6.4% | 51.9% | 36/71 | 5.1% | 2.0% | 0.0% | 12.6% |
| NF4 base + coordinates | 13/314 | 4.1% | 51.1% | 35/71 | 5.1% | 2.0% | 0.0% | 5.3% |
| NF4 track-conditioned LoRA | 31/314 | 9.9% | 49.7% | 31/71 | 7.3% | 10.0% | 25.0% | 8.4% |
| **NF4 track LoRA + motion head** | **56/314** | **17.8%** | **50.0%** | **31/71** | **16.8%** | **30.0%** | **31.2%** | **8.4%** |
| BF16 track-conditioned LoRA | 21/314 | 6.7% | 50.2% | 37/71 | 5.1% | 6.0% | 9.4% | 8.4% |
| BF16 track LoRA + motion head | 45/314 | 14.3% | 50.3% | 37/71 | 14.6% | 20.0% | 21.9% | 8.4% |
| Deterministic track geometry | 81/314 | 25.8% | 25.8% | — | 32.8% | 46.0% | 40.6% | 0.0% |

### 4. Stage 4 — One-Shot External Transfer on `RTime-QA` (`390` unique pairs)

Evaluated **once** on `390` unique forward/reverse video pairs from `Ricky06662/RTime-QA` (`0` overlap with synthetic, DAVIS-14, VLM4D, or TempCompass) ([RTime-QA summary](results/rtime/README.md)).

| System | Strict Pairs | Pair % | Clip % | Mean Loss |
| --- | ---: | ---: | ---: | ---: |
| BF16 base, video only | 20/390 | 5.1% | 49.9% | 0.744 |
| NF4 reference base, video only | 19/390 | 4.9% | 50.5% | 0.732 |
| NF4 base, first frame repeated | 20/390 | 5.1% | 48.3% | 0.734 |
| Published `v1` adapter | 18/390 | 4.6% | 51.0% | 0.871 |
| NF4 track-conditioned LoRA | 16/390 | 4.1% | 47.9% | 1.271 |
| BF16 track-conditioned LoRA | 29/390 | 7.4% | 48.3% | 1.409 |

### 5. Stage 4 — Packed NF4 Memory & Synchronized MPS Latency

Measured on Apple MPS (`PyTorch 2.13.0`, `8` frames at `112×112`, isolated subprocess per condition) ([full benchmark report](results/benchmark.md)).

| Condition | Backend | Total (MiB) | Decoder Linear (MiB) | MPS Driver `bs=1` (MiB) | Median Latency `bs=1` (ms) | Median Latency `bs=2` (ms) | Max `\|Δlogit\|` vs Ref NF4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `bf16` | 7161.4 | 5292.2 | 7618.8 | 92.2 | 139.9 | — |
| `nf4` | `nf4_roundtrip` | 7161.4 | 5292.2 | 7618.8 | 92.6 | 141.0 | 0.0 |
| `packed` | `packed_nf4` | **3357.8** | **1488.6** | **4515.8** | 385.3 | 432.1 | **`0.000e+00`** |
| `nf4_track` | `nf4_roundtrip` | 7162.5 | 5292.2 | 7627.8 | 102.4 | 170.4 | 0.0 |
| `packed_track` | `packed_nf4` | **3358.9** | **1488.6** | **4515.9** | 394.3 | 489.0 | **`0.000e+00`** |

---

## Try a Clip

Install pinned dependencies in a fresh Python environment (first run downloads the pinned ~7.5 GB `Qwen/Qwen2.5-VL-3B-Instruct` checkpoint; selects CUDA, Apple MPS, or CPU automatically). [predict.py](predict.py) accepts an animated GIF or a directory of sorted PNG/JPEG frames:

```bash
python -m pip install -r requirements.txt

# Track-conditioned LoRA + 9-parameter motion head (v2)
python predict.py examples/clockwise.gif \
  'Which direction does the object travel around the loop?' \
  counterclockwise clockwise \
  --track-model Kiriti-Ray/arrow-of-time-vlm-track

# Add --packed for 4.5-bit packed decoder storage (~3.3 GiB total vs ~7.0 GiB)
python predict.py examples/clockwise.gif \
  'Which direction does the object travel around the loop?' \
  counterclockwise clockwise \
  --track-model Kiriti-Ray/arrow-of-time-vlm-track --packed

# Original v1 video-only adapter (for shape / baseline checks)
python predict.py examples/clockwise.gif 'Which shape is moving?' circle square --adapter Kiriti-Ray/arrow-of-time-vlm
```

Supported unordered motion choice pairs for the trajectory residual head are `left`/`right`, `up`/`down`, and `clockwise`/`counterclockwise` in lowercase; other choice pairs fall back to the track-conditioned VLM logits alone.

---

## Reproduce All Stages

```bash
# Unit tests (fast, no base model download required)
python -m unittest test_tracking test_benchmark test_real_eval

# Stage 1 synthetic pilot + ablations
bash run_pilot.sh
bash run_ablations.sh

# Track-conditioned follow-up + motion head + DAVIS-14 transfer
bash run_track.sh
bash run_track_controls.sh
bash run_motion_head.sh
bash run_real_transfer.sh /path/to/DAVIS-2017-trainval-480p.zip
python summarize_track.py

# Stage 3 multi-seed BF16 vs NF4 comparisons
bash run_multiseed.sh
python summarize_multiseed.py

# Stage 2 314-source real-video diagnostic (requires `datasets` and macOS `swiftc` for MP4 decoding)
python build_real_diagnostic.py
bash run_real_diagnostic.sh

# Stage 4 one-shot RTime-QA transfer & packed memory/latency benchmark
bash run_rtime.sh
python benchmark.py
```

All shell runners accept a custom interpreter via `PYTHON_BIN=/path/to/python`.

---

## Quantization & Repository Structure

- **Quantization ([packed_nf4.py](packed_nf4.py), [experiment.py](experiment.py))**: Decoder attention and MLP linear weights (`model.model.language_model.layers`) are rounded blockwise (block size 64) to the 16-level NF4 codebook using one absmax float32 scale per block (`4.5` bits/weight when `--packed` stores two 4-bit indices per `uint8` byte). Vision encoder, embeddings, and LM head stay in BF16.
- **Adapters**: Rank-8 LoRA (`lora_alpha=16`) targeting `q_proj` and `v_proj` in the final six language layers.
- **Core modules**:
  - [experiment.py](experiment.py) — deterministic scene generator, NF4 quantization, LoRA training & evaluation
  - [tracking.py](tracking.py) — temporal-median background subtraction tracker and deterministic geometry baseline
  - [motion_head.py](motion_head.py) — 9-parameter L2-regularized signed trajectory residual head
  - [predict.py](predict.py) — single-clip two-choice CLI inference
  - [benchmark.py](benchmark.py) — isolated memory and synchronized inference latency profiler
  - [real_transfer.py](real_transfer.py), [build_real_diagnostic.py](build_real_diagnostic.py), [real_diagnostic.py](real_diagnostic.py), [rtime_transfer.py](rtime_transfer.py) — natural-video evaluation pipelines
- **License**: Qwen model use and derivative adapter weights are subject to the bundled [Qwen research license](LICENSE-QWEN) and [Notice](Notice).
