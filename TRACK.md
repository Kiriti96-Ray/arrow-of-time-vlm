# Track-conditioned motion adapter

The original BF16 teacher chose the same direction for a clip and its reversal on 57 of 64 training sources. Mean absolute change in the two-choice logit margin was 0.059. It answered both directions correctly on the other seven. Every training pair already received cross-entropy. The correctness gate restricted the extra teacher loss to those seven sources. These observations diagnose weak sensitivity at the answer output. They do not locate the failure in the vision encoder or decoder.

## Follow-up method

We kept the frozen Qwen2.5-VL-3B backbone, NF4 decoder reconstruction, eight-frame clips, and rank-8 LoRA placement. We estimated a single foreground center per frame from pixels that differ from the temporal median background and appended the eight coordinates to the prompt. Ground-truth coordinates and segmentation masks never enter the prompt. A supervised reversal loss encourages the correct forward preference to exceed the reverse preference. It applies to every motion pair. We trained on 128 sources (IDs 1024–1151), two epochs, seed 17, 512 optimizer updates across motion and shape questions.

The release also contains a nine-parameter motion head. It reads signed horizontal displacement, vertical displacement, and signed swept area computed from the estimated coordinates. Three learned rows add a residual to Qwen's A/B logit difference for the supported direction pairs. Reversing the track negates the residual; swapping the answer order also negates it. The head was fitted against frozen adapter margins on the training sources with L2-regularized logistic loss. Shape questions receive zero residual. We also report ordinary geometric direction from the same estimated track. This baseline can solve rigid synthetic motion on its own.

## Evaluation

All synthetic model comparisons use 128 fresh sources (IDs 30000–30127) and identical prompt option ordering per source. Half are closed loops with identical endpoints. The static control repeats the first image of each clip and recomputes the track. Matched raw-video LoRA uses the same labels, loss, optimizer, data and number of updates. Bootstrap intervals resample whole source pairs.

We also tested net screen displacement on DAVIS 2017 TrainVal. We considered every 480p sequence with annotations, sampled eight evenly spaced frames, and retained sequences where a single nonvoid foreground ID is visible at every sampled frame. For an unambiguous binary label, the center of the human-annotated mask must move at least 10% of the normalized image dimension on its dominant axis, and at least 1.5 times its displacement on the other axis. These rules are independent of model predictions. Each eligible sequence contributes one forward/reverse pair. Answer order is determined by a hash of the sequence name. This is an exploratory displacement task derived from segmentation labels; DAVIS's official task is segmentation. Video frames and masks stay local. [DAVIS dataset and download](https://davischallenge.org/davis2017/code.html)

## Use

Clone the project and install the pinned requirements. Run the following command from the repository to fetch the LoRA and motion head together. The base checkpoint is pinned in the code. Add `--packed` for packed NF4 storage. The reported scores use the BF16-resident NF4 reconstruction.

```bash
python predict.py examples/clockwise.gif 'Which direction does the object travel around the loop?' counterclockwise clockwise --track-model Kiriti-Ray/arrow-of-time-vlm-track
```

Supported unordered answer pairs are left/right, up/down, and clockwise/counterclockwise, in lowercase. Use them for literal motion-direction questions. With other choices, prediction uses the track-conditioned language model alone. The foreground estimator assumes one prominent object and a reasonably stable background. Camera motion, multiple moving regions, and occlusion can produce misleading coordinates.

## Reproduce

```bash
bash run_track.sh
bash run_track_controls.sh
bash run_motion_head.sh
bash run_real_transfer.sh /path/to/DAVIS-2017-trainval-480p.zip
python summarize_track.py
python -m unittest test_tracking
```

The evaluated DAVIS archive had SHA-256 `e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492`. [Pinned archive mirror](https://huggingface.co/datasets/yinloonga/DAVIS_2017/tree/d13449d99b45add1bef7324db70e40ef27e707c5)

The scripts accept an interpreter through `PYTHON_BIN`. The original adapter control downloads the public v1 checkpoint or reads `V1_ADAPTER` if set. [Per-source results and comparisons](results/track/README.md)

## Research question after the pilot

The next experiment is whether a learned multimodal readout adds value over a tracker on natural videos where tracking is uncertain. Use a source-disjoint collection of at least 300 independently verified pairs, stratify by camera motion and occlusion, evaluate the tracker-only baseline on every source, and repeat training across seeds. Compare BF16 and NF4 using the same evidence and matched data before making a precision-specific claim.

The coordinate prompt changes when frames are reversed. A model can therefore solve a pair from the supplied coordinates. This protocol measures a track-assisted pipeline; claims about temporal representations inside the frozen visual encoder require separate video-only probes.
