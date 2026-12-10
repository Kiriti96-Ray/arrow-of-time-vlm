# Does 4-bit quantization preserve the arrow of time?

## Working hypothesis

Rounding the decoder's weights to NF4 levels may change the model's sensitivity to frame order while preserving its recognition of objects. Train a low-rank adapter to match the BF16 teacher's change in preference under reversal. Both the hypothesized damage and the proposed recovery require empirical tests.

## Stage 1 — Synthetic feasibility

Generate eight frames of one shape moving horizontally, vertically or around a closed loop. Use the exact same frames in reverse for the second clip. Counterbalance answer-choice order across scenes. Score a motion question and an invariant shape question on every pair. Fit rank-8 query/value adapters on the last six decoder layers. Keep the vision encoder frozen. Save the source-level responses and adapter, and reload the adapter for held-out evaluation. The local reference implementation reconstructs NF4 values into BF16; it tests precision effects and makes no claim about deployment memory.

## Stage 2 — Confirmatory pilot on real video

Before looking at outcomes, fix a 300-source diagnostic split with balanced reversible actions and verified labels. Assign each original video and all its derivatives to a single split. Use separate training and transfer data. Counterbalance option order and check a first-frame-only baseline. Compare the reference BF16 decoder, NF4 decoder, and a packed NF4 implementation under identical preprocessing. Measure strict pair accuracy, per-clip accuracy, and the quantization loss on motion relative to the loss on object questions. Bootstrap whole source videos together across conditions. Increase sample size if the interval is inconclusive. Use the result to decide whether a quantization-specific recovery claim is worth pursuing.

## Stage 3 — Method and ablations

Use identical examples, training steps, adapter targets, rank and seeds for CE-only, pointwise teacher matching and paired teacher matching. Define the margin as logit(B) minus logit(A). The paired objective matches the difference between the forward and reverse margins using smooth L1 plus answer cross-entropy. Apply teacher supervision to motion pairs the teacher solves in both directions, report that coverage, and use the same eligibility gate in the pointwise baseline. Train BF16 adapters with and without the paired term. Repeat across seeds and report both regression and recovery by action type. Include real clips with natural direction changes to check synthetic shortcuts.

## Stage 4 — Transfer, efficiency and writing

Evaluate once on a source-disjoint external benchmark such as RTime-QA after checking overlap and use conditions. Measure packed model memory and synchronized inference latency at fixed frame count and batch size. Report effect sizes, source-bootstrap intervals, failures, and the exact quantization backend. A result on the generator alone cannot establish transfer to natural video.

## Related work

- [Test of Time](https://openaccess.thecvf.com/content/CVPR2023/papers/Bagad_Test_of_Time_Instilling_Video-Language_Models_With_a_Sense_of_CVPR_2023_paper.pdf)
- [RTime-QA](https://arxiv.org/abs/2505.19125)
- [Time-Reversal On-Policy Distillation](https://arxiv.org/abs/2612.01875)
