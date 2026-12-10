# Stage 4 One-Shot External Transfer: RTime-QA

Evaluated once on 390 unique forward/reverse video pairs from `Ricky06662/RTime-QA` (zero source overlap with synthetic, DAVIS-14, VLM4D, or TempCompass splits).

| System | Strict Pairs | Pair % | Clip % | Mean Loss |
| --- | ---: | ---: | ---: | ---: |
| BF16 base, video only | 20/390 | 5.1% | 49.9% | 0.744 |
| NF4 reference base, video only | 19/390 | 4.9% | 50.5% | 0.732 |
| NF4 base, first frame repeated | 20/390 | 5.1% | 48.3% | 0.734 |
| Published v1 adapter | 18/390 | 4.6% | 51.0% | 0.871 |
| NF4 track-conditioned LoRA | 16/390 | 4.1% | 47.9% | 1.271 |
| BF16 track-conditioned LoRA | 29/390 | 7.4% | 48.3% | 1.409 |

## Source-bootstrap contrasts

| Contrast | Change (pp) | 95% CI |
| --- | ---: | --- |
| bf16 → nf4 | -0.26 | [-3.08, +2.56] |
| first_frame → nf4 | -0.26 | [-3.08, +2.56] |
| nf4 → v1 | -0.26 | [-2.82, +2.31] |
| nf4 → track_lora | -0.77 | [-3.85, +2.31] |
| bf16 → bf16_track_lora | +2.31 | [-1.03, +5.64] |
| bf16_track_lora → track_lora | -3.33 | [-6.67, +0.00] |
