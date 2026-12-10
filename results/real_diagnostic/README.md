# Stage 2 Real-Video Diagnostic Evaluation

Evaluated on 314 unique source videos (plus 71 matched reversal-invariant control questions on the same sources).

## Overall strict pair & clip accuracy

| System | Motion Pairs | Motion Pair % | Motion Clip % | Motion Loss | Invariant Pairs | Invariant % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 base, video only | 11/314 | 3.5% | 50.2% | 0.735 | 33/71 | 46.5% |
| NF4 reference base, video only | 20/314 | 6.4% | 51.4% | 0.725 | 32/71 | 45.1% |
| NF4 packed base, video only | 20/314 | 6.4% | 51.4% | 0.725 | 32/71 | 45.1% |
| NF4 base, first frame repeated | 11/314 | 3.5% | 49.0% | 0.743 | 29/71 | 40.8% |
| Published v1 adapter | 20/314 | 6.4% | 51.9% | 0.797 | 36/71 | 50.7% |
| NF4 base + coordinates | 13/314 | 4.1% | 51.1% | 0.711 | 35/71 | 49.3% |
| NF4 track-conditioned LoRA | 31/314 | 9.9% | 49.7% | 1.039 | 31/71 | 43.7% |
| NF4 track LoRA + motion head | 56/314 | 17.8% | 50.0% | 1.079 | 31/71 | 43.7% |
| BF16 track-conditioned LoRA | 21/314 | 6.7% | 50.2% | 1.163 | 37/71 | 52.1% |
| BF16 track LoRA + motion head | 45/314 | 14.3% | 50.3% | 1.200 | 37/71 | 52.1% |
| Deterministic track geometry (abstentions = miss) | 81/314 | 25.8% | 25.8% | — | — | — |

## Source-bootstrap contrasts

| Contrast | Motion Δ (pp) | 95% CI | Invariant Δ (pp) | Motion − Invariant Δ (pp) | 95% CI |
| --- | ---: | --- | ---: | ---: | --- |
| bf16 → nf4 | +2.87 | [+0.32, +5.73] | -1.41 | +1.41 | [-9.86, +11.27] |
| nf4 → packed | +0.00 | [+0.00, +0.00] | +0.00 | +0.00 | [+0.00, +0.00] |
| first_frame → nf4 | +2.87 | [-0.64, +6.37] | +4.23 | +0.00 | [-11.27, +11.27] |
| bf16 → first_frame | +0.00 | [-2.87, +2.87] | -5.63 | +1.41 | [-12.68, +15.49] |
| nf4 → v1 | +0.00 | [-2.87, +2.87] | +5.63 | -5.63 | [-14.08, +1.41] |
| nf4 → track_only | -2.23 | [-5.10, +0.64] | +4.23 | -5.63 | [-14.08, +2.82] |
| track_only → track_lora | +5.73 | [+1.91, +9.87] | -5.63 | +8.45 | [-5.63, +22.54] |
| track_lora → fused | +7.96 | [+4.46, +11.78] | +0.00 | +8.45 | [+2.82, +15.49] |
| bf16_track_lora → track_lora | +3.18 | [-0.32, +6.69] | -8.45 | +8.45 | [-4.23, +21.13] |
| bf16_fused → fused | +3.50 | [+0.00, +7.32] | -8.45 | +8.45 | [-4.23, +22.54] |
| v1 → fused | +11.46 | [+6.37, +16.56] | -7.04 | +16.90 | [+2.82, +30.99] |

## By dataset stratum

| System | davis (n=137) | ego4d (n=32) | tempcompass_attribute_change (n=44) | tempcompass_direction (n=51) | youtube-vos (n=50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 base, video only | 1/137 (0.7%) | 0/32 (0.0%) | 5/44 (11.4%) | 3/51 (5.9%) | 2/50 (4.0%) |
| NF4 reference base, video only | 9/137 (6.6%) | 0/32 (0.0%) | 7/44 (15.9%) | 1/51 (2.0%) | 3/50 (6.0%) |
| NF4 packed base, video only | 9/137 (6.6%) | 0/32 (0.0%) | 7/44 (15.9%) | 1/51 (2.0%) | 3/50 (6.0%) |
| NF4 base, first frame repeated | 4/137 (2.9%) | 0/32 (0.0%) | 2/44 (4.5%) | 1/51 (2.0%) | 4/50 (8.0%) |
| Published v1 adapter | 7/137 (5.1%) | 0/32 (0.0%) | 7/44 (15.9%) | 5/51 (9.8%) | 1/50 (2.0%) |
| NF4 base + coordinates | 7/137 (5.1%) | 0/32 (0.0%) | 3/44 (6.8%) | 2/51 (3.9%) | 1/50 (2.0%) |
| NF4 track-conditioned LoRA | 10/137 (7.3%) | 8/32 (25.0%) | 4/44 (9.1%) | 4/51 (7.8%) | 5/50 (10.0%) |
| NF4 track LoRA + motion head | 23/137 (16.8%) | 10/32 (31.2%) | 4/44 (9.1%) | 4/51 (7.8%) | 15/50 (30.0%) |
| BF16 track-conditioned LoRA | 7/137 (5.1%) | 3/32 (9.4%) | 5/44 (11.4%) | 3/51 (5.9%) | 3/50 (6.0%) |
| BF16 track LoRA + motion head | 20/137 (14.6%) | 7/32 (21.9%) | 5/44 (11.4%) | 3/51 (5.9%) | 10/50 (20.0%) |
| Deterministic track geometry | 45/137 (32.8%) | 13/32 (40.6%) | 0/44 (0.0%) | 0/51 (0.0%) | 23/50 (46.0%) |

## By pair type

| System | counterclockwise/clockwise (n=25) | left/right (n=173) | tc_attribute_change (n=44) | tc_direction (n=51) | towards the camera/away from the camera (n=18) | up/down (n=3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 base, video only | 1/25 (4.0%) | 2/173 (1.2%) | 5/44 (11.4%) | 3/51 (5.9%) | 0/18 (0.0%) | 0/3 (0.0%) |
| NF4 reference base, video only | 1/25 (4.0%) | 10/173 (5.8%) | 7/44 (15.9%) | 1/51 (2.0%) | 1/18 (5.6%) | 0/3 (0.0%) |
| NF4 packed base, video only | 1/25 (4.0%) | 10/173 (5.8%) | 7/44 (15.9%) | 1/51 (2.0%) | 1/18 (5.6%) | 0/3 (0.0%) |
| NF4 base, first frame repeated | 0/25 (0.0%) | 5/173 (2.9%) | 2/44 (4.5%) | 1/51 (2.0%) | 3/18 (16.7%) | 0/3 (0.0%) |
| Published v1 adapter | 0/25 (0.0%) | 6/173 (3.5%) | 7/44 (15.9%) | 5/51 (9.8%) | 2/18 (11.1%) | 0/3 (0.0%) |
| NF4 base + coordinates | 1/25 (4.0%) | 5/173 (2.9%) | 3/44 (6.8%) | 2/51 (3.9%) | 2/18 (11.1%) | 0/3 (0.0%) |
| NF4 track-conditioned LoRA | 2/25 (8.0%) | 21/173 (12.1%) | 4/44 (9.1%) | 4/51 (7.8%) | 0/18 (0.0%) | 0/3 (0.0%) |
| NF4 track LoRA + motion head | 4/25 (16.0%) | 44/173 (25.4%) | 4/44 (9.1%) | 4/51 (7.8%) | 0/18 (0.0%) | 0/3 (0.0%) |
| BF16 track-conditioned LoRA | 0/25 (0.0%) | 13/173 (7.5%) | 5/44 (11.4%) | 3/51 (5.9%) | 0/18 (0.0%) | 0/3 (0.0%) |
| BF16 track LoRA + motion head | 0/25 (0.0%) | 37/173 (21.4%) | 5/44 (11.4%) | 3/51 (5.9%) | 0/18 (0.0%) | 0/3 (0.0%) |
| Deterministic track geometry | 9/25 (36.0%) | 71/173 (41.0%) | 0/44 (0.0%) | 0/51 (0.0%) | 0/18 (0.0%) | 1/3 (33.3%) |

## By tracker detection

| System | track_both_detected (n=313) | track_missing (n=1) |
| --- | ---: | ---: |
| BF16 base, video only | 11/313 (3.5%) | 0/1 (0.0%) |
| NF4 reference base, video only | 20/313 (6.4%) | 0/1 (0.0%) |
| NF4 packed base, video only | 20/313 (6.4%) | 0/1 (0.0%) |
| NF4 base, first frame repeated | 11/313 (3.5%) | 0/1 (0.0%) |
| Published v1 adapter | 20/313 (6.4%) | 0/1 (0.0%) |
| NF4 base + coordinates | 13/313 (4.2%) | 0/1 (0.0%) |
| NF4 track-conditioned LoRA | 31/313 (9.9%) | 0/1 (0.0%) |
| NF4 track LoRA + motion head | 56/313 (17.9%) | 0/1 (0.0%) |
| BF16 track-conditioned LoRA | 21/313 (6.7%) | 0/1 (0.0%) |
| BF16 track LoRA + motion head | 45/313 (14.4%) | 0/1 (0.0%) |
| Deterministic track geometry | 81/313 (25.9%) | 0/1 (0.0%) |

## By background instability (median split)

| System | high_bg_instability (n=157) | low_bg_instability (n=157) |
| --- | ---: | ---: |
| BF16 base, video only | 2/157 (1.3%) | 9/157 (5.7%) |
| NF4 reference base, video only | 7/157 (4.5%) | 13/157 (8.3%) |
| NF4 packed base, video only | 7/157 (4.5%) | 13/157 (8.3%) |
| NF4 base, first frame repeated | 5/157 (3.2%) | 6/157 (3.8%) |
| Published v1 adapter | 9/157 (5.7%) | 11/157 (7.0%) |
| NF4 base + coordinates | 3/157 (1.9%) | 10/157 (6.4%) |
| NF4 track-conditioned LoRA | 18/157 (11.5%) | 13/157 (8.3%) |
| NF4 track LoRA + motion head | 30/157 (19.1%) | 26/157 (16.6%) |
| BF16 track-conditioned LoRA | 10/157 (6.4%) | 11/157 (7.0%) |
| BF16 track LoRA + motion head | 24/157 (15.3%) | 21/157 (13.4%) |
| Deterministic track geometry | 44/157 (28.0%) | 37/157 (23.6%) |
