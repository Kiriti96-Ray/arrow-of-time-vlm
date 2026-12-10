# Multi-seed BF16 vs NF4 track-conditioned comparison

All conditions train for 2 epochs (512 AdamW updates) on synthetic sources 1024–1151 with coordinate prompts (`--track --objective label-pair`) and evaluate on 128 fresh synthetic sources (30000–30127) plus the 14 eligible DAVIS sequences.

## Per-seed results

| Precision | Seed | LoRA Motion | LoRA Line | LoRA Loop | LoRA Shape | Fused Motion | DAVIS LoRA | DAVIS Fused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NF4 | 17 | 40/128 | 39/64 | 1/64 | 128/128 | 128/128 | 0/14 | 2/14 |
| NF4 | 23 | 47/128 | 36/64 | 11/64 | 128/128 | 128/128 | 0/14 | 6/14 |
| NF4 | 31 | 32/128 | 32/64 | 0/64 | 128/128 | 128/128 | 2/14 | 6/14 |
| BF16 | 17 | 43/128 | 42/64 | 1/64 | 128/128 | 128/128 | 0/14 | 5/14 |
| BF16 | 23 | 42/128 | 34/64 | 8/64 | 127/128 | 128/128 | 0/14 | 5/14 |
| BF16 | 31 | 20/128 | 20/64 | 0/64 | 128/128 | 128/128 | 1/14 | 7/14 |

## Matched BF16 -> NF4 paired comparisons (synthetic 128 sources)

| Seed | Stage | BF16 pairs | NF4 pairs | Change (pp) | 95% Source Bootstrap CI |
| ---: | --- | ---: | ---: | ---: | --- |
| 17 | LoRA only | 43/128 | 40/128 | -2.34 | [-6.25, +1.56] |
| 17 | LoRA + head | 128/128 | 128/128 | +0.00 | [+0.00, +0.00] |
| 23 | LoRA only | 42/128 | 47/128 | +3.91 | [-5.47, +14.06] |
| 23 | LoRA + head | 128/128 | 128/128 | +0.00 | [+0.00, +0.00] |
| 31 | LoRA only | 20/128 | 32/128 | +9.38 | [+1.56, +17.19] |
| 31 | LoRA + head | 128/128 | 128/128 | +0.00 | [+0.00, +0.00] |

## Precision aggregate (mean ± SD across 3 seeds)

- **BF16**: synthetic LoRA = 27.3% ± 10.2%, synthetic fused = 100.0% ± 0.0%, DAVIS LoRA = 2.4%, DAVIS fused = 40.5%.
- **NF4**: synthetic LoRA = 31.0% ± 5.9%, synthetic fused = 100.0% ± 0.0%, DAVIS LoRA = 4.8%, DAVIS fused = 33.3%.
