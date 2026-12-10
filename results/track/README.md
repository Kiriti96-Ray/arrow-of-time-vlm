# Track-conditioned follow-up

Strict accuracy counts a source only when both the forward and reversed questions are correct. See [the protocol](../../TRACK.md) for source selection and model details.

## Fresh synthetic sources

| System | Motion | Straight | Loop | Shape |
| --- | ---: | ---: | ---: | ---: |
| NF4 base, video only | 3/128 | 0/64 | 3/64 | 126/128 |
| Published v1 adapter | 3/128 | 0/64 | 3/64 | 128/128 |
| Label-pair LoRA, video only | 6/128 | 5/64 | 1/64 | 128/128 |
| BF16 base + coordinates | 17/128 | 16/64 | 1/64 | 127/128 |
| NF4 base + coordinates | 16/128 | 16/64 | 0/64 | 125/128 |
| NF4 track-conditioned LoRA | 40/128 | 39/64 | 1/64 | 128/128 |
| NF4 track-conditioned LoRA + fitted motion head | 128/128 | 64/64 | 64/64 | 128/128 |
| Track LoRA, first frame repeated | 2/128 | 2/64 | 0/64 | 128/128 |
| Full system, first frame repeated | 2/128 | 2/64 | 0/64 | 128/128 |
| Deterministic track geometry | 128/128 | 64/64 | 64/64 | — |

## DAVIS transfer

| System | Both directions correct |
| --- | ---: |
| Published v1 adapter | 0/14 |
| Track-conditioned LoRA | 0/14 |
| LoRA + fitted motion head | 2/14 |
| Deterministic track geometry (abstentions count as misses) | 9/14 |
