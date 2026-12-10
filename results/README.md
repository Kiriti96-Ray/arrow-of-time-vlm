# Synthetic evaluation results

Each fraction counts source videos for which both answers are correct. The 64 held-out sources use unseen seeds from the same generator with eight 112 × 112 frames. Line scenes admit endpoint shortcuts. Loop endpoints match exactly.

| Condition | Motion pairs | Shape pairs | Line motion | Loop motion |
| --- | ---: | ---: | ---: | ---: |
| BF16 base | 6/64 | 64/64 | 2/32 | 4/32 |
| NF4 base | 7/64 | 64/64 | 0/32 | 7/32 |
| NF4 + paired adapter | 4/64 | 64/64 | 0/32 | 4/32 |
| NF4 + CE adapter | 4/64 | 64/64 | 2/32 | 2/32 |
| Paired adapter, first frame repeated | 0/64 | 64/64 | 0/32 | 0/32 |
| NF4 + pointwise adapter | 2/64 | 64/64 | 0/32 | 2/32 |
| BF16 + CE adapter | 5/64 | 64/64 | 4/32 | 1/32 |
| BF16 + paired adapter | 4/64 | 64/64 | 2/32 | 2/32 |

The BF16 base solved 6/64 motion pairs, the NF4 base solved 7/64, and the paired adapter solved 4/64. This pilot provides no evidence of a quantization-specific motion deficit or a recovery from paired tuning. These are synthetic pilot results from one training seed. Natural-video transfer, multiple-seed uncertainty and deployment efficiency remain open.
