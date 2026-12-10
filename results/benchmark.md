# Memory and Synchronized Latency Benchmark

Device: `mps` (`macOS-26.6.2-arm64-arm-64bit-Mach-O`), PyTorch `2.13.0`, frames per clip: `8`, warmup: `3`, iterations: `15`.

## Model weight & buffer storage

| Condition | Backend | Total (MiB) | Decoder linear (MiB) | Adapter (MiB) | Vision & other (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| bf16 | `bf16` | 7161.4 | 5292.2 | 0.0 | 1869.2 |
| nf4 | `nf4_roundtrip` | 7161.4 | 5292.2 | 0.0 | 1869.2 |
| packed | `packed_nf4` | 3357.8 | 1488.6 | 0.0 | 1869.2 |
| nf4_track | `nf4_roundtrip` | 7162.5 | 5292.2 | 1.2 | 1869.2 |
| packed_track | `packed_nf4` | 3358.9 | 1488.6 | 1.2 | 1869.2 |

## Synchronized inference latency & runtime memory

| Condition | Batch size | Median (ms) | IQR (ms) | Mean ± SD (ms) | ms / clip | Allocated / Driver (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| bf16 | 1 | 92.2 | 0.8 | 92.3 ± 0.8 | 92.2 | 7162.7 / 7618.8 |
| bf16 | 2 | 139.9 | 0.8 | 139.9 ± 0.5 | 70.0 | 7163.8 / 7627.9 |
| nf4 | 1 | 92.6 | 1.2 | 92.9 ± 0.9 | 92.6 | 7162.7 / 7618.8 |
| nf4 | 2 | 141.0 | 1.2 | 141.0 ± 0.7 | 70.5 | 7163.8 / 7627.9 |
| packed | 1 | 385.3 | 1.3 | 385.2 ± 1.0 | 385.3 | 3359.1 / 4515.8 |
| packed | 2 | 432.1 | 1.4 | 432.7 ± 1.8 | 216.1 | 3360.9 / 4515.9 |
| nf4_track | 1 | 102.4 | 0.7 | 102.3 ± 0.4 | 102.4 | 7163.8 / 7627.8 |
| nf4_track | 2 | 170.4 | 2.7 | 170.2 ± 2.1 | 85.2 | 7165.6 / 7627.9 |
| packed_track | 1 | 394.3 | 2.0 | 395.1 ± 2.2 | 394.3 | 3360.3 / 4515.9 |
| packed_track | 2 | 489.0 | 13.0 | 487.3 ± 8.5 | 244.5 | 3362.1 / 4515.9 |

## Numerical equivalence (packed vs reference NF4)

- `nf4_vs_packed`: bs=1: max |Δlogit| = 0.000e+00, bs=2: max |Δlogit| = 0.000e+00
- `nf4_track_vs_packed_track`: bs=1: max |Δlogit| = 0.000e+00, bs=2: max |Δlogit| = 0.000e+00
