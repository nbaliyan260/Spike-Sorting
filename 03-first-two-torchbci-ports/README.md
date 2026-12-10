# Week 3 · SpyKING CIRCUS 2 and DARTsort in TorchBCI

26 November 2026 · [Port comparison report (PDF)](presentation/Nazish_week3_Report_2026-11-26.pdf)

## Overview

These were the first two TorchBCI ports tested against the [C14 benchmark](../02-twelve-sorter-benchmark/README.md). Each port ran twice on the first 30 seconds and twice on the full length of C14 and C46, for 16 port runs. Separate checks gave individual stages the same inputs in both implementations.

## Implementation and stage checks

### SpyKING CIRCUS 2

The CPU port adapts filtering and peak detection and connects them to motion correction, grouping, template matching and merging. It reuses the motion solver and HDBSCAN clustering. On short C14, measuring background noise after motion correction made all 19,231 candidate spikes match the original in both time and channel. [Port modules](repos/torchbci-official/torchbci/spykingcircus2/) · [Detection check](reports/spykingcircus2_port_detection_325021.json)

### DARTsort

The port adapts referencing, scaling, candidate detection, coarse template matching and duplicate handling. It reuses DARTsort’s denoisers, motion estimation, clustering and fine matching. Runs used four CPU workers and one RTX 5000 Ada GPU. When the two versions shared fitted models, their detection and matching events agreed on both 30-second recordings. [Port modules](repos/torchbci-official/torchbci/dartsort/README.md) · [C14 check](reports/dartsort_port_c14_fitted_326922_0.json) · [C46 check](reports/dartsort_port_c46_fitted_326923_0.json)

## Results

Each row covers two independent port runs. Accuracy scores one known neuron. Repeatability compares all output groups.

| TorchBCI port | Recording and duration | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---|---:|---:|---:|
| SpyKING CIRCUS 2 | [C14 · 30 seconds](reports/spykingcircus2_port_raw_pair_325093.json) | 36.63% | 36.63% | 1.0000 |
| SpyKING CIRCUS 2 | [C46 · 30 seconds](reports/spykingcircus2_port_c46_first30s_326145.json) | 99.56% | 99.56% | 1.0000 |
| SpyKING CIRCUS 2 | [C14 · Full recording](reports/spykingcircus2_port_full_325127.json) | 39.66% | 39.66% | 1.0000 |
| SpyKING CIRCUS 2 | [C46 · Full recording](reports/spykingcircus2_port_c46_full_326146.json) | 97.13% | 97.13% | 1.0000 |
| DARTsort | [C14 · 30 seconds](reports/dartsort_port_c14_first30s_326889.json) | 39.02% | 43.05% | 0.6320 |
| DARTsort | [C46 · 30 seconds](reports/dartsort_port_c46_first30s_326890.json) | 96.17% | 96.17% | 0.7149 |
| DARTsort | [C14 · Full recording](reports/dartsort_port_c14_full_326893.json) | 84.65% | 77.27% | 0.5045 |
| DARTsort | [C46 · Full recording](reports/dartsort_port_c46_full_326894.json) | 94.15% | 94.21% | 0.4555 |

On full C14, SpyKING CIRCUS 2 scored 39.66% twice in the port, compared with 49.24% and 44.70% in the original. The port’s best group included 7,280 extra spikes on C14 and just 27 on C46. Each port pair reproduced the saved times and labels exactly. [C14 originals](../02-twelve-sorter-benchmark/reports/c14_full_comparison.json) · [C46 comparison](reports/sc2_c46_original_vs_port_330391.json)

On full C14, one DARTsort port run scored above the reported original pair and one scored below it. On full C46, port accuracy was 94.15% and 94.21%, compared with 86.82% and 93.95% for the original. [Original C14 pair and selection details](../02-twelve-sorter-benchmark/README.md) · [C46 comparison](reports/dartsort_c46_original_vs_port_329162.json)

## Code and sources

| Sorter | Original implementation | TorchBCI drivers | Verification |
|---|---|---|---|
| SpyKING CIRCUS 2 | [SpikeInterface 0.105.4](https://github.com/SpikeInterface/spikeinterface) | [C14 CPU driver](reference-drivers/c14/hpc_sc2_port_pair.py) · [C46 CPU driver](reference-drivers/c46/hpc_sc2_port_pair.py) | [Pair checks](scripts/verify_sc2_port_pair.py) |
| DARTsort | [DARTsort 0.5.33](https://github.com/cwindolf/dartsort/tree/e16ac402a0c5bbb4ca63ecbfc368905da7a1eafd) | [TorchBCI driver](scripts/hpc_dartsort_port.py) · [Original driver](scripts/run_upstream_dartsort_paired.py) | [Pair checks](scripts/verify_dartsort_port_pair.py) · [Fitted-stage replay](scripts/replay_dartsort_fitted_stages.py) |

The archived port modules and tests correspond to TorchBCI commit `07e304e`. Use the complete checkout for shared modules and the recording-specific drivers above for C14 and C46. [TorchBCI revision](https://github.com/MBZUAI-Spike-Sorting/torchbci/tree/07e304e3c3168e0bfcce237ca919a0bd55d9a639) · [Port tests](repos/torchbci-official/tests/) · [License](repos/torchbci-official/LICENSE)

[C14 input](../01-seven-sorter-baseline/benchmarks/c14/dataset.json) · [C46 input](benchmarks/c46/dataset.json) · [Dataset](https://doi.org/10.6080/K0J67F4T) · [SpyKING CIRCUS 2 pipeline, Figure 1B](https://doi.org/10.7554/eLife.110588)
