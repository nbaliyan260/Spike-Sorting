# Week 3. SpyKING CIRCUS 2 and DARTsort in TorchBCI

26 November 2026 · [Week 3 final report (PDF)](presentation/Nazish_week3_Report_2026-11-26.pdf)

## What I added

I moved two sorters from the [Week 2 C14 benchmark](../02-twelve-sorter-benchmark/README.md) into TorchBCI. I ran each port twice on the first 30 seconds and twice on the full length of both C14 and C46. That gave 16 port runs. I also compared individual stages with the original code to see which changes affected the output.

### SpyKING CIRCUS 2

I adapted the filtering and peak detection, then connected motion correction, clustering, template matching and merging in a CPU pipeline. I reused SpikeInterface routines for parts of those stages, including the motion solver and HDBSCAN clustering. On the first 30 seconds of C14, calibrating the detector on the motion-corrected signal made all 19,231 candidate spikes agree with the reference in both time and channel. [Port modules](repos/torchbci-official/torchbci/spykingcircus2/) · [Detection check](reports/spykingcircus2_port_detection_325021.json)

### DARTsort

I adapted signal referencing and scaling, candidate detection, coarse template matching and duplicate handling. I connected those steps to DARTsort’s denoisers, motion estimation, clustering and fine matching. The benchmark used four CPU workers and one RTX 5000 Ada GPU. On both 30-second recordings, the port and the original produced the same detection and matching events when given the same fitted models. The table below shows what happened when the port fitted its own models on each run. [Code and stage breakdown](repos/torchbci-official/torchbci/dartsort/README.md) · [C14 shared-model check](reports/dartsort_port_c14_fitted_326922_0.json) · [C46 shared-model check](reports/dartsort_port_c46_fitted_326923_0.json)

## Port results on C14 and C46

**Accuracy** measures how well one group recovered the known neuron's spikes, allowing one millisecond for a match. **Repeatability** compares the two port runs across all spike times and groups. Each recording link opens its saved result.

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

### How the full runs compared with the originals

SpyKING CIRCUS 2 produced identical saved spike times and labels in each of its four port pairs. On full C14, the port scored 39.66% twice. The original scored 49.24% and 44.70%. The port’s best group contained 7,280 extra spikes on C14 and 27 on C46. On full C46, both implementations scored about 97% on the known neuron. [Original C14 runs](../02-twelve-sorter-benchmark/reports/c14_full_comparison.json) · [C46 comparison](reports/sc2_c46_original_vs_port_330391.json)

On full C14, DARTsort’s port scored 84.65% and 77.27%, spanning the original’s reported 82.67% and 79.70%. On full C46, the port scored 94.15% and 94.21%, and the original scored 86.82% and 93.95%. Two runs show how much these scores varied in this experiment. [Week 2 original pair and selection details](../02-twelve-sorter-benchmark/README.md) · [C46 comparison](reports/dartsort_c46_original_vs_port_329162.json)

## Code I ran and sources

| Sorter | Original implementation | TorchBCI drivers | Verification |
|---|---|---|---|
| SpyKING CIRCUS 2 | [SpikeInterface 0.105.4](https://github.com/SpikeInterface/spikeinterface) | [C14 CPU driver](reference-drivers/c14/hpc_sc2_port_pair.py) · [C46 CPU driver](reference-drivers/c46/hpc_sc2_port_pair.py) | [Pair checks](scripts/verify_sc2_port_pair.py) |
| DARTsort | [DARTsort 0.5.33](https://github.com/cwindolf/dartsort/tree/e16ac402a0c5bbb4ca63ecbfc368905da7a1eafd) | [TorchBCI driver](scripts/hpc_dartsort_port.py) · [Original driver](scripts/run_upstream_dartsort_paired.py) | [Pair checks](scripts/verify_dartsort_port_pair.py) · [Fitted-stage replay](scripts/replay_dartsort_fitted_stages.py) |

The two module trees and their tests are from TorchBCI commit `07e304e`. The archive includes the port-specific files. Use the complete TorchBCI checkout for shared modules. The two SpyKING CIRCUS 2 driver copies correspond to the scripts used for C14 and C46. Cluster launchers use paths under `$HOME`, and the published records use anonymous compute-node labels. [TorchBCI source revision](https://github.com/MBZUAI-Spike-Sorting/torchbci/tree/07e304e3c3168e0bfcce237ca919a0bd55d9a639) · [Port tests](repos/torchbci-official/tests/) · [License](repos/torchbci-official/LICENSE)

The input manifests document the paired recordings and reference spike times. Figure 1B in Garcia et al. describes the SpyKING CIRCUS 2 pipeline shown in the report. [C14 input](../01-seven-sorter-baseline/benchmarks/c14/dataset.json) · [C46 input](benchmarks/c46/dataset.json) · [Dataset reference](https://doi.org/10.6080/K0J67F4T) · [Figure 1B](https://doi.org/10.7554/eLife.110588)
