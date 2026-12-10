# Week 4 · Lupin, TDC 2 and the four-port comparison

2 December 2026 · [Comparison report (PDF)](presentation/Nazish_Baliyan_TorchBCI_Project_Report.pdf) · [Results slides (PDF)](presentation/Nazish_Baliyan_Thesis_Progress_Final.pdf)

## Overview

Lupin and Tridesclous2 (TDC 2) joined the [two Week 3 ports](../03-first-two-torchbci-ports/README.md). The tables cover 32 port runs in total, including the 16 from Week 3. Each port ran twice on short and full C14 and C46.

## Implementation and stage checks

- **Lupin** fits a spike shape, subtracts it and searches again. The port implements that loop using TorchBCI filtering and detection, SpikeInterface clustering and template fitting, and Lupin’s routines for scoring and subtracting candidates. With the same signal and fitted shapes, the loop matched the original on the first second of all four short tests. [Module](repos/torchbci-official/torchbci/lupin/README.md) · [Checks](reports/lupin_port_setup.json)
- **TDC 2** picks the strongest nearby peak above a threshold. The port implements that detector and sets the order of the fitting passes. It reuses filtering, merging, ISO-SPLIT clustering and the code that fits spikes within each pass. All four short tests matched the original detector over 30 seconds. With shared templates, fitting also matched on the first second. [Module](repos/torchbci-official/torchbci/tridesclous2/README.md) · [Checks](reports/tdc2_port_c14_c46.json)

Both new ports ran on CPU with motion correction off.

## Results

Accuracy pairs list run 1 and run 2 for the known neuron. Repeatability compares all groups across those two runs on a scale from 0 to 1.

### First 30 seconds

| TorchBCI port | C14 accuracy | C14 repeatability | C46 accuracy | C46 repeatability |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | [36.63% / 36.63%](../03-first-two-torchbci-ports/results/c14_first30s_sc2_port_raw_pair_325093/verified_hpc.json) | 1.0000 | [99.56% / 99.56%](../03-first-two-torchbci-ports/results/c46_first30s_sc2_port_326145/verified_hpc.json) | 1.0000 |
| Lupin | [72.06% / 66.00%](reports/lupin_c14_first30s_original_vs_port_344314.json) | 0.5534 | [99.56% / 99.56%](reports/lupin_c46_first30s_original_vs_port_344315.json) | 0.5718 |
| TDC 2 | [63.76% / 85.32%](reports/tdc2_c14_first30s_original_vs_port_344966.json) | 0.6980 | [98.68% / 99.12%](reports/tdc2_c46_first30s_original_vs_port_344967.json) | 0.7772 |
| DARTsort | [39.02% / 43.05%](../03-first-two-torchbci-ports/results/c14_first30s_dartsort_port_326889/benchmark.json) | 0.6320 | [96.17% / 96.17%](../03-first-two-torchbci-ports/results/c46_first30s_dartsort_port_326890/benchmark.json) | 0.7149 |

### Full C14

| Sorter | Original accuracy | Port accuracy | Original repeatability | Port repeatability |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | 49.24% / 44.70% | [39.66% / 39.66%](../03-first-two-torchbci-ports/results/c14_full_sc2_port_325127/verified_hpc.json) | 0.5840 | 1.0000 |
| Lupin | 68.77% / 74.49% | [59.43% / 61.08%](reports/lupin_c14_full_original_vs_port_344318.json) | 0.6206 | 0.5848 |
| TDC 2 | 65.29% / 61.98% | [63.89% / 62.00%](reports/tdc2_c14_full_original_vs_port_344968.json) | 0.6855 | 0.6379 |
| DARTsort | 82.67% / 79.70% | [84.65% / 77.27%](../03-first-two-torchbci-ports/results/c14_full_dartsort_port_326893/benchmark.json) | 0.4993 | 0.5045 |

DARTsort had the highest port accuracy in both runs. Lupin’s port recovered more known spikes than its original but also included more extras. In the first run, the extra spikes rose from 358 to 2,240. TDC 2 uses a fresh original pair for this comparison. [Lupin counts](reports/lupin_c14_full_original_vs_port_344318.json) · [TDC 2 runs](reports/tridesclous2_original_c14_c46_344817.json)

### Full C46

| Sorter | Original accuracy | Port accuracy | Original repeatability | Port repeatability |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | 97.00% / 96.90% | [97.13% / 97.13%](../03-first-two-torchbci-ports/results/c46_full_sc2_port_326146/verified_hpc.json) | 0.5824 | 1.0000 |
| Lupin | 97.80% / 97.78% | [97.61% / 97.76%](reports/lupin_c46_full_original_vs_port_344319.json) | 0.5381 | 0.5592 |
| TDC 2 | 97.05% / 97.18% | [96.67% / 96.74%](reports/tdc2_c46_full_original_vs_port_344969.json) | 0.6753 | 0.5748 |
| DARTsort | 86.82% / 93.95% | [94.15% / 94.21%](../03-first-two-torchbci-ports/results/c46_full_dartsort_port_326894/benchmark.json) | 0.4433 | 0.4555 |

All four ports scored above 94% on the known neuron in both runs. Lupin scored highest. Only SpyKING CIRCUS 2 saved exactly the same spike times and group labels twice.

### Agreement between original and port

Each original run was compared with each port run. The ranges show the lowest and highest F1 across those four comparisons. Spike-time F1 pools all groups and allows one sample of timing difference. Paired-group F1 averages agreement within groups matched one to one.

| Sorter | C14 spike times | C14 paired groups | C46 spike times | C46 paired groups |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | 77.49–83.14% | 68.53–78.11% | 79.00–79.94% | 75.69–77.14% |
| Lupin | 83.33–87.58% | 75.33–79.30% | 75.99–86.44% | 67.59–80.23% |
| TDC 2 | 87.29–93.05% | 79.59–86.44% | 83.52–92.29% | 72.89–85.76% |
| DARTsort | 78.93–80.85% | 60.91–62.87% | 76.38–78.62% | 55.54–57.54% |

TDC 2 had the highest minimum spike-time agreement on both full recordings. On C46, SpyKING CIRCUS 2 shows why the comparison matters. Both versions scored about 97% on the known neuron, while agreement across all detected spike times was 79–80%. [SpyKING CIRCUS 2 and DARTsort pairings](reports/full_c14_c46_original_port_agreement.json) · [Lupin checks](reports/lupin_port_setup.json) · [TDC 2 checks](reports/tdc2_port_c14_c46.json)

## Code and sources

| Addition | TorchBCI code | Cluster launcher | Original implementation |
|---|---|---|---|
| Lupin | [Module](repos/torchbci-official/torchbci/lupin/) | [Paired CPU runs](scripts/hpc_lupin_port_pair.sbatch) | [SpikeInterface Lupin](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/lupin.py) |
| TDC 2 | [Module](repos/torchbci-official/torchbci/tridesclous2/) | [Paired CPU runs](scripts/hpc_tdc2_port_pair.sbatch) | [SpikeInterface Tridesclous2](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/tridesclous2.py) |

Both originals used SpikeInterface 0.105.4. The [shared driver](scripts/hpc_sc2_port_pair.py) accepts `--sorter lupin` or `--sorter tdc2`. Apply the Week 4 modules over the Week 3 snapshot. The archived files match the later TDC 2 setup. Four files differed in the earlier Lupin setup: the shared driver, the recording adapter, and Lupin’s clustering and sorter modules. Exact hashes are in the [Lupin setup record](reports/lupin_port_setup.json).

[Comparison code](scripts/compare_lupin_port.py) · [Recorded outputs](results/) · [C14 input](../01-seven-sorter-baseline/benchmarks/c14/dataset.json) · [C46 input](../03-first-two-torchbci-ports/benchmarks/c46/dataset.json) · [Pipeline reference, Figure 1B](https://doi.org/10.7554/eLife.110588)
