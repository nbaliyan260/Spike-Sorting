# Week 4. Lupin, TDC 2 and the four-port comparison

2 December 2026 · [Week 4 report (PDF)](presentation/Nazish_Baliyan_TorchBCI_Project_Report.pdf) · [Results slides (PDF)](presentation/Nazish_Baliyan_Thesis_Progress_Final.pdf)

I added Lupin and Tridesclous2 (TDC 2) to TorchBCI and compared them with their original SpikeInterface implementations. Together with [Week 3’s SpyKING CIRCUS 2 and DARTsort ports](../03-first-two-torchbci-ports/README.md), that gives four ports tested on C14 and C46. Each port ran twice on the first 30 seconds and twice on each full recording. The tables cover 32 port runs, including the 16 from Week 3.

## What I added

**Lupin.** I built the loop that fits a spike shape, subtracts it and searches again. The port uses TorchBCI filtering and detection, SpikeInterface’s prototype fitting, clustering and template estimates, and Lupin’s existing scoring and subtraction routines. In all four short runs, the port and original pursuit produced the same events on the first second when they used the same signal and fitted templates. [Lupin module and stage breakdown](repos/torchbci-official/torchbci/lupin/README.md) · [Setup and checks](reports/lupin_port_setup.json)

**TDC 2.** I implemented the detector that selects the strongest nearby peak above threshold and set the order of the fitting passes. I reused the shared filtering and merging code, SpikeInterface’s iterative ISO-SPLIT clustering and its fitting and subtraction code within each pass. In all four short runs, the detector matched the reference over 30 seconds. With shared templates, pursuit matched on the first second. Both Lupin and TDC 2 ran on CPU with motion correction off. [TDC 2 module and stage breakdown](repos/torchbci-official/torchbci/tridesclous2/README.md) · [Setup and checks](reports/tdc2_port_c14_c46.json)

## First 30 seconds

Accuracy measures recovery of the one neuron with known firing times. A spike can match once within 1 ms. Repeatability compares spike times and group assignments across two runs of the same version, on a scale from 0 to 1. Each accuracy pair is run 1 / run 2.

| TorchBCI port | C14 accuracy | C14 repeatability | C46 accuracy | C46 repeatability |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | [36.63% / 36.63%](../03-first-two-torchbci-ports/results/c14_first30s_sc2_port_raw_pair_325093/verified_hpc.json) | 1.0000 | [99.56% / 99.56%](../03-first-two-torchbci-ports/results/c46_first30s_sc2_port_326145/verified_hpc.json) | 1.0000 |
| Lupin | [72.06% / 66.00%](reports/lupin_c14_first30s_original_vs_port_344314.json) | 0.5534 | [99.56% / 99.56%](reports/lupin_c46_first30s_original_vs_port_344315.json) | 0.5718 |
| TDC 2 | [63.76% / 85.32%](reports/tdc2_c14_first30s_original_vs_port_344966.json) | 0.6980 | [98.68% / 99.12%](reports/tdc2_c46_first30s_original_vs_port_344967.json) | 0.7772 |
| DARTsort | [39.02% / 43.05%](../03-first-two-torchbci-ports/results/c14_first30s_dartsort_port_326889/benchmark.json) | 0.6320 | [96.17% / 96.17%](../03-first-two-torchbci-ports/results/c46_first30s_dartsort_port_326890/benchmark.json) | 0.7149 |

## Full C14 results

| Sorter | Original accuracy | Port accuracy | Original repeatability | Port repeatability |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | 49.24% / 44.70% | [39.66% / 39.66%](../03-first-two-torchbci-ports/results/c14_full_sc2_port_325127/verified_hpc.json) | 0.5840 | 1.0000 |
| Lupin | 68.77% / 74.49% | [59.43% / 61.08%](reports/lupin_c14_full_original_vs_port_344318.json) | 0.6206 | 0.5848 |
| TDC 2 | 65.29% / 61.98% | [63.89% / 62.00%](reports/tdc2_c14_full_original_vs_port_344968.json) | 0.6855 | 0.6379 |
| DARTsort | 82.67% / 79.70% | [84.65% / 77.27%](../03-first-two-torchbci-ports/results/c14_full_dartsort_port_326893/benchmark.json) | 0.4993 | 0.5045 |

DARTsort had the highest port accuracy on the known neuron in both runs. Lupin’s port found more of this neuron’s spikes than its original in both runs, but also included more extra spikes. In run 1 the original group had 358 extra spikes and the port group had 2,240. The TDC 2 comparison uses a fresh pair of original runs. [Lupin spike counts](reports/lupin_c14_full_original_vs_port_344318.json) · [TDC 2 original run records](reports/tridesclous2_original_c14_c46_344817.json)

## Full C46 results

| Sorter | Original accuracy | Port accuracy | Original repeatability | Port repeatability |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | 97.00% / 96.90% | [97.13% / 97.13%](../03-first-two-torchbci-ports/results/c46_full_sc2_port_326146/verified_hpc.json) | 0.5824 | 1.0000 |
| Lupin | 97.80% / 97.78% | [97.61% / 97.76%](reports/lupin_c46_full_original_vs_port_344319.json) | 0.5381 | 0.5592 |
| TDC 2 | 97.05% / 97.18% | [96.67% / 96.74%](reports/tdc2_c46_full_original_vs_port_344969.json) | 0.6753 | 0.5748 |
| DARTsort | 86.82% / 93.95% | [94.15% / 94.21%](../03-first-two-torchbci-ports/results/c46_full_dartsort_port_326894/benchmark.json) | 0.4433 | 0.4555 |

Every port scored above 94% on the known neuron in both runs. Lupin scored highest. SpyKING CIRCUS 2 was the only port whose two saved spike-time and group-label arrays matched exactly on this recording.

## How closely did each port match its original?

For each full recording I compared each original run with both port runs. Each range gives the lowest and highest F1 score across those four comparisons. **Spike times** pools all detected spikes and compares their times within one sample. **Paired groups** matches groups one to one and averages the F1 scores for matched pairs.

| Sorter | C14 spike times | C14 paired groups | C46 spike times | C46 paired groups |
|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | 77.49–83.14% | 68.53–78.11% | 79.00–79.94% | 75.69–77.14% |
| Lupin | 83.33–87.58% | 75.33–79.30% | 75.99–86.44% | 67.59–80.23% |
| TDC 2 | 87.29–93.05% | 79.59–86.44% | 83.52–92.29% | 72.89–85.76% |
| DARTsort | 78.93–80.85% | 60.91–62.87% | 76.38–78.62% | 55.54–57.54% |

TDC 2 had the highest minimum spike-time agreement on both full recordings. This measures agreement between implementations across all detected spikes. The accuracy tables use the known firing times of one neuron. [SpyKING CIRCUS 2 and DARTsort pairings](reports/full_c14_c46_original_port_agreement.json) · [Lupin comparisons](reports/lupin_port_setup.json) · [TDC 2 comparisons](reports/tdc2_port_c14_c46.json)

## Code, run records and sources

| Addition | TorchBCI code | Cluster launcher | Original implementation |
|---|---|---|---|
| Lupin | [Module](repos/torchbci-official/torchbci/lupin/) | [Paired CPU runs](scripts/hpc_lupin_port_pair.sbatch) | [SpikeInterface Lupin](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/lupin.py) |
| TDC 2 | [Module](repos/torchbci-official/torchbci/tridesclous2/) | [Paired CPU runs](scripts/hpc_tdc2_port_pair.sbatch) | [SpikeInterface Tridesclous2](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/tridesclous2.py) |

Both originals used SpikeInterface 0.105.4. The shared driver selects the sorter with `--sorter lupin` or `--sorter tdc2`. The public launchers use home-relative paths. The run records use anonymous compute-node labels. [Shared driver](scripts/hpc_sc2_port_pair.py) · [Original–port comparison code](scripts/compare_lupin_port.py) · [Recorded outputs](results/)

**Source versions.** Apply the Week 4 module files over the Week 3 TorchBCI snapshot. The archived module code and shared driver correspond to the later TDC 2 setup. Four files have different checksums in the earlier Lupin setup. These are the shared driver, the shared recording adapter, and Lupin’s clustering and sorter modules. The Lupin setup records the hashes used for those runs. [Week 3 source](../03-first-two-torchbci-ports/README.md) · [Lupin hashes](reports/lupin_port_setup.json) · [TDC 2 hashes](reports/tdc2_port_c14_c46.json)

The C14 and C46 input manifests document the recording parameters and reference firing times. The three SpikeInterface ports follow the stages in Figure 1B of Garcia et al. DARTsort has its own pipeline. [C14 input](../01-seven-sorter-baseline/benchmarks/c14/dataset.json) · [C46 input](../03-first-two-torchbci-ports/benchmarks/c46/dataset.json) · [Dataset](https://doi.org/10.6080/K0J67F4T) · [Pipeline reference](https://doi.org/10.7554/eLife.110588)
