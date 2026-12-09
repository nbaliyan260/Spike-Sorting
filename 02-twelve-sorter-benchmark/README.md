# Week 2. Twelve spike sorters on C14

19 November 2026 · [Week 2 final report (PDF)](presentation/C14_Weekly_Progress_Report_2026-11-19.pdf)

## What I added

I added DARTsort, IronClust, SpikeSift, HDSort and Tridesclous2 to the [seven-sorter C14 baseline](../01-seven-sorter-baseline/README.md). The table brings together two full runs for each sorter, giving 24 reported runs on the same recording. Kilosort4 used the existing TorchBCI implementation. Tridesclous and Tridesclous2 have separate entries because they use different implementations.

## What I measured

C14 contains about 18 minutes of data from 374 connected channels. A separate measurement gives the times of 5,428 spikes from one neuron. After each run, I checked which output group best matched that neuron. A spike could match once within one millisecond. **Accuracy** is the number of matches divided by the total of matched, extra and missed spikes.

**Repeatability** compares the two runs across all output groups. It measures whether spikes appeared at the same times and stayed together. A score of 1 is the highest possible agreement. The saved files also allow an exact comparison of spike times and group labels. [Recording and scoring method](../01-seven-sorter-baseline/implementation/THESIS_IMPLEMENTATION_GUIDE.md)

## Full C14 results

| Sorter | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---:|---:|---:|
| TorchBCI Kilosort4 | 71.08% | 71.08% | 1.0000 |
| Original SpyKING CIRCUS 1.1.0 | 78.69% | 78.69% | 1.0000 |
| HerdingSpikes2 Lightning 0.4.6 | 4.57% | 4.57% | 1.0000 |
| Klusta 3.0.16 / KlustaKwik2 0.2.7 | 41.11% | 41.11% | 1.0000 |
| Original Tridesclous 1.7.0 | 47.53% | 48.06% | 0.6373 |
| SpyKING CIRCUS 2 2025.12 | 49.24% | 44.70% | 0.5840 |
| Lupin 2026.01 | 68.77% | 74.49% | 0.6206 |
| DARTsort 0.5.33 | 82.67% | 79.70% | 0.4993 |
| IronClust 5.9.8 (compiled) | 43.50% | 43.50% | 1.0000 |
| SpikeSift 0.1.1 | 2.50% | 2.50% | 1.0000 |
| HDSort (compiled upstream) | 47.49% | 47.49% | 1.0000 |
| Tridesclous2 2026.01 | 64.37% | 65.42% | 0.7224 |

DARTsort had the highest accuracy on the known neuron in the reported table. Its reported pair was selected after comparing scores. The earlier pair scored 79.79% and 70.68%. Both pairs are available for inspection. SpikeSift illustrates why the two measures matter. It produced exactly the same spike times and labels twice, with 2.50% accuracy on the known neuron. [DARTsort rerun record](reports/dartsort_rerun_295687.json) · [Full results and selection note](reports/c14_full_comparison.json)

## Code and sources for the five additions

The runner reads C14 and calls the sorter. The setup record identifies the software version, source revision or compiled image used. The run record contains both outputs and the measured process times.

| Sorter | Upstream code | C14 runner | Setup | Full run record |
|---|---|---|---|---|
| DARTsort 0.5.33 | [Source](https://github.com/cwindolf/dartsort) | [Run script](scripts/hpc_dartsort_c14.py) | [Setup record](reports/dartsort_setup.json) | [Results](results/c14_full_dartsort_295687/benchmark.json) |
| IronClust 5.9.8 (compiled) | [Source](https://github.com/flatironinstitute/ironclust) | [Run script](scripts/hpc_ironclust_c14.py) | [Setup record](reports/ironclust_setup.json) | [Results](results/c14_full_ironclust_296309/benchmark.json) |
| SpikeSift 0.1.1 | [Source](https://github.com/vasilisgeorgiadis/spikesift) | [Run script](scripts/hpc_spikesift_c14.py) | [Setup record](reports/spikesift_setup.json) | [Results](results/c14_full_spikesift_296783/benchmark.json) |
| HDSort (compiled upstream) | [Source](https://git.bsse.ethz.ch/hima_public/HDsort) | [Run script](scripts/hpc_hdsort_c14.py) | [Setup record](reports/hdsort_setup.json) | [Results](results/c14_full_hdsort_297767/benchmark.json) |
| Tridesclous2 2026.01 | [Source](https://github.com/SpikeInterface/spikeinterface) | [Run script](scripts/hpc_tridesclous2_c14.py) | [Setup record](reports/tridesclous2_setup.json) | [Results](results/c14_full_tridesclous2_300137/benchmark.json) |

The cluster launch scripts use the project folder under `$HOME/frontier_lab`. Adapt the scheduler partition, environment and data paths to the machine running the benchmark. Archived records use shortened paths and anonymized node labels. Historical checksums in the run records refer to the original experiment files. The repository file index gives the hashes of the published copies.

## Files behind the results

- [Benchmark table and per-run counts](reports/C14_BENCHMARK_REPORT.txt) lists matched, extra and missed spikes, compute resources and process times. CPU and GPU runs used different resources, so these times describe the individual runs.
- [Independent checks](reports/repeatability/) record how the saved results were verified. The [scoring code](../01-seven-sorter-baseline/scripts/evaluate_spike_sorting.py) and [tests](../01-seven-sorter-baseline/tests/test_spike_evaluation.py) are shared with Week 1.
- [C14 dataset](https://doi.org/10.6080/K0J67F4T) and [input manifest](../01-seven-sorter-baseline/benchmarks/c14/dataset.json) describe the recording, channel map and known spike times.
- The Week 2 report also covers the short YASS and GEMsort pilots. The [consensus recovery experiment](implementation/consensus_recovery/README.md) explores combining sorter outputs. The 12-sorter table uses individual full-recording runs.
