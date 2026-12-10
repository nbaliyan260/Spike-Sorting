# Week 2 · Twelve-sorter C14 benchmark

19 November 2026 · [Benchmark report (PDF)](presentation/C14_Weekly_Progress_Report_2026-11-19.pdf)

## Overview

DARTsort, IronClust, SpikeSift, HDSort and Tridesclous2 joined the [seven-sorter baseline](../01-seven-sorter-baseline/README.md). The table covers 24 reported full C14 runs. The Week 1 scores carry forward, including the existing TorchBCI Kilosort4 baseline. Tridesclous and Tridesclous2 are separate implementations.

## Experiment

Each added sorter ran twice on the same 374 connected channels. Accuracy measures recovery of one neuron with 5,428 known spikes. Repeatability measures agreement between the two runs across all groups. The input and scoring rules stayed the same across the benchmark. [Recording and scoring methods](../01-seven-sorter-baseline/implementation/THESIS_IMPLEMENTATION_GUIDE.md)

## Results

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

DARTsort had the highest reported accuracy on this neuron. Its reported pair was selected after reviewing the scores. The earlier pair scored 79.79% and 70.68%. SpikeSift reproduced its saved output exactly, including the errors that gave it 2.50% accuracy both times. [DARTsort rerun record](reports/dartsort_rerun_295687.json) · [Full comparison and selection note](reports/c14_full_comparison.json)

## Code and sources

| Sorter | Upstream code | C14 runner | Setup | Full run record |
|---|---|---|---|---|
| DARTsort 0.5.33 | [Source](https://github.com/cwindolf/dartsort) | [Run script](scripts/hpc_dartsort_c14.py) | [Setup record](reports/dartsort_setup.json) | [Results](results/c14_full_dartsort_295687/benchmark.json) |
| IronClust 5.9.8 (compiled) | [Source](https://github.com/flatironinstitute/ironclust) | [Run script](scripts/hpc_ironclust_c14.py) | [Setup record](reports/ironclust_setup.json) | [Results](results/c14_full_ironclust_296309/benchmark.json) |
| SpikeSift 0.1.1 | [Source](https://github.com/vasilisgeorgiadis/spikesift) | [Run script](scripts/hpc_spikesift_c14.py) | [Setup record](reports/spikesift_setup.json) | [Results](results/c14_full_spikesift_296783/benchmark.json) |
| HDSort (compiled upstream) | [Source](https://git.bsse.ethz.ch/hima_public/HDsort) | [Run script](scripts/hpc_hdsort_c14.py) | [Setup record](reports/hdsort_setup.json) | [Results](results/c14_full_hdsort_297767/benchmark.json) |
| Tridesclous2 2026.01 | [Source](https://github.com/SpikeInterface/spikeinterface) | [Run script](scripts/hpc_tridesclous2_c14.py) | [Setup record](reports/tridesclous2_setup.json) | [Results](results/c14_full_tridesclous2_300137/benchmark.json) |

The launchers assume a project directory under `$HOME/frontier_lab`. Set the environment, input paths and scheduler options for the target machine. The [per-run report](reports/C14_BENCHMARK_REPORT.txt) includes the worker resources and process times used in each run.

[Independent repeatability checks](reports/repeatability/) · [Scoring tests](../01-seven-sorter-baseline/tests/test_spike_evaluation.py) · [C14 input](../01-seven-sorter-baseline/benchmarks/c14/dataset.json)

The report also covers short YASS and GEMsort pilots. A [separate consensus experiment](implementation/consensus_recovery/README.md) explores combining sorter outputs.
