# Week 1 · Seven-sorter C14 baseline

12 November 2026 · [Benchmark report (PDF)](presentation/Spike_Sorting_Benchmark_Prog.pdf)

## Overview

Seven sorters processed the same full C14 recording twice, giving 14 runs. The goal was to establish how accurately each sorter recovered one known neuron and how closely its two outputs agreed.

## Experiment

1. Check the scoring code on simulated MEArec data, where the true spike times are known.
2. Read C14 at 30 kHz and select the 374 connected channels from the 384-channel file. The recording lasts about 18 minutes.
3. Run each sorter twice with the same settings and save its spike times and group labels. Kilosort4 used the existing TorchBCI implementation. The other six used their reference implementations.
4. Score each run against the 5,428 known firing times. Each detected spike can match one known spike within 1 ms. Compare the two runs across all groups for repeatability.

## Results

| Sorter | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---:|---:|---:|
| Kilosort4 (TorchBCI) | 71.08% | 71.08% | 1.0000 |
| SpyKING CIRCUS 1.1.0 | 78.69% | 78.69% | 1.0000 |
| HerdingSpikes2 Lightning | 4.57% | 4.57% | 1.0000 |
| Klusta | 41.11% | 41.11% | 1.0000 |
| Tridesclous | 47.53% | 48.06% | 0.6373 |
| SpyKING CIRCUS 2 | 49.24% | 44.70% | 0.5840 |
| Lupin | 68.77% | 74.49% | 0.6206 |

SpyKING CIRCUS 1.1.0 and HerdingSpikes2 both saved exactly the same times and labels twice. Their accuracy on the known neuron was 78.69% and 4.57%, respectively. This is why subsequent comparisons report both measures.

## Code, data and sources

- [Implementation guide](implementation/THESIS_IMPLEMENTATION_GUIDE.md) pairs each original source with its C14 run script.
- [Input manifest](benchmarks/c14/dataset.json) and [acquisition checks](reports/c14_acquisition.json) describe the recording and channel map.
- [Scoring code](scripts/evaluate_spike_sorting.py) and [tests](tests/test_spike_evaluation.py) define and check the matching rules.
- [Saved results](results/) and [verification reports](reports/) contain the evidence behind the table. The [Kilosort4 verification](reports/kilosort4_c14_full_verification.json) gives a worked example with matched, extra and missed spikes.
