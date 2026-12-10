# Week 5 · Repeatability and CPU/GPU comparisons

10 December 2026 · [All 330 runs (CSV)](30-run-results/all-runs.csv) · [Results by setting](30-run-results/README.md) · [Accuracy plot with error bars](reports/original_four_sorters_c14_accuracy_error_bars.png)

## Overview

Each setting ran 30 times on full C14 to measure how much accuracy and repeatability varied. The four selected sorters account for 240 trials. A separate SpikeSift study adds 90. Follow-up checks on the TorchBCI ports are reported below, outside those 330 trials.

## Repeated-run results

| Sorter | What ran | Finding on full C14 |
|---|---|---|
| SpyKING CIRCUS 2 | 30 CPU runs each with usual noise sampling, fixed noise samples, and fixed samples plus fixed detection order | Mean repeatability rose from 0.600 to 0.681 to 1.000. Mean accuracy fell from 43.44% to 39.23% to 36.97%. In the last setting all 30 runs reproduced the same errors. |
| Lupin | 30 CPU runs and 30 with template scoring on GPU | Average full-run time fell from 21 min 01 s to 15 min 38 s. Mean accuracy was 65.72% and 65.16%. Repeatability was 0.6044 and 0.6084. |
| TDC 2 | 30 runs with CPU detection and 30 with GPU detection | The GPU setup took 39 s longer per full run. Accuracy was 64.67% on CPU and 64.58% with GPU detection. Repeatability was 0.6633 and 0.6627. |
| DARTsort | 30 original runs, each using CPU and GPU together | Mean accuracy was 77.57% and mean repeatability was 0.5131. A final merge explains the score jump in run 27. |
| SpikeSift | 30 initial CPU runs, 30 CPU controls and 30 with GPU filtering | All 900 comparisons of matched CPU and GPU runs gave identical times and labels. Accuracy stayed at 2.50%. A separate timing test measured 115 s on CPU and 75 s with GPU filtering. |

Each 30-run setting gives 435 distinct pairs. Error bars show one sample standard deviation in accuracy. Lupin and TDC 2 used different worker settings in their CPU and GPU configurations. Their full-run times describe those configurations. A separate TDC 2 check used the same detector code and input on both devices and matched all 257,153 candidates. [Lupin configuration comparison](reports/lupin_c14_cpu30_358378/cpu_gpu_comparison.json) · [TDC 2 full runs](reports/tdc2_c14_matched_358189/comparison.json) · [Detector check](reports/tdc2_c14_matched_358189/detector.json)

## Port validation

### SpyKING CIRCUS 2 on full C14 and C46

Each cell shows accuracy for **run 1 / run 2** on the one neuron with known firing times in that recording. The original column uses two runs of the SpikeInterface sorter on each full recording. The earlier and updated columns use the TorchBCI CPU port with the optional cleanup off and on, respectively.

| Full recording | Original sorter | Earlier TorchBCI port | Updated TorchBCI port |
|---|---:|---:|---:|
| C14 | 49.24% / 44.70% | 39.66% / 39.66% | 54.98% / 54.98% |
| C46 | 97.00% / 96.90% | 97.13% / 97.13% | 97.13% / 97.13% |

On **C14**, the cleanup raised accuracy by **15.32 percentage points** over the earlier port. It removed 4,629 extra spikes from the known neuron's group and lost 598 real matches. On **C46**, the group kept all 6,634 matches, 27 extra spikes and 169 misses. On each recording the two updated runs returned identical spike times and group labels across the full output.

Restoring the original filter alone had previously left C14 at 39.66% in both runs. Across all C14 spikes, timing agreement with the two original runs fell from 77.49–83.14% to 75.42–80.58% after cleanup. [Filter and implementation checks](implementation/spyking-circus2-cpu-comparison/README.md) · [Whole-recording timing comparison](reports/sc2_port_refinement_20261210/c14_whole_output_overlap.json)

[Original C14 runs](../01-seven-sorter-baseline/reports/spykingcircus2_c14_full_292575_local_verification.json) · [Original C46 runs](../03-first-two-torchbci-ports/reports/sc2_c46_original_vs_port_330391.json) · [Updated C14 runs](reports/sc2_port_refinement_20261210/c14_fresh_pair.json) · [Updated C46 runs](reports/sc2_port_refinement_20261210/c46_fresh_pair.json) · [Cleanup method and code](reports/sc2_port_refinement_20261210/README.md)

### Lupin and DARTsort

- **Lupin.** Fixing how the CPU port sampled and ordered its examples produced identical outputs in two fresh runs per recording. Both C14 runs scored 72.54% and both C46 runs scored 97.76%. [Revised port](repos/torchbci-official/torchbci/lupin/) · [Validation results](reports/lupin_port_seed42_20261210/summary.json)
- **DARTsort.** Two full C14 port runs began with the same 681,445 candidate spikes, then learned different sets of spike shapes. The stage records show where the saved outputs differ. The first grouping decision that caused the difference remains open. [Port trace](reports/dartsort_port_trace_20261210/archive_comparison.json) · [Original runs 23 and 27](reports/dartsort_c14_original30_360999/run23_vs_run27_stage_trace.json)

## Code, data and sources

- [Experiment scripts](scripts/) and [updated TorchBCI modules](repos/torchbci-official/torchbci/) build on the [Week 4 snapshot](../04-four-port-comparison/README.md). Set your Slurm partition and node constraints when submitting jobs. The optional DARTsort collector reads `SORTING_SSH_HOST`, `SORTING_REMOTE_DIR` and `SORTING_SLURM_USER`.
- [SpyKING CIRCUS 2 spike counts](reports/sc2_c14_deterministic30_356890/accuracy_count_comparison.json) show the arithmetic behind the change in accuracy.
- [SpikeSift input and group checks](reports/SpikeSift_C14_CPU_findings_2026-12-04.txt) and [GPU results](reports/spikesift_c14_30_gpu_351393/summary.json) document its separate follow-up.
- [C14 input and prior benchmarks](reports/C14_prior_benchmarks.txt) · [Upstream revisions](../upstream-checkouts.tsv).
