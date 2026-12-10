# Week 5. Repeatability and CPU/GPU comparisons

**10 December 2026** · [Results by condition](30-run-results/README.md) · [All 330 runs (CSV)](30-run-results/all-runs.csv) · [Original accuracy with error bars](reports/original_four_sorters_c14_accuracy_error_bars.png)

How much does the same sorter change from one run to the next? On full C14, 30 trials were completed per setting. The four selected sorters account for 240 trials. A separate SpikeSift study adds 90. The follow-up port checks on C14 and C46 are reported separately from these 330 trials.

## What changed and what the tests found

| Sorter | Experiment and finding | Evidence |
|---|---|---|
| SpyKING CIRCUS 2 | All 90 original runs used CPU. Mean repeatability rose from 0.600 to 0.681 when noise sampling was fixed. Fixing detection order as well made all 30 outputs identical at 36.97% accuracy. | [Counts behind the accuracy change](reports/sc2_c14_deterministic30_356890/accuracy_count_comparison.json) · [Code differences and stage checks](implementation/spyking-circus2-cpu-comparison/README.md) |
| Lupin | Thirty CPU runs and 30 GPU-scoring runs averaged 21 min 01 s and 15 min 38 s. Accuracy averaged 65.72% and 65.16%. In a separate CPU port test, controlling how examples were sampled and ordered produced identical pairs at 72.54% on C14 and 97.76% on C46. | [Device comparison](reports/lupin_c14_cpu30_358378/cpu_gpu_comparison.json) · [Revised port results](reports/lupin_port_seed42_20261210/summary.json) · [Port code](repos/torchbci-official/torchbci/lupin/) |
| TDC 2 | Across 30 runs per setup, GPU detection added 39 seconds to the full sort with similar accuracy and repeatability. A separate detector-only test matched all 257,153 candidates between devices on identical input. | [Full runs](reports/tdc2_c14_matched_358189/comparison.json) · [Detector check](reports/tdc2_c14_matched_358189/detector.json) |
| DARTsort | All 30 original trials used CPU and GPU together. Mean accuracy was 77.57% and repeatability was 0.5131. A final merge explains the score jump in run 27. In two full C14 port runs, subtraction agreed on 681,445 candidates before the runs learned different shape libraries. | [Original run trace](reports/dartsort_c14_original30_360999/run23_vs_run27_stage_trace.json) · [Port trace](reports/dartsort_port_trace_20261210/archive_comparison.json) |
| SpikeSift | The input checks covered channel order, positions and converted samples. GPU filtering preserved the spike times and labels in all 900 matched cross-device comparisons. Accuracy stayed at 2.50%. | [Input and group checks](reports/SpikeSift_C14_CPU_findings_2026-12-04.txt) · [GPU results](reports/spikesift_c14_30_gpu_351393/summary.json) |

For the SpyKING CIRCUS 2 CPU port, restoring the original filter gave 39.66% accuracy twice on full C14. The later cleanup removed 4,629 extra spikes and lost 598 true matches in the known group. Two fresh C14 runs produced identical results at 54.98%. The final safeguard used each fresh audit with the archived pre-screen event vector. On saved C46 output the known neuron stayed at 97.13%. Whole-recording spike-time agreement on C14 fell slightly after cleanup. [Cleanup method and scope](reports/sc2_port_refinement_20261210/README.md) · [Fresh C14 scores](reports/sc2_port_refinement_20261210/c14_fresh_pair.json)

## Reading the comparisons

Accuracy scores the one neuron with known firing times. Repeatability compares the two outputs across groups. A 30-run condition has 435 distinct run pairs. Error bars show one sample standard deviation. Machine and timing boundaries differ between sorters. The Lupin and TDC 2 full-run comparisons also changed worker settings. SpikeSift’s separate timing test measured 115 seconds on CPU and 75 seconds with GPU filtering.

## Code and sources

- [Experiment scripts](scripts/) and [updated TorchBCI modules](repos/torchbci-official/torchbci/). Apply the numbered updates in order using the root setup notes. The scheduler examples use home-relative project directories. Set your local partition and node constraints when submitting jobs. The optional DARTsort results collector reads SORTING_SSH_HOST, SORTING_REMOTE_DIR and SORTING_SLURM_USER from the environment.
- [Pinned SpyKING CIRCUS 2 source and CPU port](implementation/spyking-circus2-cpu-comparison/README.md), [previous port implementations](../04-four-port-comparison/README.md) and [upstream repository revisions](../upstream-checkouts.tsv).
- [C14 dataset and prior benchmarks](reports/C14_prior_benchmarks.txt). The run tables identify the exact condition, counts and timing scope for each score.
