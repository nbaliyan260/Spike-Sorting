# Week 5 repeated runs on full C14

The four ported sorters account for 240 runs across eight conditions. The separate SpikeSift study adds 90 runs across three conditions. Each condition has 30 completed runs. The [per-run table](all-runs.csv) includes every score, its matched, extra and missed spike counts, measured runtime, job ID and source table.

Accuracy measures recovery of the one neuron with 5,428 known spikes. SD is the sample standard deviation in percentage points. Mean repeatability uses all 435 pairs of runs within a condition. Exact pairs count saved outputs that matched according to that study’s definition. A GPU condition name identifies the step that ran on the GPU.

## Four ported sorters

| Sorter | Condition | Runs | Mean accuracy | SD (pp) | Mean repeatability | Exact pairs / 435 | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| SpyKING CIRCUS 2 | CPU, usual noise sampling | 30 | 43.44% | 6.78 | 0.6000 | 0 | [Runs](../reports/sc2_c14_calibration_351441/accuracy_by_run.csv) · [Summary](../reports/sc2_c14_calibration_351441/summary.json) |
| SpyKING CIRCUS 2 | CPU, noise sampling seed 42 | 30 | 39.23% | 4.21 | 0.6813 | 0 | [Runs](../reports/sc2_c14_calibration_351441/accuracy_by_run.csv) · [Summary](../reports/sc2_c14_calibration_351441/summary.json) |
| SpyKING CIRCUS 2 | CPU, fixed noise seed and deterministic detection | 30 | 36.97% | 0.00 | 1.0000 | 435 | [Runs](../reports/sc2_c14_deterministic30_356890/runs.csv) · [Summary](../reports/sc2_c14_deterministic30_356890/summary.json) |
| Lupin | CPU | 30 | 65.72% | 5.80 | 0.6044 | 0 | [Runs](../reports/lupin_c14_cpu30_358378/per_run.csv) · [Summary](../reports/lupin_c14_cpu30_358378/summary.json) |
| Lupin | GPU template scoring | 30 | 65.16% | 6.86 | 0.6084 | 0 | [Runs](../reports/lupin_c14_gpu30_358482/per_run.csv) · [Summary](../reports/lupin_c14_gpu30_358482/summary.json) |
| TDC 2 | CPU detection | 30 | 64.67% | 1.43 | 0.6633 | 0 | [Runs](../reports/tdc2_c14_matched_358189/per_run.csv) · [Summary](../reports/tdc2_c14_matched_358189/summary.json) |
| TDC 2 | GPU detection | 30 | 64.58% | 3.89 | 0.6627 | 0 | [Runs](../reports/tdc2_c14_gpu_30_356852/per_run.csv) · [Summary](../reports/tdc2_c14_gpu_30_356852/summary.json) |
| DARTsort | Original CPU + GPU | 30 | 77.57% | 4.78 | 0.5131 | 0 | [Runs](../reports/dartsort_c14_original30_360999/per_run.csv) · [Summary](../reports/dartsort_c14_original30_360999/summary.json) |

## Additional SpikeSift study

| Sorter | Condition | Runs | Mean accuracy | SD (pp) | Mean repeatability | Exact pairs / 435 | Evidence |
|---|---|---:|---:|---:|---:|---:|---|
| SpikeSift | CPU initial study | 30 | 2.50% | 0.00 | 1.0000 | 435 | [Runs](../reports/spikesift_c14_30_cpu_351348/accuracy_by_run.csv) · [Summary](../reports/spikesift_c14_30_cpu_351348/summary.json) |
| SpikeSift | CPU matched control | 30 | 2.50% | 0.00 | 1.0000 | 435 | [Runs](../reports/spikesift_c14_30_cpu_351397/accuracy_by_run.csv) · [Summary](../reports/spikesift_c14_30_cpu_351397/summary.json) |
| SpikeSift | GPU bandpass filter | 30 | 2.50% | 0.00 | 1.0000 | 435 | [Runs](../reports/spikesift_c14_30_gpu_351393/accuracy_by_run.csv) · [Summary](../reports/spikesift_c14_30_gpu_351393/summary.json) |

The two SpyKING CIRCUS 2 noise-sampling conditions share a source CSV. Its condition column distinguishes them. The SpikeSift matched CPU control and GPU run used the same node. SpikeSift runtimes were measured during concurrent execution. Timing boundaries differ between studies.

DARTsort completed all 30 trials and all 435 comparisons. Its [per-pair scores](../reports/dartsort_c14_original30_360999/pairs.csv) and [stage comparison for runs 23 and 27](../reports/dartsort_c14_original30_360999/run23_vs_run27_stage_trace.json) are archived alongside the final summary.
