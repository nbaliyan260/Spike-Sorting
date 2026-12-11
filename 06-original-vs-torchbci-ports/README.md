# From Original Sorters to TorchBCI Ports

We adapted four spike sorters to run in TorchBCI and compared each port with its original on two recordings, C14 and C46. We measured accuracy, repeatability, and runtime.

## Full-recording accuracy and repeatability

**Accuracy** measures how well the sorter recovered one neuron with independently recorded spike times. **Repeatability** measures agreement across all groups in two runs. For the first three updated ports, we also verified that every saved spike time and group label matched between runs.

| Sorter | Recording | Original accuracy | Earlier port accuracy | Updated port accuracy | Repeatability¹ |
|---|---|---:|---:|---:|---|
| SpyKING CIRCUS 2 | C14 | 49.24% / 44.70% | 39.66% / 39.66% | **54.98% / 54.98%** | 0.5840 → 1.0000 → **1.0000** |
| SpyKING CIRCUS 2 | C46 | 97.00% / 96.90% | 97.13% / 97.13% | **97.13% / 97.13%** | 0.5824 → 1.0000 → **1.0000** |
| Lupin | C14 | 68.77% / 74.49% | 59.43% / 61.08% | **72.54% / 72.54%** | 0.6206 → 0.5848 → **1.0000** |
| Lupin | C46 | 97.80% / 97.78% | 97.61% / 97.76% | **97.76% / 97.76%** | 0.5381 → 0.5592 → **1.0000** |
| TDC 2 | C14 | 65.29% / 61.98% | 63.89% / 62.00% | **62.82% / 62.82%** | 0.6855 → 0.6379 → **1.0000** |
| TDC 2 | C46 | 97.05% / 97.18% | 96.67% / 96.74% | **96.67% / 96.67%** | 0.6753 → 0.5748 → **1.0000** |
| DARTsort | C14 | 82.67% / 79.70% | 84.65% / 77.27% | **84.82% / 84.09%** | 0.4993 → 0.5045 → unmeasured² |
| DARTsort | C46 | 86.82% / 93.95% | 94.15% / 94.21% | **94.30% / 94.24%** | 0.4433 → 0.4555 → unmeasured² |

¹ Repeatability reads **original → earlier port → updated port**. Accuracy pairs are run 1 / run 2 except for the DARTsort update.

² DARTsort’s updated scores use the same two fits with their roles reversed. Measuring repeatability of the updated port requires independent two-fit outputs. In a separate controlled **single-fit** test, both C14 runs scored 79.31% and matched exactly. The equivalent C46 test remains open. [DARTsort validation](04-dartsort/evidence/dartsort_consensus_20261210/README.md)

**What changed on C14?** SpyKING CIRCUS 2 gained 15.32 percentage points over the earlier port. Lupin improved in both runs and repeated exactly. TDC 2’s clearest gain was repeatability. A separate experiment on one C14 group scored 64.07% with a prespecified rule and 68.13% with a looser rule. Both rules still need testing on C46. [TDC 2 experiment](03-tdc-2/evidence/tdc2_rival_shapes_20261210/RESULTS.md)

## Original pipelines on full C14 · 240 repeated trials

The table above uses **two original runs per sorter on each recording**. The repeated-run studies below used 30 full-C14 trials per setting, giving 435 pair comparisons within each setting. GPU-assisted timings include the CPU stages. Each time is the mean elapsed time for one run.

| Sorter | Configuration | Runs | Mean accuracy | Mean repeatability | Exact pairs | Mean runtime |
|---|---|---:|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | CPU, usual noise sampling | 30 | 43.44% | 0.6000 | 0 / 435 | 33 min 13 s |
| SpyKING CIRCUS 2 | CPU, noise seed fixed at 42 | 30 | 39.23% | 0.6813 | 0 / 435 | 35 min 12 s |
| SpyKING CIRCUS 2 | CPU, fixed noise seed and deterministic detection | 30 | 36.97% | **1.0000** | **435 / 435** | 28 min 38 s |
| Lupin | CPU | 30 | 65.72% | 0.6044 | 0 / 435 | 21 min 01 s |
| Lupin | GPU template scoring, remaining stages on CPU | 30 | 65.16% | 0.6084 | 0 / 435 | **15 min 38 s** |
| TDC 2 | Original CPU detector | 30 | 64.67% | 0.6633 | 0 / 435 | **7 min 00 s** |
| TDC 2 | GPU detector, remaining stages on CPU | 30 | 64.58% | 0.6627 | 0 / 435 | 7 min 39 s |
| DARTsort | CPU and GPU | 30 | 77.57% | 0.5131 | 0 / 435 | 32 min 18 s |

**Runs per sorter:** SpyKING CIRCUS 2 **90**, Lupin **60**, TDC 2 **60**, and DARTsort **30**. In these configurations, Lupin’s GPU scoring saved **5 min 23 s** per run, while TDC 2’s GPU detector added **39 s** per run. SpyKING CIRCUS 2 ran entirely on CPU. A matched CPU-only timing for DARTsort remains open. [Every trial and timing](../05-repeatability-and-gpu/30-run-results/all-runs.csv) · [Repeatability evidence](../05-repeatability-and-gpu/30-run-results/README.md)

## Updated TorchBCI port runtimes

| Updated port | Hardware | Full C14 | Full C46 | What the timer covered |
|---|---|---|---|---|
| SpyKING CIRCUS 2 | CPU | 106.3 / 102.7 min | 86.5 / 86.0 min | Through the first cleanup screen. The final safeguard ran after the timer stopped. |
| Lupin | CPU | 45 min 44 s / 44 min 39 s | 33 min 34 s / 32 min 14 s | Sorting and export, independently timed for each run. |
| TDC 2 | CPU | 24.7 / 24.9 min | 18.8 / 18.7 min | Sorting, stage tracing and export for each deterministic run. |
| DARTsort | CPU and GPU, final review on CPU | About 66 min for both fits | About 63 min for both fits | Sum of the historical fit times before review. Separately, the controlled C14 single fits took 84 min 12 s and 83 min 15 s each with tracing. |

## Code, figures and run evidence

- [SpyKING CIRCUS 2](01-spyking-circus-2/) — CPU cleanup, accuracy and repeatability checks.
- [Lupin](02-lupin/) — sampling controls, exact CPU repeats and GPU template-scoring results.
- [Tridesclous2 (TDC 2)](03-tdc-2/) — deterministic CPU fits, GPU detection and the C14 rival-shape experiment.
- [DARTsort](04-dartsort/) — single-fit repeatability, two-fit review and replayable outputs.
