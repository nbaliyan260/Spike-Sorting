# From Original Sorters to TorchBCI Ports

We adapted four spike sorters to run in TorchBCI and compared each port with its original on two recordings, C14 and C46. We measured accuracy, repeatability, and runtime.

## Full-recording accuracy

Accuracy measures how well the sorter recovered the one neuron with independently recorded spike times. Each cell shows **run 1 / run 2**. For the DARTsort review, the two scores use the same fits with their roles reversed.

### C14

| Sorter | Original | Earlier TorchBCI port | Updated TorchBCI port |
| :--- | ---: | ---: | ---: |
| SpyKING CIRCUS 2 | 49.24% / 44.70% | 39.66% / 39.66% | **54.98% / 54.98%** |
| Lupin | 68.77% / 74.49% | 59.43% / 61.08% | **72.54% / 72.54%** |
| TDC 2 | 65.29% / 61.98% | 63.89% / 62.00% | **62.82% / 62.82%** |
| DARTsort | 82.67% / 79.70% | 84.65% / 77.27% | **84.82% / 84.09%** |

### C46

| Sorter | Original | Earlier TorchBCI port | Updated TorchBCI port |
| :--- | ---: | ---: | ---: |
| SpyKING CIRCUS 2 | 97.00% / 96.90% | 97.13% / 97.13% | **97.13% / 97.13%** |
| Lupin | 97.80% / 97.78% | 97.61% / 97.76% | **97.76% / 97.76%** |
| TDC 2 | 97.05% / 97.18% | 96.67% / 96.74% | **96.67% / 96.67%** |
| DARTsort | 86.82% / 93.95% | 94.15% / 94.21% | **94.30% / 94.24%** |

## Full-recording repeatability

Repeatability measures agreement across all spike groups between two runs. For SpyKING CIRCUS 2, Lupin and TDC 2, the updated runs also matched exactly on every saved spike time and group label on both recordings.

| Sorter | Recording | Original | Earlier port | Updated port |
| :--- | :--- | ---: | ---: | ---: |
| SpyKING CIRCUS 2 | C14 | 0.5840 | 1.0000 | **1.0000** |
| SpyKING CIRCUS 2 | C46 | 0.5824 | 1.0000 | **1.0000** |
| Lupin | C14 | 0.6206 | 0.5848 | **1.0000** |
| Lupin | C46 | 0.5381 | 0.5592 | **1.0000** |
| TDC 2 | C14 | 0.6855 | 0.6379 | **1.0000** |
| TDC 2 | C46 | 0.6753 | 0.5748 | **1.0000** |
| DARTsort | C14 | 0.4993 | 0.5045 | Unmeasured |
| DARTsort | C46 | 0.4433 | 0.4555 | Unmeasured |

DARTsort’s updated scores use the same two fits with their roles reversed. Measuring repeatability of the updated port requires independent two-fit outputs. In a separate controlled **single-fit** test, both C14 runs scored 79.31% and matched exactly. The equivalent C46 test remains open. [DARTsort validation](04-dartsort/evidence/dartsort_consensus_20261210/README.md)

**What changedon C14?** SpyKING CIRCUS 2 gained 15.32 percentage points over the earlier port. Lupin improved in both runs and repeated exactly. TDC 2’s clearest gain was repeatability. A separate experiment on one C14 group scored 64.07% with a prespecified rule and 68.13% with a looser rule. Both rules still need testing on C46. [TDC 2 experiment](03-tdc-2/evidence/tdc2_rival_shapes_20261210/RESULTS.md)

## Original pipelines on full C14

The full-recording comparison above used two original runs per sorter on each recording. The separate benchmark below covered **240 full-C14 runs**. Each row summarizes **30 runs** and **435 pair comparisons**. GPU-assisted runtimes include all CPU stages.

| Sorter | Setting | Mean accuracy | Mean repeatability | Exact pairs¹ | Mean time² |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SpyKING CIRCUS 2 | CPU · usual sampling | 43.44% | 0.6000 | 0 | 33:13 |
| SpyKING CIRCUS 2 | CPU · fixed noise seed | 39.23% | 0.6813 | 0 | 35:12 |
| SpyKING CIRCUS 2 | CPU · fixed seed + deterministic detection | 36.97% | **1.0000** | **435** | 28:38 |
| Lupin | CPU | 65.72% | 0.6044 | 0 | 21:01 |
| Lupin | GPU template scoring | 65.16% | 0.6084 | 0 | **15:38** |
| TDC 2 | CPU detection | 64.67% | 0.6633 | 0 | **7:00** |
| TDC 2 | GPU detection | 64.58% | 0.6627 | 0 | 7:39 |
| DARTsort | CPU + GPU | 77.57% | 0.5131 | 0 | 32:18 |

¹ Out of 435 pairs per setting. Times² are shown as minutes:seconds per full run.

**Runs per sorter:**SpyKING CIRCUS 2 **90**, Lupin **60**, TDC 2 **60**, and DARTsort **30**. In these configurations, Lupin’s GPU scoring saved **5 min 23 s** per run, while TDC 2’s GPU detector added **39 s** per run. SpyKING CIRCUS 2 ran entirely on CPU. A matched CPU-only timing for DARTsort remains open. [Every trial and timing](../05-repeatability-and-gpu/30-run-results/all-runs.csv) · [Repeatability evidence](../05-repeatability-and-gpu/30-run-results/README.md)

## Updated TorchBCI port runtimes

Times are in **minutes**. Paired values are runs 1 and 2. DARTsort shows the combined time of its two historical fits.

| Port | Hardware | C14 | C46 |
| :--- | :--- | ---: | ---: |
| SpyKING CIRCUS 2 | CPU | 106.3 / 102.7 | 86.5 / 86.0 |
| Lupin | CPU | 45.73 / 44.65 | 33.57 / 32.23 |
| TDC 2 | CPU | 24.7 / 24.9 | 18.8 / 18.7 |
| DARTsort | CPU + GPU | ≈66 total | ≈63 total |

**What the timers include**

- **SpyKING CIRCUS 2** — Through the first cleanup screen. The final safeguard ran after the timer stopped.
- **Lupin** — Sorting and export. The original timings were 45:44 / 44:39 on C14 and 33:34 / 32:14 on C46 (minutes:seconds).
- **TDC 2** — Sorting, stage tracing and export for each deterministic run.
- **DARTsort** — Sum of the historical fit times before review. Separately, the controlled C14 single fits took 84 min 12 s and 83 min 15 s each with tracing.

## Code, figures and run evidence

- [SpyKING CIRCUS 2](01-spyking-circus-2/) — CPU cleanup, accuracy and repeatability checks.
- [Lupin](02-lupin/) — sampling controls, exact CPU repeats and GPU template-scoring results.
- [Tridesclous2 (TDC 2)](03-tdc-2/) — deterministic CPU fits, GPU detection and the C14 rival-shape experiment.
- [DARTsort](04-dartsort/) — single-fit repeatability, two-fit review and replayable outputs.
