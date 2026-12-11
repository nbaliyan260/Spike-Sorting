# From Original Sorters to TorchBCI Ports

[![Full-recording accuracy on C14 and C46 for four original spike sorters, their earlier TorchBCI ports, and their updated ports. Each port appears beside the closest tested configuration.](figures/full-recording-accuracy.png)](figures/full-recording-accuracy.png)

<h2 align="center">What improved in TorchBCI?</h2>

- **[SpyKING CIRCUS 2](01-spyking-circus-2/README.md)** — Full C14 accuracy rose from **39.66% to 54.98%** after cleanup. Full C46 accuracy held at **97.13%**.
- **[Lupin](02-lupin/README.md)** — The earlier C14 runs scored **59.43%** and **61.08%**. Both updated runs scored **72.54%**. On C46, both scored **97.76%**.
- **[Tridesclous2 (TDC 2)](03-tdc-2/README.md)** — The main gain was repeatability. Both updated runs produced exactly the same spike times and labels on each recording, with **62.82%** accuracy on C14 and **96.67%** on C46.
- **[DARTsort](04-dartsort/README.md)** — A second fit helped check which spikes belonged together. On C14, the weaker fit improved from **77.27% to 84.09%** and the stronger fit from **84.65% to 84.82%**. On C46 the gains were smaller, from **94.15% to 94.30%** and **94.21% to 94.24%**.

> **How to read the opening figure**
>
> **Yellow = original sorter.** On C14, each row gives the average, lowest and highest accuracy from **30 runs of one setting**. On C46, the two numbers are **two individual runs**.
>
> **Green = earlier port. Pink = updated port.** Read across a row to see what changed for the known neuron. A dash means we did not run a separate test under that setting. For SpyKING CIRCUS 2, the fixed-seed, controlled-detection row is the closest match to the port setup.
>
> **DARTsort uses the same two fits twice.** First, fit 2 checks fit 1. Then fit 1 checks fit 2. Each score tells us how much the review helped the fit being checked.

<h2 align="center">How we tested the ports</h2>

1. **Run the originals.** We ran each sorter twice on full C14 and C46. A separate measurement gave us the firing times of one known neuron in each recording.
2. **Check the port on short data.** We started with the first 30 seconds. To check individual stages, we gave both versions the same input and compared the spikes or groups they returned.
3. **Score the full recordings.** For accuracy, we picked the group that best matched the known neuron. We counted matched, extra and missed spikes. For repeatability, we compared spike times and group assignments across the whole recording.
4. **Trace a difference and test a change.** When two outputs differed, we worked back through the saved stages. After changing the port, we checked the revised output against the earlier result.
5. **Measure time and variation.** In a separate benchmark on full C14, we ran each original setting 30 times. For Lupin and TDC 2, we could also compare the time for a full CPU run with the time for a GPU-assisted run.

<h2 align="center">What we found and changed in each pipeline</h2>

### SpyKING CIRCUS 2 · Cleaning the known neuron’s group

- **Observation.** The earlier port gave the same answer twice. On C14, the group that best matched the known neuron still contained **7,280 extra spikes**.
- **Matcher check.** When the original and port received the same signal and learned spike shapes, their matchers returned exactly the same events, times and labels.
- **Change.** We kept the matcher and added a final cleanup. In groups with many spikes unusually close together, it sets aside events that fit the group’s shape poorly.
- **Result.** On C14, cleanup removed **4,629 extra spikes** and cost **598 genuine matches**. On C46, the known neuron’s group did not trigger cleanup. Across all C14 groups, timing agreement with the original decreased even as accuracy for the known neuron improved. [Matcher check](01-spyking-circus-2/evidence/matching_comparison.txt) · [Whole-recording agreement](01-spyking-circus-2/evidence/c14_whole_output_overlap.json)

### Lupin · Choosing the same examples in both runs

- **Observation.** Even with seed 42, parallel workers could collect different examples for learning the first spike shape.
- **Grouping check.** We gave both runs the same **726,451 detected spikes**. Spikes tied at the same time could still change order before clustering, changing which examples were selected.
- **Change.** We fixed how the port selects noise windows and spike examples, and the order in which it averages waveforms.
- **Result.** The earlier C14 runs placed **2,240** and **1,800** extra spikes in the known neuron’s group. The updated runs each placed **205** extras there. They recovered fewer genuine spikes, but removing so many extras raised accuracy. [Lupin validation](02-lupin/README.md)

### TDC 2 · Finding the last source of run-to-run variation

- **Observation.** Fixing the windows used for whitening and the order of selected peaks made the runs more alike. Template averaging still varied.
- **Detector check.** Even after the two runs learned identical templates, the fine detector could choose different windows to set its threshold.
- **Change.** We fixed all four choices: whitening windows, peak selection, template averaging order and fine-detector calibration windows. The two full runs then matched exactly on both recordings. [Stage checks](03-tdc-2/evidence/tdc2_port_trace_20261210/RESULTS.md)
- **Separate accuracy experiment.** On one C14 group, checking whether another spike shape fit better raised accuracy from **62.82% to 64.07%** with the prespecified rule. A looser rule reached **68.13%**. Both rules still need testing on C46. [Experiment results](03-tdc-2/evidence/tdc2_rival_shapes_20261210/RESULTS.md)

### DARTsort · Checking uncertain assignments with a second fit

- **Observation.** Two earlier C14 fits found the same candidate spikes and estimated the same motion, yet placed some spikes in different groups.
- **Grouping check.** In a replay, the first recorded label difference appeared during group refinement. The exact operation inside that stage remains open.
- **Change.** We added an optional review. A second fit checks uncertain group assignments while preserving the first fit’s spike times.
- **Result.** The weaker C14 fit gained **448 genuine matches** and **86 extra spikes** on balance. In a separate check using 15 pairs of original C14 fits, the review improved known-neuron accuracy in **14 of 15** pairs. [Fit comparisons and verification](04-dartsort/evidence/dartsort_consensus_20261210/README.md)

<h2 align="center">Did the full port runs give the same result twice?</h2>

For this table, each repeatability score compares **two runs of the same version on the same recording**, across all spike groups. **Exact** means we also checked every saved spike time and group label.

| Sorter | Recording | Original | Earlier port | Updated port |
|---|---|---:|---:|---|
| SpyKING CIRCUS 2 | C14 | 0.5840 | 1.0000 | **1.0000 · exact** |
| SpyKING CIRCUS 2 | C46 | 0.5824 | 1.0000 | **1.0000 · exact** |
| Lupin | C14 | 0.6206 | 0.5848 | **1.0000 · exact** |
| Lupin | C46 | 0.5381 | 0.5592 | **1.0000 · exact** |
| TDC 2 | C14 | 0.6855 | 0.6379 | **1.0000 · exact** |
| TDC 2 | C46 | 0.6753 | 0.5748 | **1.0000 · exact** |
| DARTsort | C14 | 0.4993 | 0.5045 | Independent two-fit repeat pending |
| DARTsort | C46 | 0.4433 | 0.4555 | Independent two-fit repeat pending |

DARTsort also had a **controlled single-fit test** on C14. Two fresh runs each scored **79.31%** and produced identical spike times and labels. The equivalent C46 test remains open. [Single-fit verification](04-dartsort/evidence/dartsort_port_trace_20261210/verified-fits.json)

<h2 align="center">What did 240 original runs tell us about speed and repeatability?</h2>

We ran **30 trials per setting** on full C14: **90** for SpyKING CIRCUS 2, **60** for Lupin, **60** for TDC 2 and **30** for DARTsort. Each run was compared with the other 29, giving **435 distinct pairs per setting**. The table reports the average time for a complete run, including CPU stages when a GPU was used.

- **Lupin saved 5 min 23 s per run.** CPU-only averaged **21 min 01 s**. Moving template scoring to the GPU brought the average to **15 min 38 s**.
- **TDC 2 took 39 s longer per run with GPU detection.** The CPU configuration averaged **7 min 00 s**. The GPU-detection configuration averaged **7 min 39 s**.
- **SpyKING CIRCUS 2 ran entirely on CPU.** Fixing the noise seed alone yielded zero exact pairs. Adding deterministic detection yielded **435 exact pairs out of 435**, with **36.97%** mean accuracy on the known neuron.
- **DARTsort used CPU and GPU in every trial.** A full run averaged **32 min 18 s**. A matched CPU-only run is still needed to measure the GPU’s effect on runtime.

| Original pipeline on full C14 | Runs | Mean time per run | Mean accuracy | Mean repeatability | Exact pairs out of 435 |
|---|---:|---:|---:|---:|---:|
| SpyKING CIRCUS 2 · CPU, usual noise sampling | 30 | 33 min 13 s | 43.44% | 0.6000 | 0 |
| SpyKING CIRCUS 2 · CPU, fixed noise seed | 30 | 35 min 12 s | 39.23% | 0.6813 | 0 |
| SpyKING CIRCUS 2 · CPU, fixed seed and deterministic detection | 30 | 28 min 38 s | 36.97% | **1.0000** | **435** |
| Lupin · CPU | 30 | 21 min 01 s | 65.72% | 0.6044 | 0 |
| Lupin · GPU template scoring | 30 | **15 min 38 s** | 65.16% | 0.6084 | 0 |
| TDC 2 · CPU detection | 30 | **7 min 00 s** | 64.67% | 0.6633 | 0 |
| TDC 2 · GPU detection | 30 | 7 min 39 s | 64.58% | 0.6627 | 0 |
| DARTsort · CPU + GPU | 30 | 32 min 18 s | 77.57% | 0.5131 | 0 |

[Individual runs and timings](../05-repeatability-and-gpu/30-run-results/all-runs.csv) · [Repeatability evidence](../05-repeatability-and-gpu/30-run-results/README.md)

<h2 align="center">How long did the updated ports take?</h2>

All times are in **minutes**. Each column identifies the recording and run. The DARTsort row lists the two underlying fits used together for one review.

| Port | Hardware | C14 run 1 | C14 run 2 | C46 run 1 | C46 run 2 |
|---|---|---:|---:|---:|---:|
| SpyKING CIRCUS 2 | CPU | 106.3 | 102.7 | 86.5 | 86.0 |
| Lupin | CPU | 45.73 | 44.64 | 33.56 | 32.23 |
| TDC 2 | CPU | 24.7 | 24.9 | 18.8 | 18.7 |
| DARTsort · underlying fit | CPU + GPU | 33.27 | 33.23 | 31.53 | 31.51 |

**What each timer covered**

- **SpyKING CIRCUS 2:** Through the first cleanup screen. The final safeguard ran after the timer stopped.
- **Lupin:** Sorting and export of the final spike times and group labels. [C14 timers](02-lupin/evidence/lupin_port_seed42_20261210/c14_port_pair.json) · [C46 timers](02-lupin/evidence/lupin_port_seed42_20261210/c46_port_pair.json)
- **TDC 2:** Sorting, recording intermediate results for verification, and export.
- **DARTsort:** The two historical fits together took **66.50 min on C14** and **63.04 min on C46**, before the CPU review. Both reviewed scores for a recording reuse that same pair. [C14 fit timers](04-dartsort/evidence/historical/c14_full_dartsort_port_326893.json) · [C46 fit timers](04-dartsort/evidence/historical/c46_full_dartsort_port_326894.json)

<h2 align="center">What remains open?</h2>

Each recording supplies known spike times for one neuron. Testing additional recordings will show how widely these results apply. On the current recordings, the next checks are to measure how much signal preparation explains Lupin’s remaining C14 gap, test the TDC 2 cleanup rules on C46, and compare independent two-fit DARTsort port outputs.
