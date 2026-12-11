<h1 align="center">SpyKING CIRCUS 2 on CPU · C14 accuracy rose from 39.66% to 54.98%, and C46 held at 97.13%</h1>

The original sorter comes from SpikeInterface 0.105.4. [Original Python source on GitHub](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/spyking_circus2.py)

![Original, earlier and updated port accuracy on full C14 and C46. Exact values follow in the text table.](figures/accuracy.png)

<details>
<summary>View or copy the accuracy values</summary>

| Full recording | Original sorter · CPU | Earlier TorchBCI port · CPU | GPU run | Updated TorchBCI port · CPU |
|---|---:|---:|---|---:|
| **C14** | 49.24% / 44.70% | 39.66% / 39.66% | None | **54.98% / 54.98%** |
| **C46** | 97.00% / 96.90% | 97.13% / 97.13% | None | **97.13% / 97.13%** |

</details>

Each pair shows run 1 / run 2 on the same full recording. Accuracy measures recovery of the one neuron whose firing times were measured independently. For the updated port, all saved spike times and group labels also matched exactly between runs on each recording. [Original and earlier port comparison](reference-comparison/README.md) · [Updated C14 runs](evidence/c14_fresh_pair.json) · [Updated C46 runs](evidence/c46_fresh_pair.json)

<h2 align="center">1. How the original sorter ran</h2>

1. **Prepare the signal.** Filter the recording, remove noise shared across channels, and whiten the signal to reduce correlations between nearby channels. Apply DREDGE motion correction to line up the signal when the probe and tissue shift.
2. **Detect possible spikes.** Use a matched filter to find brief signals that resemble a spike.
3. **Group similar spikes.** Select examples and group them by waveform features using iterative HDBSCAN.
4. **Match spike shapes.** Learn a typical shape, called a template, for each group. Search the recording for these shapes using orthogonal matching pursuit.
5. **Clean and merge.** Clean the groups and merge groups that appear to come from the same neuron.

<h2 align="center">2. What we ported to TorchBCI</h2>

**Filter and whiten → Correct motion → Measure background noise → Detect spikes → Group spikes → Match templates → Merge groups**

We adapted the filtering and spike detection and connected them to clustering, template matching and merging in TorchBCI. We reused existing routines for motion estimation and HDBSCAN clustering. Every stage ran on the CPU. [Stage-by-stage code comparison](reference-comparison/README.md)

**The first fix concerned the detector.** It uses background noise to decide which peaks are strong enough to count. We moved the noise measurement after motion correction so it used the same signal the detector searched. On the first 30 seconds of C14, the port had initially found two fewer candidates. After the change, both versions found the same 19,231 candidate spikes. [Detection checks](reference-comparison/README.md)

<h2 align="center">3. What changed in the updated port</h2>

**Run the earlier pipeline through merging → Check unmerged groups for unusually close spike times → Set aside weak fits in flagged groups → Save the cleaned output**

The earlier port already found most of the known C14 neuron’s spikes. Its main scoring problem was the 7,280 extra spikes assigned to that group. We tested the matcher on full C14 by giving the original and the port the same signal and the same learned templates. Both returned exactly the same events, times and labels. That gave us a reason to keep the matcher and examine the assignments it produced. [Shared-input matcher test](evidence/matching_comparison.txt)

We added an optional final cleanup. It looks for groups with many consecutive spikes unusually close together, a sign that spikes from several neurons may have been grouped together. In those groups it sets aside events with weak template fits. A safeguard keeps a group intact if the rule would remove half or more of its spikes. The original assignments remain available for inspection. [Cleanup rule, thresholds and code](evidence/README.md)

![Matched, missed and extra spikes before and after cleanup. Exact values follow in the text table.](figures/spike-counts.png)

<details>
<summary>View or copy the spike counts values</summary>

| Known neuron | Correct matches, earlier → updated | Extra spikes, earlier → updated | Missed spikes, earlier → updated |
|---|---:|---:|---:|
| C14 | 5,040 → 4,442 | 7,280 → 2,651 | 388 → 986 |
| C46 | 6,634 → 6,634 | 27 → 27 | 169 → 169 |

</details>

**On C14**, the cleanup removed 4,629 extra spikes and lost 598 real matches. Accuracy counts both kinds of error, so the score rose by **15.32 percentage points**. **On C46**, the known neuron’s group had only four unusually short intervals and did not trigger cleanup. Its score stayed at **97.13%**. Across all C14 groups, timing agreement with the original decreased after cleanup. Only one neuron per recording had an independent accuracy check. [Verified counts](evidence/saved_run_verification.json) · [Whole-recording timing agreement](evidence/c14_whole_output_overlap.json)

<h2 align="center">4. How long the runs took</h2>

![CPU runtime in minutes. Updated timings end before the final safeguard. Exact values follow in the text table.](figures/cpu-runtime.png)

<details>
<summary>View or copy the runtime values</summary>

| Full recording | Original CPU, minutes | Earlier port CPU, minutes | Updated port CPU through first cleanup screen, minutes | GPU time |
|---|---:|---:|---:|---|
| C14 | 33.7 / 32.1 | 179.1 / 155.6 | 106.3 / 102.7 | No GPU run |
| C46 | Unrecorded | 110.1 / 111.4 | 86.5 / 86.0 | No GPU run |

</details>

Times follow the same run 1 / run 2 order as the accuracy table. The two earlier C14 port runs shared computing resources. The updated timer stopped before the final safeguard. A controlled end-to-end speed comparison remains open. [Archived C14 port timings](evidence/earlier/c14_full_sc2_port_325127.json) · [Archived C46 port timings](evidence/earlier/c46_full_sc2_port_326146.json) · [Updated C14 timer](evidence/c14_fresh_pair.json) · [Updated C46 timer](evidence/c46_fresh_pair.json)

<h2 align="center">5. What the 90 original CPU runs showed</h2>

Each setting was tested 30 times on full C14. Repeatability compares all 435 pairs within a setting.

| Original CPU setting | Mean accuracy | Mean repeatability | Exactly matching pairs |
|---|---:|---:|---:|
| Usual noise sampling | 43.44% | 0.6000 | 0 / 435 |
| Noise sampling fixed at seed 42 | 39.23% | 0.6813 | 0 / 435 |
| Fixed noise seed and deterministic spike detection | 36.97% | 1.0000 | 435 / 435 |

Fixing the noise seed improved repeatability. Making detection deterministic also made every pair match exactly on this recording. The cleanup reported above addresses a separate question about accuracy. [Usual and fixed-seed runs](evidence/repeats/sc2_c14_calibration_351441/accuracy_by_run.csv) · [Deterministic runs](evidence/repeats/sc2_c14_deterministic30_356890/runs.csv) · [All deterministic pairs](evidence/repeats/sc2_c14_deterministic30_356890/pairs.csv)

<h2 align="center">6. Code and verification files</h2>

| What to inspect | Local files |
|---|---|
| Original implementation and earlier port | [SpikeInterface source and license](reference-comparison/upstream/) · [Earlier TorchBCI modules](reference-comparison/port/) · [Original–port code diff](reference-comparison/comparison/pipeline.diff) |
| Updated implementation | [TorchBCI modules](code/torchbci/spykingcircus2/) · [Stage and cleanup tests](code/tests/) |
| Why the cleanup was tested | [Learned shapes, competing shapes and cutoff checks](evidence/diagnostics/) · [Screening rules and decisions](evidence/README.md) |
| Final C14 outputs | [Run 1](evidence/c14-1-363222/) · [Run 2](evidence/c14-2-363223/) |
| Final C46 outputs | [Run 1](evidence/c46-1-363224/) · [Run 2](evidence/c46-2-363225/) |

Each final run folder contains the sorted spikes and unit IDs in `refined_sorting.npz`, the run record, and the cleanup audit. The raw-run timer covers processing through the first screen. The final safeguard was applied to the saved audit. The recording manifests identify the raw inputs needed for an end-to-end rerun. [C14 manifest](reference-comparison/benchmarks/c14/dataset.json) · [C46 manifest](reference-comparison/benchmarks/c46/dataset.json)


The [updated TorchBCI module](code/torchbci/spykingcircus2/) includes the [sorter entry point](code/torchbci/spykingcircus2/sorter.py) and [optional cleanup](code/torchbci/spykingcircus2/refinement.py). To enable cleanup, pass `refine_contaminated_units=True` to `run_spykingcircus2`. The [portable patch](evidence/spyking-circus2-refinement.patch) applies to TorchBCI commit `475c642`. [Cleanup tests](code/tests/test_spykingcircus2_refinement.py)

The [validation scripts](scripts/) are the archived lab jobs. They use the original project layout, shared scoring helpers and recording paths. The [experiment records](evidence/) include the jobs, screening rules, spike counts and exact-output checks. [Original setup and dependencies](reference-comparison/README.md)

### Local verification

From this sorter folder, run the packaged tests with PyTorch, NumPy and pytest installed.

```bash
PYTHONPATH=code python3 -m pytest -q code/tests
```

The local check passed 29 tests. One integration test requires the pinned lab runtime and was skipped. Rescoring the four saved outputs against the known firing times independently reproduced 54.98% on both C14 runs and 97.13% on both C46 runs. Within each recording, the final spike arrays and unit IDs matched exactly between runs. To verify the packaged files against their recorded checksums, run `shasum -a 256 -c SHA256SUMS` from this folder.
