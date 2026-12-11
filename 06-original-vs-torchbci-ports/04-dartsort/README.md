<h1 align="center">DARTsort in TorchBCI · Checking spike groups with a second fit</h1>

<p align="center"><strong>On full C14, the weaker saved fit improved from 77.27% to 84.09%. On full C46, both reviewed fits gained less than 0.2 percentage points.</strong></p>

The upstream sorter is DARTsort 0.5.33. The benchmark used SpikeInterface 0.105.4, PyTorch 2.6.0 with CUDA 12.4, four CPU workers and one NVIDIA RTX 5000 Ada. [Upstream code at the benchmark revision](https://github.com/cwindolf/dartsort/tree/e16ac402a0c5bbb4ca63ecbfc368905da7a1eafd) · [TorchBCI port](code/torchbci/dartsort/)

![Original, earlier TorchBCI, reviewed and controlled single-fit accuracy on full C14 and C46](figures/accuracy.svg)

<details>
<summary><strong>Full-recording accuracy and repeatability</strong></summary>

| Configuration | C14 accuracy | C46 accuracy | Repeatability on C14 / C46 |
|---|---:|---:|---:|
| Original, runs 1 / 2 | 82.67% / 79.70% | 86.82% / 93.95% | 0.4993 / 0.4433 |
| Earlier TorchBCI, runs 1 / 2 | 84.65% / 77.27% | 94.15% / 94.21% | 0.5045 / 0.4555 |
| Two-fit review, fit 1 / fit 2 as primary | **84.82% / 84.09%** | **94.30% / 94.24%** | Independent port-pair score unavailable |
| Controlled single fit, runs 1 / 2 | 79.31% / 79.31% | Pending | **1.0000** / pending |

</details>

Accuracy measures how well the best group recovered the one neuron with independently recorded firing times. Repeatability compares all groups across runs. For the review, one fit supplies the spike times and the other helps check group assignments. The two reviewed scores per recording use the **same two saved fits with their roles reversed**. [C14 review](evidence/dartsort_consensus_20261210/port_pairs/c14_full_run-1_run-2.json) · [C46 review](evidence/dartsort_consensus_20261210/port_pairs/c46_full_run-1_run-2.json) · [Controlled single-fit pair](evidence/dartsort_port_trace_20261210/verified-fits.json)

<h2 align="center">How DARTsort runs in TorchBCI</h2>

| Stage | CPU work | GPU work in the benchmark |
|---|---|---|
| Prepare the signal | Read chunks, filter, reference and scale channels | — |
| Detect and subtract | Read chunks and store detected events | Score candidate spikes and subtract fitted waveforms |
| Estimate motion | Select spike locations and save the estimate | Compare activity across time for motion registration |
| Group spikes | Prepare features and manage labels | Fit and refine the motion-aware grouping model |
| Match and refine | Manage templates, grouping and merge decisions | Score templates, refine matches and compare waveforms |
| Clean and save | Remove duplicates and export spike times and labels | — |
| Optional second-fit review | Pair events and review uncertain labels after both fits | Each underlying fit uses the GPU as above |

The port adapts signal referencing and scaling, candidate scoring, coarse template matching and duplicate handling. It calls upstream routines for denoising, waveform subtraction, DREDge registration, model fitting and fine matching. In the first 30 seconds of both recordings, the original and port produced identical detection and matching events when given the same fitted models. Fresh fits can learn different models. [Implementation guide](code/torchbci/dartsort/README.md) · [C14 shared-model check](evidence/dartsort_port_c14_fitted_326922_0.json) · [C46 shared-model check](evidence/dartsort_port_c46_fitted_326923_0.json)

<h2 align="center">What changed and why C14 improved</h2>

The optional review keeps every spike time and channel from the primary fit. It pairs nearby events on the same channel, identifies corresponding groups, and checks uncertain assignments against the second fit’s waveform evidence. A change requires a fourfold advantage in assignment odds and must pass a check for nearby spikes in the destination group. The known neuron’s firing times are used only to score the result. [Review code](code/torchbci/dartsort/consensus.py)

For the weaker C14 fit, the reviewed group gained **448 genuine matches** and **86 extra spikes** on balance. That moved its accuracy from 77.27% to 84.09%. With the other fit as primary, the review removed 28 extras and lost 14 genuine matches, moving accuracy from 84.65% to 84.82%. On C46 the two directions recovered ten and two additional genuine spikes, respectively, with the same extra counts. [Assignment changes](evidence/dartsort_consensus_20261210/group_changes.json)

**What else was tested.** On a fresh full-C14 primary fit, the prespecified guide raised accuracy from **79.31% to 83.28%**. Substituting the other archived guide gave **80.71%**. On the first 30 seconds of C14, one archived direction improved from 39.02% to 43.44%, while the other fell from 43.05% to 42.67%. Both short C46 directions stayed at 96.17%. [Fresh C14 test](evidence/dartsort_consensus_20261210/fresh_full_c14_validation.json) · [Short C14](evidence/dartsort_consensus_20261210/port_pairs/c14_first30s_run-1_run-2.json) · [Short C46](evidence/dartsort_consensus_20261210/port_pairs/c46_first30s_run-1_run-2.json)

<h2 align="center">What repeated across runs</h2>

**Controlled single fit.** Two fresh C14 runs with seed 42 and deterministic PyTorch operations where supported each scored 79.31%. All **1,323,076 spike times**, their labels and all **712 group IDs** matched. With ordinary GPU settings, a separate replay found the first recorded label difference during group refinement (`TMMRefinement`). The first operation inside that stage that changed an assignment remains open, as does the controlled full-C46 repeat test. [Fit comparison](evidence/dartsort_port_trace_20261210/verified-fits.json) · [Refinement replay](evidence/dartsort_port_trace_20261210/verified-replay.json)

**Two-fit review on 30 original C14 fits.** Pairing consecutive fits gave 15 disjoint primary–guide pairs. Mean primary accuracy rose from **76.74% to 81.00%**. Fourteen pairs improved and one declined. Across the 105 comparisons between these outputs, mean repeatability moved from **0.5173 to 0.5195**. All 105 comparisons still differed in spike times. These measurements apply to one recording. [15 pairs](evidence/dartsort_consensus_20261210/reference_pairs/) · [105 comparisons](evidence/dartsort_consensus_20261210/independent_agreement.json)

![Change in known-neuron accuracy for each of the 15 disjoint pairs of original C14 fits](figures/review-by-pair.png)

<h2 align="center">Hardware and time</h2>

| Experiment | Runs and device | Runtime |
|---|---|---:|
| Original DARTsort, full C14 | 30 independent fits, four CPU workers and one GPU | 32 min 18 s per fit on average |
| Controlled TorchBCI single fit, full C14 | Two independent fits on CPU + GPU, with stage tracing | 84 min 12 s and 83 min 15 s |
| Two-fit review from saved full fits | Both underlying fits on CPU + GPU, final review on CPU | Earlier fit times totalled about 66 min on C14 and 63 min on C46, before review |
| Fresh two-fit pilot, first 30 seconds of C14 | Both fits and review from raw input | 15 min 39 s total |

The 30 original C14 runs averaged **77.57% accuracy** (SD 4.78 percentage points) and **0.5131 repeatability**, with **0 of 435** pairs exactly equal. The available study used the GPU for sorting throughout, so a matched CPU-only speed comparison remains open. [Per-run accuracy and time](evidence/dartsort_c14_original30_360999/per_run.csv) · [435 pairs](evidence/dartsort_c14_original30_360999/pairs.csv) · [Fresh pilot](evidence/dartsort_consensus_20261210/fresh_short_c14.json)

<h2 align="center">Run the port and check the results</h2>

In the pinned TorchBCI environment, overlay the DARTsort module under `code/torchbci/`. Supply a single raw recording with probe coordinates, a fresh output directory and scratch storage for both fits. The default runs one fit. To enable the optional review:

```python
from torchbci.dartsort import run_dartsort

sorting = run_dartsort(recording, output_dir, workers=4, seed=42,
                      device="cuda:0", tmpdir=scratch_directory, consensus=True)
```

- **Replay without a GPU.** The compact fit files include the times, channels, labels, probe geometry, sampling rate and first-column assignment evidence read by the review. The reviewed exports contain the resulting times, channels and labels. With NumPy, SciPy and Numba installed, run `python scripts/verify_published_fits.py` from this folder. It replays both directions for both recording lengths and checks every reviewed label against the HPC fingerprint. [Replay script](scripts/verify_published_fits.py) · [Portable exports](exports/)
- **Reproduce a full fit.** Raw recordings and native HDF5 model files are external to this archive. The manifests identify the inputs, and the detailed report records the HPC location of the native reviewed exports. [C14 manifest](benchmarks/c14/dataset.json) · [C46 manifest](benchmarks/c46/dataset.json) · [Native export locations, results and patch](evidence/dartsort_consensus_20261210/README.md)
- **Verify the package.** Run `shasum -a 256 -c SHA256SUMS` from this folder. [Tests](code/tests/) · [Earlier port source](../../03-first-two-torchbci-ports/repos/torchbci-official/torchbci/dartsort/) · [HPC scripts](scripts/)
