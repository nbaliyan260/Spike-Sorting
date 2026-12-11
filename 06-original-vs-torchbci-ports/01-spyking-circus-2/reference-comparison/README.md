# SpyKING CIRCUS 2 on CPU

**Does the TorchBCI port give the same answer as the original?** On the full C14 and C46 recordings, each pair of port runs saved identical spike times and group labels. The original and the port gave different outputs on both recordings. C46 shows why it matters to check both the known neuron and the whole recording. Both versions scored about 97% on that neuron, while their spike-time agreement across all groups was 79–80%.

## Full-recording results

Each accuracy is for the one neuron with known firing times. Each pair of percentages lists run 1 followed by run 2. The last two columns give the lowest and highest F1 across the four possible original–port pairings.

| Recording and reference | Original accuracy | Port accuracy | Repeatability, original / port | Spike-time F1 | Paired-group F1 |
|---|---|---|---|---|---|
| C14, original benchmark | 49.24% / 44.70% | 39.66% / 39.66% | 0.5840 / 1.0000 | 77.49–83.14% | 68.53–78.11% |
| C14, original with extra randomness controls | 36.97% / 36.97% | 39.66% / 39.66% | 1.0000 / 1.0000 | 92.32% in all four pairs | 90.51% in all four pairs |
| C46, original benchmark | 97.00% / 96.90% | 97.13% / 97.13% | 0.5824 / 1.0000 | 79.00–79.94% | 75.69–77.14% |

The second C14 row reuses the same port runs. The reference there enables deterministic peak detection and sends seed 42 to the matched-filter noise calibration. Its two runs also saved identical times and labels. That gives a repeatable difference to investigate. The experiment does not isolate a single cause of the full-recording gap.

Accuracy counts correct, extra and missed spikes within one millisecond. Spike-time F1 compares all detected times, allowing one sample of timing difference. Paired-group F1 also checks which spikes stayed together after matching groups across versions. Repeatability applies the project's weighted score to two runs of the same version. The replay additionally checks exact equality of the saved times and labels.

[Per-run counts, scores and every pairing](comparison/results.json)

## What changed in the code

The original runs through SpikeInterface 0.105.4. The port composes CPU modules for the single-segment recording and settings used here. The files below show which operations changed implementation and which still call the reference libraries.

| Stage | Original path | TorchBCI CPU path |
|---|---|---|
| Prepare the signal | SpikeInterface filters, references, whitens and corrects motion. | BandpassCMR and LocalWhitening prepare chunks. MotionCorrection uses the SpikeInterface motion estimator and applies the fitted correction. The pipeline writes the corrected traces and measures noise on them. |
| Detect candidate spikes | The sorter estimates a prototype and calls SpikeInterface peak detection with matched filtering. | MatchedFilterDetection uses reference helpers to fit the detector, explicitly seeds noise calibration and applies the matched filter to chunks. |
| Group candidates | The sorter selects peaks and calls SpikeInterface clustering. | IterativeHDBSCAN manages selection and clustering. It calls the HDBSCAN library and SpikeInterface routines for features and templates. |
| Match templates | The sorter calls SpikeInterface template matching. | The port builds a template bank, uses CircusOMPPeeler for calibration and runs its own pursuit and chunk processing. |
| Clean groups | The sorter calls SpikeInterface's final cleaning and automatic merging. | GreedyMerging selects candidate merges and reuses SpikeInterface contamination measures and merge operations. |

[Original implementation](upstream/spyking_circus2.py) · [Port entry point](port/torchbci/spykingcircus2/sorter.py) · [Unified diff of the original and port entry points](comparison/pipeline.diff) · [Complete patch with all module bodies and tests](comparison/torchbci-port.patch)

## Where the short C14 comparison helps

On the first 30 seconds of C14, filtering and whitening passed the recorded numerical tolerances. The detector agreed on all **19,231 candidate times and channels**. The clustering check assigned the same candidates to the same groups after events were aligned. Some intermediate values and the order of events still differed.

Template matching gives a way to narrow the question. On identical reference inputs, both matchers returned **27,991** events. On identical port inputs, both returned **27,908**. Comparing the two processing paths gave **27,613 shared events** and different template banks. The saved checkpoints put a difference at the inputs to matching. They do not establish which earlier operation caused the full C14 accuracy difference.

[Filter check](comparison/spykingcircus2_port_filter_324845.json) · [Whitening check](comparison/spykingcircus2_port_whitening_324922.json) · [Detector check](comparison/detection-check.json) · [Clustering check](comparison/spykingcircus2_port_clustering_325036.json) · [Matching check](comparison/spykingcircus2_port_matching_325068.json)

## Where the templates first differ on short C14

A template is the typical spike shape for one group. Both versions started with the same raw recording. In a local replay of the first one-second chunk, we isolated the bandpass step before common referencing. The SciPy reference filter and the CPU port’s Fourier-based implementation differed on 49 of 11,220,000 filtered values. The largest difference was 0.00000048. This replay used local PyTorch 2.11.0. In the original lab environment, the archived filter-plus-reference check over all 30 seconds found a maximum difference of 0.00000191, within its specified tolerance.

The two detectors returned the same 19,231 candidates. Two candidates at the same sample appeared in reverse order. With seed 42 this swapped one candidate in the 5,000 examples initially sampled for learning the waveform model. Both candidates failed the waveform-centering check. On each saved signal, switching the order left the accepted training values identical.

Both paths trained on the same 2,332 events in the same order. Every accepted waveform had at least one slightly different signal value between the paths. The largest difference was 0.000046. The learned shape model and the per-spike waveform features differed slightly. Both paths retained the same 180 units and the same channels for each unit. All 180 templates differed numerically, by at most 0.000027. Rebuilding each bank from its archived features and model reproduced every saved template value exactly, including when the two tied candidates were reordered.

Before final cleaning, the original path returned 27,991 matched events and the port path returned 27,908. Those counts compare paths where both the corrected signal and the templates differed. They do not measure the effect of changing templates alone or explain full-recording accuracy.

[First-chunk filter replay](comparison/short-c14-filter-start.json) · [Waveform and template trace](comparison/short-c14-template-trace.json) · [Trace script](comparison/trace_short_templates.py)

To repeat the trace from the lab workspace, run the following from this review directory. The local archive includes the training snippets and clustering checkpoints. With the two HPC corrected binaries mounted, add `--signals /path/to/detection-inputs-325014` to read the snippets directly from them.

```sh
python3 comparison/trace_short_templates.py /path/to/frontier_lab/results /tmp/sc2-template-trace.json
```

## Full C14 with the original bandpass filter

Replacing only the CPU port’s bandpass filter gave **39.66% in run 1 and 39.66% in run 2** on the known C14 neuron. Both new runs saved exactly the same spike times and group labels as the usual CPU port. Each matched 5,040 known spikes, included 7,280 extra spikes in the best group, and missed 388 known spikes.

The gap to the original sorter stayed at 9.58 percentage points for its first run (49.24%) and 5.04 points for its second run (44.70%). The separately controlled original scored 36.97% twice, so the gap to that comparison also stayed the same. This test isolates the effect of replacing the bandpass on the final output for this recording and configuration.

[Verified per-run comparison](comparison/full-c14-original-filter/comparison-356810.json) · [Filter and code checks](comparison/full-c14-original-filter/setup-356810.json)

## Verification performed

The patch applied cleanly to a fresh checkout of the base commit. All ten installed module files and seven test files matched the packaged copies byte for byte. Locally, 27 tests passed. One integration test skipped because the local Python environment lacked SpikeInterface. The full-recording numbers above were recomputed from ten archived runs. The short C14 matching results were also recomputed directly from the four saved checkpoints.

## Reproduce the checks

**Re-score the saved outputs locally.** This needs Python with NumPy, SciPy and Numba, the original lab archive under `results/`, and the ground-truth spike lists under `Data Sets/c14/` and `Data Sets/c46/`. Run from this review directory. The recording binaries are unnecessary for this step.

```sh
python3 comparison/compare_outputs.py /path/to/frontier_lab /tmp/sc2-results.json
```

The script verifies the recording hashes in the run records against the dataset manifests, the ground-truth files, the ten port source files and the port drivers against the archived hashes. It then recomputes accuracy and agreement from saved spike arrays. The C46 original exports use positional group indices, so the replay resolves them to native group IDs before comparing groups. Archive names and run numbers are in the results file.

**Inspect or test the complete code patch.** The module source and seven test files come from TorchBCI commit `475c6421c6c337207cf407430d72de3ace54994a`. To load the port with its parent TorchBCI package, apply the patch to a separate local checkout of the pinned base. Run from this review directory.

```sh
REVIEW="$PWD"
git clone https://github.com/MBZUAI-Spike-Sorting/torchbci.git reference-checkout
git -C reference-checkout checkout --detach 29b5064359a545da66f695020233e3641dd87124
git -C reference-checkout apply --check "$REVIEW/comparison/torchbci-port.patch"
git -C reference-checkout apply "$REVIEW/comparison/torchbci-port.patch"
export PYTHONPATH="$REVIEW/reference-checkout:$REVIEW/scripts"
python -m pytest -q reference-checkout/tests/test_spykingcircus2_*.py
```

**Run the sorters from raw data on the lab HPC.** Use the lab's Python 3.10 CPU environment with SpikeInterface 0.105.4 and PyTorch 2.6.0+cpu. The original batch scripts in `scripts/` retain the lab paths used for those jobs. The following entry points can also run in a CPU Slurm allocation from this review directory. Set PYTHONPATH as above. Place or symlink the data at the paths in the two dataset manifests under this directory. Keep enough scratch space for two full corrected recordings and intermediate files.

```sh
PY=/home/nazish.baliyan/frontier_lab/.venv-spykingcircus2/bin/python
mkdir -p results

# Original, four CPUs per run. The C14 driver launches two fresh processes.
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" scripts/hpc_spykingcircus2_c14.py full
"$PY" scripts/hpc_spykingcircus2_seeded_parallel_c14.py full
"$PY" scripts/hpc_sc2_original_c46.py "$PWD/benchmarks/c46/dataset.json" "$PWD/results/c46-original/run-1"
"$PY" scripts/hpc_sc2_original_c46.py "$PWD/benchmarks/c46/dataset.json" "$PWD/results/c46-original/run-2"

# Port, eight CPUs per allocation. Each driver launches two four-worker runs.
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" drivers/c14/hpc_sc2_port_pair.py full "$PWD/results/c14-port"
"$PY" drivers/c46/hpc_sc2_port_pair.py full "$PWD/results/c46-port" --manifest "$PWD/benchmarks/c46/dataset.json"
```

Use fresh output paths for later runs. A few historical helpers have other sorters' names because multiple benchmarks share their recording loaders and scoring functions. The benchmark protocol file includes the scoring settings needed by the C14 driver. The licenses for the pinned original and the port are included alongside their source.

[Reference environment](benchmarks/reference-environment.txt) · [C14 manifest](benchmarks/c14/dataset.json) · [C46 manifest](benchmarks/c46/dataset.json)
