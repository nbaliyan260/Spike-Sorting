# DARTsort in TorchBCI

The Python entry point accepts a single raw SpikeInterface recording with a probe. It runs the subtraction-based DARTsort configuration used for the paired-recording benchmarks. It writes a final DARTsort NPZ, a motion estimate, stage counts, and native model and feature files. Use a fresh output directory for each trial. The tested dependency set uses Python 3.12, DARTsort 0.5.33, SpikeInterface 0.105.4 and PyTorch 2.6.0 with CUDA 12.4.

```python
from torchbci.dartsort import run_dartsort

sorting = run_dartsort(recording, output_dir, workers=4, seed=42,
                      device="cuda:0", tmpdir=scratch_directory)
spikes = sorting.to_numpy_sorting(drop_doubles=False).to_spike_vector()
```

The benchmark driver starts a new Python process for each run and resets the Python, NumPy and PyTorch random generators. The seed passed to the sorter controls DARTsort's configured samplers. The GPU fits can still vary.

| Stage | TorchBCI code | Reused implementation |
| --- | --- | --- |
| Preprocessing | Two common-median references and per-channel gain applied to chunks | SpikeInterface high-pass filtering, optional phase correction and bad-channel detection, and seeded noise estimation |
| Subtraction detection | Temporal PCA filter-bank scoring | DARTsort voltage proposals during fitting, denoising networks, waveform subtraction and localization |
| Motion | Selection of observations, fit and save sequence | DARTsort localization and DREDge registration |
| Clustering | Feature preparation and refinement sequence | DARTsort motion-aware features, truncated mixture fit and agglomeration |
| Template matching | Coarse objective, candidate lag and unit selection | DARTsort drift-aware template library, amplitude objective, local-maximum suppression, fine upsampling and residual updates |
| Cleanup | Group spikes by unit and time and identify duplicate runs | DARTsort's per-unit score/tie rule and depth-based cluster numbering |

The first-stage sorting, drift estimate, matched events and final cleaned sorting have distinct meanings. Use the nonnegative labels and sample indices in the final output for accuracy and repeatability. Ground truth is used only after sorting.

## Check group assignments against a second fit

Use `consensus=True` to fit the same recording twice and review the first fit’s group assignments. Each fit runs the full pipeline on the configured hardware. The final comparison runs on the CPU. Allow roughly twice the sorting time and space for both sets of fit files.

```python
sorting = run_dartsort(recording, output_dir, seed=42, workers=4,
                      device="cuda:0", tmpdir=scratch_directory, consensus=True)
```

The review pairs spikes on the same channel within five samples at 30 kHz. It pairs two groups when each is the other’s strongest match and at least 50 spikes and half of each group agree. It moves a spike to a paired group only when the second fit’s waveform model gives its assignment over four times the odds of the first fit’s assignment. It skips moves that would put two spikes within eight samples of one another at 30 kHz. The rule uses only the two fits.

The final `dartsort_sorting.npz` contains the first fit’s spike times and channels, the reviewed `labels`, and the original `labels_before_consensus`. The `gmm_*` features describe the first fit’s waveform model. The complete input fits are under `primary/` and `guide/`. Leave these directories beside the final NPZ so DARTsort can reopen its linked HDF5 files. The usual single-fit mode is the default.

If you already have two native fits of the identical input recording and window, you can reuse them. Check the input checksum and channel mapping recorded for both runs before using this shortcut. Save the reviewed output under a new filename.

```python
from dartsort import DARTsortSorting
from torchbci.dartsort.consensus import refine_pair

first = DARTsortSorting.load(first_fit_path, load_persistent_feature_names=[])
second = DARTsortSorting.load(second_fit_path, load_persistent_feature_names=[])
reviewed = refine_pair(first, second)
reviewed.save(reviewed_path)
```

| Full recording | Earlier port, fits 1 / 2 | Consensus, using fit 1 as primary | Consensus, using fit 2 as primary |
| --- | --- | ---: | ---: |
| C14 | 84.65% / 77.27% | 84.82% | 84.09% |
| C46 | 94.15% / 94.21% | 94.30% | 94.24% |

These are known-neuron accuracies from the two saved raw fits on each recording. The last column swaps the roles of those same fits. A fresh full-C14 primary scored 79.31% alone and 83.28% with archived fit 1 as its guide. Among 15 separate pairs of original full-C14 fits, the same rule raised mean primary-fit accuracy from 76.74% to 81.00%. Fourteen pairs improved. A single neuron supplies the reference spikes on each recording.
