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
