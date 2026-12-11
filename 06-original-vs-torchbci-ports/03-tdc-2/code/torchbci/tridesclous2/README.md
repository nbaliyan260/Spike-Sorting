# Tridesclous2 in TorchBCI

This CPU pipeline follows the TDC 2 row of Figure 1B. Its reference is the original Tridesclous2 sorter in SpikeInterface 0.105.4. Install the optional dependencies with `pip install '.[tridesclous2]'` from the TorchBCI checkout. Pass a single recording segment with probe coordinates and a fresh work directory.

```python
from torchbci.tridesclous2 import run_tridesclous2

result = run_tridesclous2(recording, "tdc2-work", n_jobs=1, seed=42)
spikes = result.sorting.to_spike_vector()
sample_times = spikes["sample_index"]
unit_ids = result.sorting.unit_ids[spikes["unit_index"]]
```

| Stage | Implementation |
|---|---|
| Filter and reference | Shared TorchBCI Bessel filter (150–6000 Hz), common median reference on recordings with at least 32 channels, and local whitening. |
| Correct for motion | Optional SpikeInterface DREDGE correction. The original and port benchmarks use the default setting with this step off. |
| Detect peaks | TorchBCI compares each negative peak with nearby peaks within 150 µm and 1.5 ms, using its amplitude relative to that channel’s noise. |
| Group spikes and estimate templates | SpikeInterface’s local SVD, iterative ISO-SPLIT and sparse template estimators run with TDC 2 parameters. |
| Greedy pursuit | The port controls the sequence of peeling passes. The original per-pass kernels fit spikes and subtract their estimated shapes from the remaining signal. |
| Final cleaning | The shared TorchBCI greedy-merging block and SpikeInterface statistical routines produce the final spike times and unit labels. |

Set `check_reference=True` to compare the complete detection output with the original detector on the same preprocessed recording, and to compare every event field from the first second of greedy pursuit on shared traces and templates. Each independent end-to-end run fits its own model. The default follows the original's sampling policy. To repeat a fit with controlled sampling, pass `deterministic_sampling=True, seed=42`. This fixes the windows for whitening, the order of selected peaks, and the five windows that calibrate the final detector. One worker averages the templates in a fixed order. Other stages still use `n_jobs` workers.

The work directory contains a float32 recording cache. Four-worker Linux benchmarks set one PyTorch CPU thread before forking. The output uses the original sample clock.
