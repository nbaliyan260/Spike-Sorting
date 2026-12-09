# Lupin in TorchBCI

The public entry point is `from torchbci.lupin import run_lupin`. It accepts a single-segment SpikeInterface recording with probe coordinates. The CPU implementation targets Lupin 2026.01 in SpikeInterface 0.105.4. Install the optional dependencies with `pip install '.[lupin]'` in the TorchBCI checkout.

```python
from torchbci.lupin import run_lupin

result = run_lupin(recording, "new-lupin-workdir", seed=42, n_jobs=1)
spikes = result.sorting.to_spike_vector()
sample_times = spikes["sample_index"]
unit_ids = result.sorting.unit_ids[spikes["unit_index"]]
```

Each call creates a new work directory and a float32 recording cache. The caller can inspect stage counts in `result.stage_counts`. For the Linux four-worker benchmark, the runner sets one PyTorch CPU thread before forking. The sorter seed follows the reference implementation. Some internal sampling draws are independent across runs.

| Figure 1B stage | Implementation used in these runs |
|---|---|
| Filter and reference | TorchBCI applies the Bessel filter, common median reference for at least 32 channels, and local whitening. |
| Motion correction | The optional DREDGE path uses SpikeInterface. Both original baselines and the port benchmarks use the default with this stage off. |
| Matched-filter detection | SpikeInterface fits the prototype. The shared TorchBCI detector calibrates its thresholds and finds events in chunks. |
| Iterative ISO-SPLIT on local SVD | The Lupin module selects peaks, configures and calls SpikeInterface’s clustering implementation, applies the estimated time shifts, and builds sparse templates with the reference estimators. |
| Augmented matching pursuit | The port runs the pursuit loop and extracts events with PyTorch. It reuses Wobble’s objective, peak search and subtraction routines. |
| Greedy merging | The shared TorchBCI merging block uses Lupin’s similarity lag and thresholds, with SpikeInterface’s statistical and analyzer routines. |

The short-window benchmark enables `check_reference=True`. It gives both pursuit implementations the same fitted templates and first second of traces and requires equality of every emitted event field. End-to-end tests fit each run independently. The final sorting contains spike times in input samples and the sorter’s native unit IDs.

The architecture follows the Lupin row of Figure 1B in [Garcia et al.](https://doi.org/10.7554/eLife.110588.1). The algorithm reference is the [SpikeInterface Lupin implementation](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/lupin.py).
