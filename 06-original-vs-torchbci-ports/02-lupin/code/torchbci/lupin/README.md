# Lupin in TorchBCI

The public entry point is `from torchbci.lupin import run_lupin`. It accepts a single-segment SpikeInterface recording with probe coordinates. The CPU implementation targets Lupin 2026.01 in SpikeInterface 0.105.4. Install the optional dependencies with `pip install '.[lupin]'` in the TorchBCI checkout.

```python
from torchbci.lupin import run_lupin

result = run_lupin(recording, "new-lupin-workdir", seed=42, n_jobs=1)
spikes = result.sorting.to_spike_vector()
sample_times = spikes["sample_index"]
unit_ids = result.sorting.unit_ids[spikes["unit_index"]]
```

Each call creates a new work directory and a float32 recording cache. The caller can inspect stage counts in `result.stage_counts`. For the Linux four-worker benchmark, the runner sets one PyTorch CPU thread before forking.

With a fixed `seed`, Lupin now chooses the examples for its first spike shape in a fixed order, uses the seed to choose five noise-calibration windows, and passes it to peak selection before clustering. It also averages template waveforms in a fixed order. Prototype training and template averaging use one worker. Clustering and template matching use the requested worker count. These controls use only the recording. Scoring against the known neuron happens after sorting.

To reproduce the earlier *sampling settings*, pass `deterministic_sampling=False`. That uses the configured worker count for prototype training and template averaging and lets calibration and peak selection draw independently. A fresh run under those settings can give a different result from a historical run.

| Figure 1B stage | Implementation used in these runs |
|---|---|
| Filter and reference | TorchBCI applies the Bessel filter, common median reference for at least 32 channels, and local whitening. |
| Motion correction | The optional DREDGE path uses SpikeInterface. Both original baselines and the port benchmarks use the default with this stage off. |
| Matched-filter detection | SpikeInterface fits the prototype. The shared TorchBCI detector calibrates its thresholds and finds events in chunks. |
| Iterative ISO-SPLIT on local SVD | The Lupin module selects peaks, configures and calls SpikeInterface’s clustering implementation, applies the estimated time shifts, and builds sparse templates with the reference estimators. |
| Augmented matching pursuit | The port runs the pursuit loop and extracts events with PyTorch. It reuses Wobble’s objective, peak search and subtraction routines. |
| Greedy merging | The shared TorchBCI merging block uses Lupin’s similarity lag and thresholds, with SpikeInterface’s statistical and analyzer routines. |

The short-window benchmark enables `check_reference=True`. It gives both pursuit implementations the same fitted templates and first second of traces and requires equality of every emitted event field. End-to-end tests fit each run independently. The final sorting contains spike times in input samples and the sorter’s native unit IDs.

### Full-recording CPU validation

Two fresh runs on each recording used seed 42, four CPU workers, and the default with motion correction off. Accuracy scores the best group against the one neuron with known spike times, using a 1 ms tolerance. The repeat check compares every native spike record and the full unit-ID map.

| Recording | Earlier port accuracy (runs 1 / 2) | Revised port accuracy (runs 1 / 2) | Exact repeat in revised pair |
|---|---|---|---|
| C14 | 59.43% / 61.08% | 72.54% / 72.54% | All 1,520,860 events and 458 unit IDs |
| C46 | 97.61% / 97.76% | 97.76% / 97.76% | All 1,885,745 events and 451 unit IDs |

On C14, the revised port's best group contained 4,086 known spikes and 205 extra spikes. The earlier runs recovered 4,557 and 4,415 known spikes and included 2,240 and 1,800 extras. Reducing the extra spikes raised accuracy even though the revised group missed more known spikes. These measurements cover this seed and these recordings.

One additional upstream run per recording used the same prototype-training, calibration, peak-selection and template-averaging controls as the port. The upstream known-neuron scores were 76.64% on C14 and 97.67% on C46. Across the entire sorting, original-to-port spike-time F1 was 92.11% on C14 and 94.06% on C46, using a one-sample tolerance. The upstream and port C14 detectors returned 686,083 and 686,084 candidates, respectively. On C46 the counts were 689,956 and 689,958.

When clustering received the same prepared C14 signal, noise levels and 726,451 saved detections, the revised port reproduced every original assignment. Both placed 687,705 spikes into 462 groups and left the same 38,746 unassigned. In a separate first-second check on C14, the pursuit step reproduced all 765 original events on shared templates. Comparison of three one-second C14 windows showed small numerical differences during preprocessing. Their effect on the final accuracy remains an open question.

The architecture follows the Lupin row of Figure 1B in [Garcia et al.](https://doi.org/10.7554/eLife.110588.1). The algorithm reference is the [SpikeInterface Lupin implementation](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/lupin.py).
