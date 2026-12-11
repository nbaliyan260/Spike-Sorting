<h1 align="center">Lupin in TorchBCI · 72.54% on C14 and 97.76% on C46</h1>

<p align="center"><strong>Both independent CPU runs produced identical spike times and group labels on each full recording.</strong></p>

Lupin 2026.01 comes from SpikeInterface 0.105.4. [Original Python implementation](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/lupin.py) · [Revised TorchBCI source](code/torchbci/lupin/sorter.py)

![Accuracy of the original, earlier port, revised port and controlled original on both recordings](figures/accuracy.svg)

<details>
<summary><strong>Full-recording accuracy and repeatability · exact values</strong></summary>

| Recording | Version | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---|---:|---:|---:|
| C14 | Original CPU | 68.77% | 74.49% | 0.6206 |
| C14 | Earlier TorchBCI CPU | 59.43% | 61.08% | 0.5848 |
| C14 | Revised TorchBCI CPU | **72.54%** | **72.54%** | **1.0000** |
| C14 | Original CPU with matched controls | 76.64% | — | — |
| C46 | Original CPU | 97.80% | 97.78% | 0.5381 |
| C46 | Earlier TorchBCI CPU | 97.61% | 97.76% | 0.5592 |
| C46 | Revised TorchBCI CPU | **97.76%** | **97.76%** | **1.0000** |
| C46 | Original CPU with matched controls | 97.67% | — | — |

</details>

Accuracy scores the best group against the known firing times of **one neuron** per recording. Repeatability compares **all groups** across two runs. Each controlled original ran once. [C14 original and earlier port](evidence/lupin_c14_full_original_vs_port_344318.json) · [C46 original and earlier port](evidence/lupin_c46_full_original_vs_port_344319.json) · [Revised and controlled results](evidence/lupin_port_seed42_20261210/summary.json)

<h2 align="center">How Lupin sorts a recording</h2>

1. **Prepare the signal.** Filter, reference and whiten the channels. Motion correction was switched off in these experiments.
2. **Find possible spikes.** Learn a typical spike shape. Use a matched filter and a noise threshold to find peaks that resemble it.
3. **Form groups.** Extract local waveform features, group spikes with iterative ISO-SPLIT and estimate a template for each group.
4. **Find overlapping spikes.** Score a template, subtract its shape, then search the remaining signal again.
5. **Merge and save.** Merge related groups and save spike times and group labels.

The earlier port connected these stages in TorchBCI. It used TorchBCI signal preparation, detection, the pursuit loop and merge orchestration. It reused SpikeInterface routines for prototype fitting, clustering, template estimation, scoring and subtraction. [Pipeline figure](figures/lupin_pipeline.png) · [Implementation and usage](code/torchbci/lupin/README.md) · [Earlier port source](../../04-four-port-comparison/repos/torchbci-official/torchbci/lupin/)

<h2 align="center">What changed in the revised CPU port</h2>

Two CPU runs could start with seed 42 and still learn different shapes. The first observed difference during detection was which parallel workers contributed training examples before collection stopped. Sharing both the training windows and the noise-calibration windows made the detection files identical. [Detection replay](evidence/lupin_c14_detection_replay_362383/comparison.json)

Even with the same **726,451** detections, the original grouping runs differed on **40,332** assignments after pairing the groups. The peak-selection call did not receive the sorter seed. It changed the order of tied spikes, which changed the examples used to learn waveform features. [Shared detections](evidence/lupin_c14_shared_peaks_362489/comparison.json) · [Clustering trace](evidence/lupin_c14_clustering_trace_362602/comparison.json)

The revised port collects prototype examples in a fixed order, passes the seed to noise calibration and peak selection, and averages template waveforms in a fixed order. With the same prepared C14 input, it reproduced all **462** original groups and all **38,746** rejected detections. With independent fits, the two revised runs agreed on every exported event on C14 (**1,520,860**) and C46 (**1,885,745**). [Shared-input test](evidence/lupin_port_seed42_20261210/shared_clustering.json) · [C14 export check](evidence/lupin_port_seed42_20261210/c14_native_check.json) · [C46 export check](evidence/lupin_port_seed42_20261210/c46_native_check.json)

**Why C14 accuracy rose.** The earlier port placed 2,240 and 1,800 extra spikes in the known neuron’s group. The revised port placed only 205 extra spikes there. It recovered fewer real spikes (4,086 versus 4,557 and 4,415), but the reduction in extra spikes raised the score. The controlled original still scored 76.64%. Small differences were already visible in signal preparation. How much they explain that gap remains open. [Counts and comparisons](evidence/lupin_port_seed42_20261210/summary.json)

<h2 align="center">What the GPU changed on full C14</h2>

**These 60 trials used the original Lupin pipeline.** Both configurations used the same recording, node, seed and four allocated CPUs. The GPU configuration moved Wobble template scoring to one RTX 5000 Ada and used one matching worker. The remaining stages ran on CPU.

| Original Lupin configuration | Runs | Mean accuracy ± SD | Mean full runtime | Mean repeatability | Exact pairs |
|---|---:|---:|---:|---:|---:|
| CPU | 30 | 65.72% ± 5.80 pp | 21 min 01 s | 0.6044 | 0 / 435 |
| CPU + GPU scoring | 30 | 65.16% ± 6.86 pp | 15 min 38 s | 0.6084 | 0 / 435 |

GPU scoring saved **5 min 23 s per full run** on average (25.6%). Mean accuracy was 0.56 percentage points lower. The timing measures the complete configuration through export. For the revised CPU port, the two full runs took **45:44 and 44:39 on C14**, and **33:34 and 32:14 on C46**. [CPU/GPU comparison](evidence/lupin_c14_cpu30_358378/cpu_gpu_comparison.json) · [CPU trials](evidence/lupin_c14_cpu30_358378/per_run.csv) · [GPU trials](evidence/lupin_c14_gpu30_358482/per_run.csv) · [Revised C14 timings](evidence/lupin_port_seed42_20261210/c14_port_pair.json) · [Revised C46 timings](evidence/lupin_port_seed42_20261210/c46_port_pair.json)

<h2 align="center">Reproduce and inspect the results</h2>

- **Run the port.** In a compatible TorchBCI checkout with the Lupin dependencies installed, overlay the modules under `code/torchbci/`. Pass a single-segment SpikeInterface recording with probe coordinates to `run_lupin`. Use a fresh work directory for each run. The full benchmarks used seed 42, four workers and one PyTorch thread per worker. [Usage example](code/torchbci/lupin/README.md) · [HPC launcher](scripts/hpc_lupin_port_pair.sbatch)
- **Check the setup.** The launchers retain the lab’s HPC paths. Supply the recording and known spike times at the paths expected by the manifest and runner, or adapt those paths to your installation. [C14 manifest](benchmarks/c14/dataset.json) · [C46 manifest](benchmarks/c46/dataset.json) · [Source hashes and job IDs](evidence/lupin_port_seed42_20261210/experiment.json)
- **Compare outputs.** Whole-recording timing F1 against the controlled original was 92.11% on C14 and 94.06% on C46. This compares spike times from all groups. [C14 comparison](evidence/lupin_port_seed42_20261210/c14_controlled_comparison.json) · [C46 comparison](evidence/lupin_port_seed42_20261210/c46_controlled_comparison.json)
- **Inspect the short tests.** The historical first-30-second pairs include original and port accuracy, repeatability and timing overlap. [C14](evidence/lupin_c14_first30s_original_vs_port_344314.json) · [C46](evidence/lupin_c46_first30s_original_vs_port_344315.json)
- **Inspect the figures and files.** [CPU accuracy plot](figures/cpu30_358378.png) · [GPU accuracy plot](figures/gpu30_358482.png) · [Experiment scripts](scripts/) · [Saved results](evidence/). From this folder, run `shasum -a 256 -c SHA256SUMS` to check the archive.
