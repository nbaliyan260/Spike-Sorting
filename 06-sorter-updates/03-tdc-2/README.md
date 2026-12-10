<h1 align="center">Tridesclous2 · Repeating the full C14 and C46 results in TorchBCI</h1>

<p align="center"><strong>Four sampling controls made both CPU runs agree on every saved spike time and group label. Accuracy was 62.82% on C14 and 96.67% on C46.</strong></p>

TDC 2 is the Tridesclous2 sorter in SpikeInterface 0.105.4. [Original Python implementation](https://github.com/SpikeInterface/spikeinterface/blob/0.105.4/src/spikeinterface/sorters/internal/tridesclous2.py) · [Revised TorchBCI implementation](code/torchbci/tridesclous2/sorter.py)

![Full-recording accuracy for the original and the two TorchBCI ports](figures/accuracy.svg)

<details>
<summary><strong>Full-recording accuracy and repeatability · exact values</strong></summary>

| Recording | CPU version | Accuracy, run 1 | Accuracy, run 2 | Repeatability |
|---|---|---:|---:|---:|
| C14 | Original | 65.29% | 61.98% | 0.6855 |
| C14 | Earlier TorchBCI port | 63.89% | 62.00% | 0.6379 |
| C14 | Revised TorchBCI port | **62.82%** | **62.82%** | **1.0000** |
| C14 | Original with matched controls | 62.95% | — | — |
| C46 | Original | 97.05% | 97.18% | 0.6753 |
| C46 | Earlier TorchBCI port | 96.67% | 96.74% | 0.5748 |
| C46 | Revised TorchBCI port | **96.67%** | **96.67%** | **1.0000** |
| C46 | Original with matched controls | 96.54% | — | — |

</details>

Accuracy measures recovery of one independently recorded neuron. Repeatability measures agreement across all sorted groups. Each matched-control original ran once. The improvement demonstrated on both recordings was **repeatability**. Accuracy stayed within the earlier port’s observed range to the precision shown. [Earlier C14 results](evidence/tdc2_c14_full_original_vs_port_344968.json) · [Earlier C46 results](evidence/tdc2_c46_full_original_vs_port_344969.json) · [Final CPU comparisons](evidence/tdc2_port_trace_20261210/RESULTS.md)

<h2 align="center">How the original and port process spikes</h2>

1. **Prepare the signal.** Filter, reference and whiten the recording. Motion correction was off in these tests.
2. **Detect peaks.** Keep the strongest nearby negative peak that clears the channel’s noise threshold.
3. **Group spikes.** Compare local waveform features using iterative ISO-SPLIT, then estimate a representative shape for each group.
4. **Match templates.** Fit spike shapes to the signal, subtract them and search again.
5. **Clean and merge.** Merge related groups, then save spike times and group labels.

TorchBCI implements local peak detection and controls the order of the fitting passes. It reuses TorchBCI signal preparation and merging, and SpikeInterface clustering, template estimation and per-pass fitting. On the shared inputs in the four historical short tests, the detectors agreed over 30 seconds and pursuit agreed on the first second. [Module guide](code/torchbci/tridesclous2/README.md) · [Short- and full-run evidence](evidence/tdc2_port_c14_c46.json) · [Earlier port](../../04-four-port-comparison/repos/torchbci-official/torchbci/tridesclous2/)

<h2 align="center">What made the revised runs agree</h2>

Seed 42 alone left several sampling choices open. On the first 30 seconds of C14, fixing one choice at a time showed where the next difference appeared.

| Controls applied in sequence | Repeatability | First difference still visible |
|---|---:|---|
| Sorter seed 42 | 0.6383 | Windows used to estimate whitening weights |
| Fix the whitening windows | 0.8664 | Order of peaks with the same sample time |
| Also seed peak selection | 0.9335 | Estimated template shapes |
| Also average templates in a fixed order | 0.9861 | Events returned by fine matching |
| Also fix the five fine-detector calibration windows | **1.0000** | Every traced stage and saved output matched |

On full C14, the revised port recovered **4,634** known spikes, included **1,949** extra spikes and missed **794**. On C46, the corresponding counts were **6,592**, **16** and **211**. Against the independently fitted controlled original, whole-recording spike-time F1 was **94.14%** on C14 and **96.29%** on C46. [C14 pair](evidence/tdc2_port_trace_20261210/c14_full_final-port-1_vs_final-port-2.json) · [C46 pair](evidence/tdc2_port_trace_20261210/c46_full_final-port-1_vs_final-port-2.json) · [Stage-by-stage comparisons](evidence/tdc2_port_trace_20261210/RESULTS.md)

<h2 align="center">Can another template explain some extra C14 spikes?</h2>

In a separate experiment on **one preselected C14 group**, 2,769 assignments were checked against competing shapes on overlapping electrodes. When a competitor fit the recorded signal better, the rule could mark the assignment as ambiguous. Each rule gave the same output in both runs.

| Full C14, group 802 | Matched | Extra | Missed | Accuracy |
|---|---:|---:|---:|---:|
| Deterministic port | 4,634 | 1,949 | 794 | 62.82% |
| Prespecified strong-fit rule | 4,624 | 1,789 | 804 | **64.07%** |
| Exploratory, looser rule | 4,585 | 1,302 | 843 | **68.13%** |

The strong rule removed 160 extras at a cost of 10 genuine matches after rescoring. The looser rule removed 647 extras at a cost of 49 genuine matches. Both rules still need validation on C46 and across other groups. The 96.67% C46 result belongs to the deterministic port before either rule. [Protocol](evidence/tdc2_rival_shapes_20261210/PROTOCOL.md) · [Results and saved outputs](evidence/tdc2_rival_shapes_20261210/RESULTS.md) · [Earlier accuracy investigation](evidence/tdc2_group_accuracy_20261210/RESULTS.md)

<h2 align="center">CPU and GPU detection on full C14</h2>

The hardware study used **original TDC 2**. Only detection moved to the RTX 5000 Ada. Each configuration ran 30 times on the same node with seed 42 and four allocated CPU cores.

| Configuration | Runs | Mean accuracy ± SD | Mean full runtime | Mean repeatability | Exact pairs |
|---|---:|---:|---:|---:|---:|
| Original CPU detector | 30 | 64.67% ± 1.43 pp | 7 min 00 s | 0.6633 | 0 / 435 |
| Torch GPU detector, other stages on CPU | 30 | 64.58% ± 3.89 pp | 7 min 39 s | 0.6627 | 0 / 435 |

The GPU configuration took **39 seconds longer per full run** on average. This comparison changes the detector implementation and worker configuration as well as the device. In a separate device-only test, the same Torch detector matched all 257,153 candidates on CPU and GPU. The revised CPU port took 24.7 and 24.9 minutes on C14 and 18.8 and 18.7 minutes on C46, including stage tracing and export. [CPU/GPU study](evidence/tdc2_c14_matched_358189/comparison.json) · [CPU trials](evidence/tdc2_c14_matched_358189/per_run.csv) · [GPU trials](evidence/tdc2_c14_gpu_30_356852/per_run.csv) · [Device-only check](evidence/tdc2_c14_matched_358189/detector.json)

![Full C14 accuracy and variability for CPU and GPU detection](figures/cpu_gpu_accuracy.png)

<h2 align="center">Run the port and verify the archive</h2>

Install the Tridesclous2 dependencies in a compatible TorchBCI checkout and overlay the modules from this folder’s `code/torchbci/`. Pass one SpikeInterface recording segment with probe coordinates and a fresh work directory for each fit. The historical default uses the earlier sampling policy. To reproduce the revised CPU configuration, enable the controls explicitly.

```python
from torchbci.tridesclous2 import run_tridesclous2

result = run_tridesclous2(
    recording, "fresh-tdc2-run", n_jobs=4, seed=42, deterministic_sampling=True
)
```

- **Inputs and execution.** The manifests identify the recordings and known firing times. HPC scripts retain the lab’s paths. Set those paths for your installation. [C14 manifest](benchmarks/c14/dataset.json) · [C46 manifest](benchmarks/c46/dataset.json) · [Scripts](scripts/)
- **Code provenance.** The four TDC 2 module files match their recorded HPC hashes. The archived stage-tracing script is the local diagnostic version. Its hash differs from the final HPC launcher’s recorded copy. [Source fingerprints](evidence/tdc2_port_trace_20261210/hpc_final_source_sha256.txt)
- **Verification.** The two final port exports and the controlled original are included for each recording, along with native vectors, unit IDs and comparison reports. The C14 rival-rule exports are included for both runs. From this folder, run `shasum -a 256 -c SHA256SUMS` to verify the files. [C14 exports](evidence/tdc2_port_trace_20261210/runs/c14-full-363810/) · [C46 exports](evidence/tdc2_port_trace_20261210/runs/c46-full-363811/) · [Independent scoring code](scripts/compare_tdc2_stage_trials.py)
