# TDC 2 CPU port on C14 and C46

## Final port with all four controls

The final implementation also fixes the five calibration samples used to set thresholds inside the fine spike detector. This was the last difference found after both runs built identical templates. The diagnostic short-C14 pair scored 84.82% twice, with repeatability 1.0000 and identical native spike vectors, unit IDs, saved times and labels.

| Recording | Earlier port accuracy | Final port accuracy, runs 1 / 2 | Earlier → final repeatability | Exact native and saved outputs | Matched original accuracy |
|---|---:|---:|---:|---|---:|
| C14 | 63.89% / 62.00% | 62.82% / 62.82% | 0.6379 → 1.0000 | Yes | 62.95% |
| C46 | 96.67% / 96.74% | 96.67% / 96.67% | 0.5748 → 1.0000 | Yes | 96.54% |

| Recording | Run | Matched | Extra | Missed | Minutes |
|---|---|---:|---:|---:|---:|
| C14 | 1 | 4634 | 1949 | 794 | 24.7 |
| C14 | 2 | 4634 | 1949 | 794 | 24.9 |
| C14 | Original | 4630 | 1927 | 798 | 7.7 |
| C46 | 1 | 6592 | 16 | 211 | 18.8 |
| C46 | 2 | 6592 | 16 | 211 | 18.7 |
| C46 | Original | 6591 | 24 | 212 | 7.3 |

Runtime on the port includes tracing and export. The controlled original uses the same sampling choices and its own independently fitted preprocessing, templates and groups. Exact repeatability applies only to the pairs checked.

**What changed for the known neuron.** On C14 the port matched 4,634 spikes, included 1,949 extra spikes and missed 794. The best group already had these counts before final merging. On C46 the port matched 6,592 spikes, included 16 extra and missed 211. The four controls made the saved results reproducible in these runs. The known-neuron accuracy stayed within the range of the two earlier port runs on each recording, up to rounding.

**Agreement with the original.** Both versions fitted their own models. Each full recording had two final port runs and one controlled original run.

| Recording | Spike-time F1 | Paired-group F1 | First unequal fingerprint shared by both traces |
|---|---:|---:|---|
| C14 | 94.14% | 88.19% | whitening matrix |
| C46 | 96.29% | 98.90% | whitening matrix |

[Final C14 pair](c14_full_final-port-1_vs_final-port-2.json) · [Final C46 pair](c46_full_final-port-1_vs_final-port-2.json) · [C14 original comparison](c14_full_original-seeded-fine_vs_final-port-1.json) · [C46 original comparison](c46_full_original-seeded-fine_vs_final-port-1.json)

The CPU port exposes these controls through `run_tridesclous2(recording, work_dir, seed=42, deterministic_sampling=True)`. The default keeps the earlier sampling behavior. The comparison scripts independently matched the saved spikes to ground truth and verified the exports against each sorter’s native spike vector and unit IDs. [Sorter](../../code/torchbci/tridesclous2/sorter.py) · [Fine detector calibration](../../code/torchbci/tridesclous2/matching.py) · [Verification script](../../scripts/compare_tdc2_stage_trials.py) · [HPC source checksums](hpc_final_source_sha256.txt)

## First 30 seconds of C14

Each run started from the raw recording in a fresh Python process. Accuracy scores one neuron with 103 known spikes. Repeatability compares all groups across two runs.

| Setting | Run 1 accuracy | Run 2 accuracy | Repeatability | First observed difference |
|---|---:|---:|---:|---|
| Current port, sorter seed 42 | 85.45% | 87.16% | 0.6383 | Random time windows used to estimate whitening weights |
| Same settings with whitening seed 42 | 84.82% | 84.07% | 0.8664 | Order of peaks at tied sample times before clustering |
| Fixed whitening and peak-selection seeds | 84.82% | 84.82% | 0.9335 | Estimated spike shapes (templates) |
| Same controls with one worker averaging templates | 84.82% | 84.82% | 0.9861 | Events returned by template matching |
| Same controls with a fixed seed for fine detection | 84.82% | 84.82% | 1.0000 | All traced stages and saved outputs matched |

The baseline runs selected different half-second windows and detected 9,308 and 9,024 candidate spikes. Fixing whitening gave both runs the same prepared signal, noise estimates and candidate events. The selection step then gave the same sample times in the same order, but the channel and amplitude entries differed. SpikeInterface shuffles candidates and sorts by time. Candidates at the same time can therefore appear in a different order. The runs went on to produce different clustering labels.

The 30-second runs also checked the modular detector against the original detector on the same prepared signal. Greedy pursuit was checked against the original on the first second with the same templates. Independent final exports were scored against the known neuron and checked against native spike times and unit labels.

[Baseline pair](c14_first30s_baseline-1_vs_baseline-2.json) · [Fixed-whitening pair](c14_first30s_fixed-whitening-1_vs_fixed-whitening-2.json) · [Slurm job record](submission.json)

With whitening and peak selection both fixed, the two short runs had equal clustering labels and unit IDs. The first differing stage was template estimation. The known-neuron accuracies were equal, although the complete saved spike times and labels differed. [Selection control pair](c14_first30s_fixed-whitening-and-selection-1_vs_fixed-whitening-and-selection-2.json)

The fine detector calibrates its threshold on five recording windows. With the final sampling seed fixed, fresh runs matched exactly on short C14. The normal port entry point also reproduced the diagnostic output. [Fine-detector pair](c14_first30s_fixed-fine-detector-1_vs_fixed-fine-detector-2.json) · [Port implementation check](c14_first30s_fixed-fine-detector-1_vs_final-port-1.json)

## Full-recording reference measurements

One run of the original SpikeInterface implementation with whitening seed 42 scored **62.44% on C14** (4,639 matched, 2,002 extra, 789 missed) and **96.92% on C46**. Each score describes its recording's one known neuron. The revised port and the fully matched reference are separate Slurm jobs.

[Original on C14](runs/c14-full-363685/original-fixed-whitening/verified.json) · [Original on C46](runs/c46-full-363686/original-fixed-whitening/verified.json)

## Intermediate full results with three controls

Each version started from the raw data. The revised port fixed the whitening seed, peak-selection seed and template averaging order. The matched original used the same three controls. The final detector in these full runs used its original sampling rule. Accuracy is for the one labelled neuron. Repeatability covers all saved spike groups.

| Recording | Earlier port accuracy, runs 1 / 2 | Revised port accuracy, runs 1 / 2 | Earlier → revised repeatability | Matched original accuracy (one run) |
|---|---:|---:|---:|---:|
| C14 | 63.89% / 62.00% | 62.53% / 63.33% | 0.6379 → 0.9648 | 62.77% |
| C46 | 96.67% / 96.74% | 96.61% / 96.67% | 0.5748 → 0.9388 | 96.47% |

These are two runs per port on each recording. The matching settings increased repeatability. Accuracy stayed in the same range on these two recordings.

## Where the scores came from

| Recording and run | Matched known spikes | Extra spikes | Missed known spikes | Elapsed time including port tracing and export |
|---|---:|---:|---:|---:|
| C14 run 1 | 4633 | 1981 | 795 | 25.0 min |
| C14 run 2 | 4623 | 1872 | 805 | 23.0 min |
| C46 run 1 | 6587 | 15 | 216 | 19.0 min |
| C46 run 2 | 6592 | 16 | 211 | 18.7 min |

The port times include stage tracing. They should not be used to claim a speedup against the original.

## Original and port with three controls

| Recording | Spike-time F1 | Paired-group F1 | First recorded stage with unequal fingerprints |
|---|---:|---:|---|
| C14 | 93.61%–93.80% | 87.60%–87.72% | whitening matrix |
| C46 | 94.95%–95.02% | 96.50%–96.55% | whitening matrix |

Each range compares the same controlled original with two independently fitted port runs. The timing score pools all spikes. The paired-group score checks agreement within matched groups. Differences in whitening weights can originate earlier in preprocessing.
