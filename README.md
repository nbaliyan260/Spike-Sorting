# Spike-Sorting

How well does a spike sorter recover a known neuron, and does it give the same answer when run twice? This repository follows those questions from the original sorters on C14 to their TorchBCI ports on C14 and C46. The project also measures runtime and checks whether moving selected steps to a GPU changes the output.

## Where to start

The [Week 1 benchmark](01-seven-sorter-baseline/README.md) covers seven sorters, each run twice on the same full C14 recording. A separate measurement gives the firing times of one neuron, so each run can be scored against the same reference. Comparing the two runs also shows whether the sorter found the same spikes and kept them in the same groups.

For example, SpyKING CIRCUS 1.1.0 and HerdingSpikes2 both repeated their outputs exactly. Their accuracy on the known neuron was 78.69% and 4.57%, respectively. The [Week 1 final report (PDF)](01-seven-sorter-baseline/presentation/Spike_Sorting_Benchmark_Prog.pdf) gives the results for all seven sorters.

[Week 2](02-twelve-sorter-benchmark/README.md) expands the C14 benchmark to 12 sorters. It lists all 24 reported run scores and links each of the five additions to its source, run script, setup and results.

[Week 3](03-first-two-torchbci-ports/README.md) shows how SpyKING CIRCUS 2 and DARTsort were adapted for TorchBCI. It links the module code, stage checks and results from 16 port runs on C14 and C46.

[Week 4](04-four-port-comparison/README.md) adds Lupin and Tridesclous2. It compares the four ports on C14 and C46 and links the run records, source versions and original-versus-port agreement scores.

[Week 5](05-repeatability-and-gpu/README.md) reports 330 full-C14 trials, the CPU/GPU stage comparisons and follow-up checks on the TorchBCI ports.

## Reports and results

| Benchmark | Report date |
|---|---|
| [Seven sorters on C14](01-seven-sorter-baseline/README.md) | 12 November 2026 |
| [Twelve sorters on C14](02-twelve-sorter-benchmark/README.md) | 19 November 2026 |
| [First two TorchBCI ports](03-first-two-torchbci-ports/README.md) | 26 November 2026 |
| [Four ports on C14 and C46](04-four-port-comparison/README.md) | 2 December 2026 |
| [Repeatability and CPU/GPU comparisons](05-repeatability-and-gpu/README.md) | 10 December 2026 |

## Methods, code and data

The [Week 1 methods and sources](01-seven-sorter-baseline/implementation/THESIS_IMPLEMENTATION_GUIDE.md) link the C14 dataset, the seven implementations, their run scripts and the scoring tests. The [file index](file-index.tsv) lists the files in each update and their SHA-256 checksums. The raw recording is available through the dataset reference.

The numbered folders contain each phase’s additions. To use shared scripts, combine the folders in order in a separate working directory. Check the paths, dependencies and scheduler settings in the run script for the experiment.

For the TorchBCI ports, start from the lab checkout at `29b5064` and apply the phase’s files under `repos/torchbci-official/` in order. The saved run records identify the software used for each experiment.
