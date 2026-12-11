# Spike-Sorting

## Overview

Spike sorters detect spikes in an electrode recording and group them by the neuron that likely produced them. This repository compares sorters on C14, then follows four of them into TorchBCI on C14 and C46. Both recordings include independently measured firing times for one neuron. That reference makes it possible to check how well the sorter recovered its spikes.

The experiments also track how long a run takes, whether the same code gives the same answer twice, and whether the original and the port find the same spikes. The four ports are **SpyKING CIRCUS 2, Lupin, Tridesclous2 (TDC 2), and DARTsort**.

## Weekly experiments

| Week | What was tested | Where to start |
|---|---|---|
| [1 · Seven-sorter baseline](01-seven-sorter-baseline/README.md) | Seven sorters, two full C14 runs each. The same scoring code was checked first on simulated data. | [Methods and sources](01-seven-sorter-baseline/implementation/THESIS_IMPLEMENTATION_GUIDE.md) |
| [2 · Twelve-sorter benchmark](02-twelve-sorter-benchmark/README.md) | Five additions brought the C14 comparison to 24 reported runs across 12 sorters. | [Results and spike counts](02-twelve-sorter-benchmark/reports/C14_BENCHMARK_REPORT.txt) |
| [3 · First TorchBCI ports](03-first-two-torchbci-ports/README.md) | SpyKING CIRCUS 2 and DARTsort ran twice on short and full C14 and C46. Individual stages were checked against the originals. | [Port modules](03-first-two-torchbci-ports/repos/torchbci-official/torchbci/) |
| [4 · Four-port comparison](04-four-port-comparison/README.md) | Lupin and TDC 2 completed the four-sorter comparison. It covers accuracy, repeatability and agreement with the original. | [Short and full recording results](04-four-port-comparison/README.md#results) |
| [5 · Repeatability and GPU tests](05-repeatability-and-gpu/README.md) | Eleven settings were tested 30 times each on full C14. Follow-up checks traced where the port outputs changed. | [Results by setting](05-repeatability-and-gpu/30-run-results/README.md) · [330 individual runs](05-repeatability-and-gpu/30-run-results/all-runs.csv) · [Original and updated SpyKING CIRCUS 2 scores](05-repeatability-and-gpu/README.md#spyking-circus-2-on-full-c14-and-c46) |
| [6 · From Original Sorters to TorchBCI Ports](06-original-vs-torchbci-ports/) | Original and updated ports on C14 and C46, with accuracy, repeatability and runtime. | [Four sorter reports](06-original-vs-torchbci-ports/README.md) |

## How to read the results

| Measure | What is compared? |
|---|---|
| Accuracy | The best-matching output group and the known neuron. The score is matched spikes divided by matched, extra and missed spikes combined. |
| Repeatability | Two runs of the same version. The score takes account of spike times and which spikes stayed together. Exact equality can also be checked directly from saved times and labels. |
| Original–port agreement | One original run and one TorchBCI run. Spike-time F1 measures agreement across all spikes. Paired-group F1 measures agreement within matched groups. |
| Runtime | Elapsed time for the work identified in the run record. Check which stages, workers and devices the timer includes. |

## Working with the code

Each numbered folder contains that week's additions. Start with its README to find the run script, input and results for a particular test. To rerun a port, use the full TorchBCI checkout at `29b5064`, then apply the published files under `repos/torchbci-official/` in week order. Set the recording paths, software environment and scheduler options for your machine.

To check the evaluator from the repository root with NumPy and SciPy installed:

```bash
python -m unittest discover -s 01-seven-sorter-baseline/tests -p 'test_spike_evaluation.py'
```

[C14 recording manifest](01-seven-sorter-baseline/benchmarks/c14/dataset.json) · [C46 recording manifest](03-first-two-torchbci-ports/benchmarks/c46/dataset.json) · [Dataset reference](https://doi.org/10.6080/K0J67F4T) · [Upstream revisions](upstream-checkouts.tsv) · [Published file checksums](file-index.tsv)
