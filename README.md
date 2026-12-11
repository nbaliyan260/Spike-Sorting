# Spike Sorting · Benchmarking and Porting Four Sorters to TorchBCI

How accurately does a spike sorter recover a neuron’s firing times, how consistently does it group spikes, and how long does it take? We first benchmarked **12 original sorters on C14**, then adapted **four sorters to TorchBCI** and tested them on short and full recordings of **C14 and C46**. Each recording has independently measured firing times for one neuron.

**Start with the [Week 6 comparison](06-original-vs-torchbci-ports/README.md)** for the original, earlier port and updated port results side by side. Each sorter report below includes its code, figures, test settings and saved evidence.

## What changed in the four ports?

| Sorter report | Change in TorchBCI | Result on the full recordings |
|---|---|---|
| [SpyKING CIRCUS 2](06-original-vs-torchbci-ports/01-spyking-circus-2/README.md) | A final cleanup removes weak spike assignments from groups with many unusually close spikes. | C14 accuracy rose from **39.66% to 54.98%**. C46 held at **97.13%**. |
| [Lupin](06-original-vs-torchbci-ports/02-lupin/README.md) | We fixed how the port samples training examples and averages spike shapes. | The two C14 scores rose from **59.43% and 61.08%** to **72.54% in both runs**. Both C46 runs scored **97.76%**. |
| [Tridesclous2 (TDC 2)](06-original-vs-torchbci-ports/03-tdc-2/README.md) | We fixed four choices in signal preparation, spike selection, template averaging and detector calibration. | Both runs produced **identical spike times and group labels** on each recording. Accuracy was **62.82% on C14** and **96.67% on C46**. |
| [DARTsort](06-original-vs-torchbci-ports/04-dartsort/README.md) | An optional second fit checks uncertain group assignments while preserving spike times. | The weaker C14 fit rose from **77.27% to 84.09%**. On C46 the two reviewed scores were **94.30% and 94.24%**, using the same fits with their roles reversed. |

## Did the GPU save time?

The full-C14 benchmark covered **30 runs per setting**. The four sorters above accounted for **240 runs**. Three additional SpikeSift settings brought the wider benchmark to **330 runs**.

| Sorter | Full-run timing result |
|---|---|
| SpyKING CIRCUS 2 | All 90 trials ran on CPU. With a fixed seed and deterministic detection, all **435 pairs** in that 30-run setting matched exactly. |
| Lupin | **21 min 01 s** on CPU and **15 min 38 s** with GPU template scoring. The GPU configuration saved **5 min 23 s** per run on average. |
| TDC 2 | **7 min 00 s** with CPU detection and **7 min 39 s** with GPU detection. The GPU configuration took **39 s longer** per run on average. |
| DARTsort | The 30 original runs averaged **32 min 18 s** using both CPU and GPU. A matched CPU-only benchmark remains open. |

The timers above cover the original benchmark configurations. The Week 6 report gives the updated port timings for each recording and states which stages each timer included. [Individual benchmark runs](05-repeatability-and-gpu/30-run-results/all-runs.csv) · [Updated port timings](06-original-vs-torchbci-ports/README.md)

## How to read the results

- **Accuracy** measures recovery of the one known neuron. We match firing times within one millisecond and divide the number of matches by the sum of matched, extra and missed spikes.
- **Repeatability** compares all spike groups across two runs of the same version. An exact repeat means every saved spike time and group label matched.
- **Original–port agreement** compares outputs from the two implementations. Spike-time F1 compares when spikes occurred across the recording. Paired-group F1 also checks which spikes stayed together.

## Weekly experiments

| Week | What was tested | Where to start |
|---|---|---|
| [1 · Seven-sorter baseline](01-seven-sorter-baseline/README.md) | Seven sorters, two full C14 runs each. The same scoring code was checked first on simulated data. | [Methods and sources](01-seven-sorter-baseline/implementation/THESIS_IMPLEMENTATION_GUIDE.md) |
| [2 · Twelve-sorter benchmark](02-twelve-sorter-benchmark/README.md) | Five additions brought the C14 comparison to 24 reported runs across 12 sorters. | [Results and spike counts](02-twelve-sorter-benchmark/reports/C14_BENCHMARK_REPORT.txt) |
| [3 · First TorchBCI ports](03-first-two-torchbci-ports/README.md) | SpyKING CIRCUS 2 and DARTsort ran twice on short and full C14 and C46. Individual stages were checked against the originals. | [Port modules](03-first-two-torchbci-ports/repos/torchbci-official/torchbci/) |
| [4 · Four-port comparison](04-four-port-comparison/README.md) | Lupin and TDC 2 completed the four-sorter comparison. It covers accuracy, repeatability and agreement with the original. | [Short and full recording results](04-four-port-comparison/README.md#results) |
| [5 · Repeatability and GPU tests](05-repeatability-and-gpu/README.md) | Eleven settings were tested 30 times each on full C14. Follow-up checks traced where the port outputs changed. | [Results by setting](05-repeatability-and-gpu/30-run-results/README.md) · [330 individual runs](05-repeatability-and-gpu/30-run-results/all-runs.csv) · [Original and updated SpyKING CIRCUS 2 scores](05-repeatability-and-gpu/README.md#spyking-circus-2-on-full-c14-and-c46) |
| [6 · From Original Sorters to TorchBCI Ports](06-original-vs-torchbci-ports/) | Original and updated ports on C14 and C46, with accuracy, repeatability and runtime. | [Four sorter reports](06-original-vs-torchbci-ports/README.md) |

## Working with the code

For a revised port, open its Week 6 sorter report above and follow its environment and run instructions. For the earlier ports, the Week 3 and Week 4 folders contain the modules used in those comparisons. The archived HPC launchers use lab-specific paths. Set the recording, output and scratch paths for your machine.

To check the evaluator from the repository root with NumPy and SciPy installed:

```bash
python -m unittest discover -s 01-seven-sorter-baseline/tests -p 'test_spike_evaluation.py'
```

[C14 recording manifest](01-seven-sorter-baseline/benchmarks/c14/dataset.json) · [C46 recording manifest](03-first-two-torchbci-ports/benchmarks/c46/dataset.json) · [Dataset reference](https://doi.org/10.6080/K0J67F4T) · [Upstream revisions](upstream-checkouts.tsv) · [Published file checksums](file-index.tsv)
