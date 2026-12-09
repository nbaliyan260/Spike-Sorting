# Week 1. Seven spike sorters on C14

12 November 2026 · [Week 1 final report (PDF)](presentation/Spike_Sorting_Benchmark_Prog.pdf)

If a sorter gives the same answer twice, how well does that answer match the recording? I tested seven spike sorters on C14 to measure both accuracy and repeatability. These runs give me a reference for checking what changes when I adapt a sorter for TorchBCI.

## What I ran

C14 is an electrical recording from 374 connected channels. It lasts about 18 minutes, with 30,000 readings per second on each channel. A separate measurement recorded the times of 5,428 spikes from one neuron. I used those times to check each sorter’s output after it finished.

I first checked the scoring code on simulated MEArec data. I then ran each sorter twice on the full C14 recording, keeping its settings the same for both runs. That gave 14 baseline runs. For each run, I saved when the sorter found each spike and which spikes it grouped together as a possible neuron. I used the existing TorchBCI implementation of Kilosort4 and the reference implementations of the other six sorters.

## How to read the scores

- **Accuracy** asks how well the sorter recovered the one neuron whose firing times we know. I scored the sorter’s best-matching group. Each known spike could match one detected spike within 1 millisecond. The score is the number of matches divided by the total of matches, extra spikes in that group, and missed known spikes.
- **Repeatability** asks how closely two runs of the same sorter agree across the whole recording. It checks whether spikes appeared at the same times and stayed in the same groups. A score closer to 1 means closer agreement. I also checked the saved times and group labels directly for an exact match.

| Sorter | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---:|---:|---:|
| Kilosort4 (TorchBCI) | 71.08% | 71.08% | 1.0000 |
| SpyKING CIRCUS 1.1.0 | 78.69% | 78.69% | 1.0000 |
| HerdingSpikes2 Lightning | 4.57% | 4.57% | 1.0000 |
| Klusta | 41.11% | 41.11% | 1.0000 |
| Tridesclous | 47.53% | 48.06% | 0.6373 |
| SpyKING CIRCUS 2 | 49.24% | 44.70% | 0.5840 |
| Lupin | 68.77% | 74.49% | 0.6206 |

SpyKING CIRCUS 1.1.0 had the highest accuracy on this neuron, at 78.69% in both runs. HerdingSpikes2 also produced identical spike times and labels twice, yet its accuracy was 4.57%. Both sorters repeated their results exactly. Only the comparison with the known neuron revealed how different those results were in accuracy.

## Files behind the results

- [Week 1 final report (PDF)](presentation/Spike_Sorting_Benchmark_Prog.pdf) includes the seven-sorter results and the follow-up tests with different settings.
- [C14 recording details](benchmarks/c14/dataset.json) describe the input and the reference spikes.
- [Run scripts](scripts/) show how the sorters were run. The [scoring code](scripts/evaluate_spike_sorting.py) and [scoring tests](tests/test_spike_evaluation.py) show how the comparisons were checked.
- [Run outputs](results/) and [verification reports](reports/) contain the saved measurements.
- [Benchmark method and sources](implementation/THESIS_IMPLEMENTATION_GUIDE.md) links each sorter to its upstream code and the script used on C14.
