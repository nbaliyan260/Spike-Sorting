# How the full-C14 benchmark was run

Seven sorters each processed the same full recording twice, giving 14 baseline runs. The [Week 1 report](../presentation/Spike_Sorting_Benchmark_Prog.pdf) records the two accuracy scores and the repeatability score for each sorter.

## Recording and reference

C14 is a paired recording from the CRCNS spe-1 dataset. The raw file contains 384 channels sampled at 30 kHz for about 18 minutes. The channel map identifies the 374 connected channels used for sorting. A separate measurement supplies the firing times of 5,428 spikes from one neuron. Each sorter sees the extracellular recording. The evaluator uses the reference times after sorting. [Dataset record](https://doi.org/10.6080/K0J67F4T) · [Input manifest](../benchmarks/c14/dataset.json) · [Acquisition and file checks](../reports/c14_acquisition.json)

## Implementations

Kilosort4 used the existing TorchBCI implementation. The other six runners call the respective reference implementations. SpyKING CIRCUS 1.1.0 and SpyKING CIRCUS 2 are separate entries in this benchmark.

| Sorter | Upstream source | C14 run script |
|---|---|---|
| Kilosort4 | [MBZUAI-Spike-Sorting/torchbci](https://github.com/MBZUAI-Spike-Sorting/torchbci) | [TorchBCI C14 runner](../scripts/hpc_c14_ks4_baseline.py) |
| SpyKING CIRCUS 1.1.0 | [spyking-circus/spyking-circus](https://github.com/spyking-circus/spyking-circus) | [Original sorter runner](../scripts/hpc_spyking_circus_v1.py) |
| HerdingSpikes2 | [mhhennig/HS2](https://github.com/mhhennig/HS2) | [Lightning runner](../scripts/hpc_herdingspikes_c14.py) |
| Klusta | [kwikteam/klusta](https://github.com/kwikteam/klusta) | [C14 runner and probe setup](../scripts/hpc_klusta_c14.py) |
| Tridesclous | [tridesclous/tridesclous](https://github.com/tridesclous/tridesclous) | [C14 runner](../scripts/hpc_tridesclous_c14.py) |
| SpyKING CIRCUS 2 | [SpikeInterface/spikeinterface](https://github.com/SpikeInterface/spikeinterface) | [SpikeInterface runner](../scripts/hpc_spykingcircus2_c14.py) |
| Lupin | [SpikeInterface/spikeinterface](https://github.com/SpikeInterface/spikeinterface) | [SpikeInterface runner](../scripts/hpc_lupin_c14.py) |

## Scoring and verification

Each pair used the same sorter settings on the same input. Each run saved its spike times and group labels. For accuracy, the evaluator takes the group that best matches the known neuron. A detected spike can match one known spike within 1 ms, or 30 samples. The score is matches divided by the sum of matches, extra spikes and missed spikes.

Repeatability compares the two runs across all groups with a one-sample timing tolerance. The score gives 40% weight to groups recovered almost unchanged, 40% to spike agreement within paired groups, and 20% to agreement on spike times across the recording. The saved arrays also allow a direct check of exact equality. [Evaluation code](../scripts/evaluate_spike_sorting.py) · [Scoring tests](../tests/test_spike_evaluation.py)

## Reading a result

In the full Kilosort4 runs, 4,078 known spikes matched, 309 extra spikes entered the best group and 1,350 known spikes were missed. Both runs scored 71.08% on the known neuron. Their saved outputs matched exactly. The verification file records the counts behind the score. [Kilosort4 verification](../reports/kilosort4_c14_full_verification.json) · [All seven results](../README.md)
