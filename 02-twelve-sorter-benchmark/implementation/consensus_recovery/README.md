# Consensus spike recovery on C14

This prototype uses three spike sorters already present in the project. It keeps DARTsort's units and events and tries to recover spikes it missed. It operates on saved spike times and labels. On a new recording, all three input sorters must first process the same recording on the same sample clock.

## Method

1. For each DARTsort unit, separately find the SpyKING CIRCUS and TorchBCI Kilosort4 units with the highest spike-time F1 agreement. A match must be each unit's best match in both directions, have F1 of at least 0.5, and have at least 20 one-to-one coincidences. The 0.4 ms coincidence window corresponds to 12 samples on C14. Ties use ascending unit ID.
2. When both units qualify, pair their spike times one-to-one within 0.4 ms and take the midpoint sample of each pair, rounded down. Add it only if it is more than 1 ms away from an existing DARTsort event in that unit and from any previously added event there. Keep every original unit, including units without qualifying peers.
3. Apply the rule across the full recording and to all units. The inference script accepts no ground truth file, known unit ID or target score. Scoring is a separate command.

The choice of these three sorters was informed by their historical C14 performance. The two run indices stay paired across sorters. Both experiments reuse archived sorter outputs. There was no new end-to-end timing measurement. Multi-sorter consensus has precedent in [SpikeInterface](https://spikeinterface.readthedocs.io/en/latest/modules/comparison.html).

## Full C14 results

| Archived input pair | Method | Run 1 accuracy | Run 2 accuracy | Repeatability |
|---|---|---:|---:|---:|
| Selected thesis pair | DARTsort | 82.67% | 79.70% | 0.4993 |
| Selected thesis pair | Consensus recovery | 85.85% | 84.79% | 0.5101 |
| Earlier DARTsort pair | DARTsort | 79.79% | 70.68% | 0.5178 |
| Earlier DARTsort pair | Consensus recovery | 84.68% | 82.22% | 0.5261 |

Accuracy is the best cluster's TP / (TP + FP + FN) for C14's single paired neuron, using one-to-one matching within 1 ms. In the selected pair, the method recovered 195 and 298 more reference spikes and introduced 20 and 19 additional false positives. The project repeatability measure uses one-sample matching across both full sorting outputs. It weights matched-unit recovery and mean matched-unit F1 at 0.4 each and pooled spike agreement at 0.2.

The earlier-pair check uses other DARTsort runs of the same recording and reuses the same two peer sorter exports. All results are exploratory. A prospective test should freeze this implementation and use a separate recording such as C27 or C46. Several simulations with multiple labelled neurons would also show whether adding events introduces errors in other units.

## Reproduce locally

Use Python with NumPy, SciPy and Numba. On this computer the tested interpreter is /opt/anaconda3/bin/python3. From the project root, use a new output directory for each reproduction.

```sh
prototype=implementation/consensus_recovery
peers=reports/hpc_2026-11-10/results
for i in 1 2; do
  /opt/anaconda3/bin/python3 -B "$prototype/recover.py" \
    "results/c14_full_dartsort_295687/run-$i" \
    "$peers/c14-full_spyking_circus_v1_289589_run-$i" \
    "$peers/c14_full_ks4_289506/run-$i" \
    "$prototype/reproduction/run-$i" --fs 30000 || exit 1
done
/opt/anaconda3/bin/python3 -B "$prototype/evaluate.py" "$prototype/reproduction"
/opt/anaconda3/bin/python3 -B "$prototype/test_recovery.py"
```

For the earlier pair use DARTsort job 295622 and a separate output directory. Each run contains the output spike times and cluster labels, and recovery.json records which units matched and how many events each gained. The [primary results](full/scores.json) and [earlier-pair results](earlier_pair/scores.json) include counts, repeatability components and output checksums. The original benchmark files are separate.
