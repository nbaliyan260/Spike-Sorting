# MEArec0 initial accuracy and repeatability

Provisional accuracy tolerance: 1 ms (32 samples at 32 kHz).

| Measure | First run | Repeat run |
| --- | --- | --- |
| Overall accuracy (all sorted spikes) | 81.5121% | 81.5121% |
| Precision | 89.5950% | 89.5950% |
| Recall | 90.0351% | 90.0351% |
| F1 | 89.8145% | 89.8145% |
| Mean per-ground-truth-unit accuracy | 81.6949% | 81.6949% |

Run-agreement score: **1.0**. Components: units=1.0, matched-unit F1=1.0, global spike F1=1.0.

First-run counts: TP=1283, FP=149, FN=142. Extra sorted units: 4 (7 spikes), included in overall FP.

## Per-neuron results for the first run

| GT neuron | Sorted unit | TP | FP | FN | Accuracy |
| --- | --- | --- | --- | --- | --- |
| 0 | None | 0 | 0 | 141 | 0.0000% |
| 1 | 9 | 102 | 0 | 0 | 100.0000% |
| 2 | 8 | 167 | 0 | 0 | 100.0000% |
| 3 | 1 | 161 | 1 | 0 | 99.3827% |
| 4 | 3 | 142 | 0 | 0 | 100.0000% |
| 5 | 4 | 377 | 141 | 0 | 72.7799% |
| 6 | 7 | 334 | 0 | 1 | 99.7015% |

Accuracy uses one-to-one spike and unit matching. All seven GT units are included. Overall accuracy includes unmatched sorted spikes as FP. Repeatability uses the reference 0.4/0.4/0.2 weighted score, one-sample timing tolerance and F1 > 0.95 unit threshold.

Exact array/file equality and full provenance are in evaluation.json. These are initial results from one simulation and two runs; repeated timing and real-data evaluation remain separate work.
