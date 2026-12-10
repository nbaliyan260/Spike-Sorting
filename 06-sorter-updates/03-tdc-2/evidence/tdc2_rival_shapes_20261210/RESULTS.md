# Do nearby spike shapes explain extra events in TDC 2?

**Full C14 accuracy for the known neuron rose from 62.82% to 64.07% with the prespecified strong-fit rule. In a separate, looser check, withholding every positive rival win gave 68.13%. Both outputs repeated exactly in two independent sorts.**

Two independent deterministic CPU fits of full C14 reproduced the earlier sorter output. In group 802, 1,314 extra events and 1,455 genuine matches had no same-group candidate within 1 ms during clustering. We reviewed all 2,769 assignments using the signal alone. Only one neuron has known spike times in C14.

For each assignment we compared its fitted shape against 42 templates on overlapping electrodes. Both sides had the same time-shift and amplitude limits. We first subtracted overlapping spikes already explained by other assignments. A win means the competitor left less squared error on the same voltage window. A strong win had to explain over 20% more energy than the assigned shape and improve on leaving the residual signal unexplained.

| Comparison | Extra events | Genuine matches |
|---|---:|---:|
| Examined | 1,314 | 1,455 |
| Another shape fit better | 646 | 50 |
| Better shape also explained positive energy | 646 | 50 |
| Strong rival fit, assignment withheld | 159 | 11 |

Template 813 was the most frequent winner. It gave the best alternative fit for 508 of the 646 extra events that favoured a rival and for 7 of the 50 genuine events that favoured a rival.

## Accuracy and repeatability

| Full C14 | Matched | Extra | Missed | Accuracy |
|---|---:|---:|---:|---:|
| Baseline | 4,634 | 1,949 | 794 | 62.82% |
| Strong rival check, run 1 | 4,624 | 1,789 | 804 | 64.07% |
| Strong rival check, run 2 | 4,624 | 1,789 | 804 | 64.07% |
| Any positive rival win, run 1 | 4,585 | 1,302 | 843 | 68.13% |
| Any positive rival win, run 2 | 4,585 | 1,302 | 843 | 68.13% |

The looser rule gave a gain of 5.31 percentage points. First-half accuracy rose from 61.84% to 69.24%, and second-half accuracy rose from 63.37% to 67.53%. Relative to baseline, the rescored group had 647 fewer extras and 49 fewer genuine matches. These net changes differ by one from the 646 extra and 50 genuine flagged events because the one-to-one scoring pairs eligible spikes again after removal. The complete time and label files from the looser check also had identical hashes across runs.

With the strong rule, the score changed by +1.25 percentage points. On the first half it went from 61.84% to 63.70%. On the second half it went from 63.37% to 64.28%. Two independent scoring methods verified the best-group score. The run files contain 586,154 retained events and 378 groups.

The two complete spike-time and group-label arrays matched exactly. We verified their file fingerprints and compared the fit decisions row by row. The exporter preserved separate rows for spikes with the same timestamp.

A withheld event is marked ambiguous and kept in the audit. The fit comparison cannot identify its true neuron. The experiment reviewed one preselected group on full C14. It has not been evaluated as a general rule across other groups or recordings.

## Reproduce the check

- [Prespecified rule](PROTOCOL.md) · [Independent fits](../../scripts/tdc2_rival_replay.py) · [Scoring the spike shapes](../../scripts/tdc2_score_rival_shapes.py) · [Accuracy verification](../../scripts/analyze_tdc2_rivals.py)
- [Full comparison and rival IDs](summary.json) · [First run](run-1/complete.json) · [Second run](run-2/complete.json)
- [Previous group trace and the 1,314-event count](../tdc2_group_accuracy_20261210/RESULTS.md)
