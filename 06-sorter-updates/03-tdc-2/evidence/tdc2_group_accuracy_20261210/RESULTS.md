# Where extra spikes enter the TDC 2 group on C14

The deterministic CPU port scored **62.82%** on full C14. The original with matched controls scored **62.95%**. Group 802 was already mixed after clustering. Template matching recovered many real spikes and introduced additional false assignments. The final merge preserved the complete spike train of this group. None of the three tested changes improved its full-C14 accuracy. The deterministic port remains the reference for these recordings. [Controlled original](../tdc2_port_trace_20261210/runs/c14-full-363810/original-seeded-fine/verified.json)

Accuracy compares the best group with the known firing times of one neuron. Each known spike can match once, within 1 ms. Accuracy equals matched spikes divided by the sum of matched, extra and missed spikes. Only one neuron has known firing times in each recording. An extra spike is an event assigned to this group without a matching known spike. Its origin is unknown.

## Following the same group through the sorter

Both instrumented CPU runs reproduced their reference spike-time and group-label files byte for byte. The target group was chosen using only the first half of each recording. Each clustering candidate retained its identity across the split and internal merge, so its parent group could be traced.

### C14 (group 802)

| Stage | Matched | Extra | Missed | Accuracy |
|---|---:|---:|---:|---:|
| Initial channel group 157 | 3,374 | 3,112 | 2,054 | 39.51% |
| After the waveform split, parent 802 | 3,364 | 2,169 | 2,064 | 44.28% |
| After the internal clustering merge and cleanup | 3,364 | 2,169 | 2,064 | 44.28% |
| After template matching | 4,634 | 1,949 | 794 | 62.82% |
| After final cleanup | 4,634 | 1,949 | 794 | 62.82% |

Of the 1,949 final extras, 613 had an extra event in the clustered group within 1 ms, including 281 at the identical sample. 1,314 final extras had no event at all in this clustered group within 1 ms. The overlap counts use one-to-one time matching. The comparison links event times, not their biological origin. 1,916 final extras fell outside every known firing-time window. Final cleanup preserved every spike time in this group.

### C46 (group 692)

| Stage | Matched | Extra | Missed | Accuracy |
|---|---:|---:|---:|---:|
| Initial channel group 177 | 4,892 | 1,614 | 1,911 | 58.12% |
| After the waveform split, parent 692 | 4,861 | 31 | 1,942 | 71.13% |
| After the internal clustering merge and cleanup | 4,861 | 31 | 1,942 | 71.13% |
| After template matching | 6,592 | 16 | 211 | 96.67% |
| After final cleanup | 6,592 | 16 | 211 | 96.67% |

Of the 16 final extras, 3 had an extra event in the clustered group within 1 ms, including 2 at the identical sample. 7 final extras had no event at all in this clustered group within 1 ms. The overlap counts use one-to-one time matching. The comparison links event times, not their biological origin. 7 final extras fell outside every known firing-time window. Final cleanup preserved every spike time in this group.

## Testing easier splitting in the actual sorter

Full recordings were sorted again from raw data. Only the ISO-SPLIT cutoff changed, from 2.0 to 1.0. This lets the clustering algorithm split groups with weaker evidence for different spike shapes. Each row scores the independently selected best group against the known neuron. Two scoring implementations agreed exactly.

| Recording and setting | Matched | Extra | Missed | Accuracy |
|---|---:|---:|---:|---:|
| C14 baseline | 4,634 | 1,949 | 794 | 62.82% |
| C14 easier splitting | 3,840 | 2,163 | 1,588 | 50.59% |
| C46 baseline | 6,592 | 16 | 211 | 96.67% |
| C46 easier splitting | 6,584 | 12 | 219 | 96.61% |

## Testing a waveform split in the final group

For each recording, a two-way split was fit on first-half waveforms. First-half accuracy determined whether to keep the whole group or one child. The same choice was then scored on the second half. Ground truth was used to choose the target and the retained group, so this is a diagnostic test. The underlying full-recording sorter had already seen both halves.

| Recording | Group tested | First half | Second half | Full recording |
|---|---|---:|---:|---:|
| C14 | unsplit (chosen on first half) | 61.84% | 63.37% | 62.82% |
| C14 | child0 | 44.43% | 45.28% | 44.98% |
| C14 | child1 | 29.48% | 25.50% | 26.87% |
| C46 | unsplit (chosen on first half) | 98.10% | 95.52% | 96.67% |
| C46 | child0 | 71.41% | 71.11% | 71.25% |
| C46 | child1 | 26.87% | 24.44% | 25.53% |

## Checking the new events assigned by template matching

The rule kept events already supported by a clustered candidate and screened other events against the shape of supported first-half spikes. It used a preset 95th percentile and no known firing times to set the threshold. Scores apply to the traced group.

| Recording and rule | Matched | Extra | Missed | Accuracy |
|---|---:|---:|---:|---:|
| C14 baseline | 4,634 | 1,949 | 794 | 62.82% |
| C14 waveform check | 4,430 | 1,820 | 998 | 61.12% |
| C46 baseline | 6,592 | 16 | 211 | 96.67% |
| C46 waveform check | 6,240 | 14 | 563 | 91.54% |

## Run evidence

- C14 · [Group trace and diagnostic](runs/c14-363989/analysis.json) · [Replay validation](runs/c14-363989/capture.json) · [Changed sorter results](runs/split-c14-363993/scores.json)
- C46 · [Group trace and diagnostic](runs/c46-363990/analysis.json) · [Replay validation](runs/c46-363990/capture.json) · [Changed sorter results](runs/split-c46-363994/scores.json)
- [Test protocol](PROTOCOL.md) · [Trace code](../../scripts/tdc2_c14_group_trace.py) · [Waveform analysis](../../scripts/analyze_tdc2_group_trace.py) · [Changed sorter](../../scripts/tdc2_split_sensitivity.py) · [Scoring code](../../scripts/score_tdc2_split_sensitivity.py)
