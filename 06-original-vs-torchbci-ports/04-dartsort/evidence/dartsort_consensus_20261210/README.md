# DARTsort two-fit accuracy check

On full C14, the second fit helped recover spikes that the weaker TorchBCI fit had assigned to other groups. On full C46 the gain was small. Accuracy here measures the single neuron with independently recorded firing times on each recording.

| Recording | Original DARTsort, runs 1 / 2 | Earlier TorchBCI port, runs 1 / 2 | Updated, fit 1 checked against fit 2 | Updated, fit 2 checked against fit 1 |
| --- | ---: | ---: | ---: | ---: |
| Full C14 | 82.67% / 79.70% | 84.65% / 77.27% | 84.82% | 84.09% |
| Full C46 | 86.82% / 93.95% | 94.15% / 94.21% | 94.30% | 94.24% |

The new entry point returns the first fit’s reviewed assignments. Swapping the same inputs measures sensitivity to the starting fit. Both updated columns use the same two raw fits for each recording. Each score uses the best matching group and a one-millisecond tolerance. [C14 counts](port_pairs/c14_full_run-1_run-2.json) · [C46 counts](port_pairs/c46_full_run-1_run-2.json)

## What the checks found

- Two earlier C14 fits had identical subtraction detections, waveform features and motion estimates. Their saved template libraries contained 706 and 708 shapes. Final grouping combined two substantial groups in the higher-scoring fit and retained a single group in the other. The exact operation that first changed the initial clustering is a separate investigation. [Stage comparison](../dartsort_port_trace_20261210/archive_comparison.json) · [Group membership](../dartsort_port_trace_20261210/archive_scores.json)
- A single-fit experiment used the timing of nearby confident spikes to resolve uncertain assignments. On the two full C14 fits it scored 84.84% and 77.58%. A second fit provided a larger gain for the lower-scoring C14 run. Its rule was selected on archived C14 and used unchanged for the other benchmarks.
- On C14 with fit 1 as primary, the update removed 28 extras and lost 14 real spikes. With fit 2 as primary, it gained 458 previously missed known firing times and lost 10 previous matches, a net gain of 448. The group also gained 86 extra spikes. Of the 556 assignments moved into this group, 406 came from group 603 and 89 from group 605. On C46 the update recovered ten and two additional real spikes, respectively, with the same extra counts as before. [Assignment changes](group_changes.json)
- In the archived first 30 seconds of C14 the scores changed from 39.02% / 43.05% to 43.44% / 42.67%. Both short C46 scores stayed at 96.17%. [Short C14](port_pairs/c14_first30s_run-1_run-2.json) · [Short C46](port_pairs/c46_first30s_run-1_run-2.json)

## Independent checks

A newly finished full-C14 TorchBCI fit from job 363335 gave 79.31% before review. With the first archived fit as its guide, it reached **83.28%**. It recovered 265 additional known firing times and added 53 extras. Using the second archived fit as the guide gave 80.71%. Both tests use the same fresh primary and the same raw-recording checksum. The fresh fit used seed 42 and PyTorch deterministic operations where available. [Fresh full-C14 validation](fresh_full_c14_validation.json) · [HPC run metadata](fresh_full_c14_fit.json)

A separate end-to-end pilot used the first 30 seconds of raw C14 and fitted both models from scratch. The primary scored 38.40%, the guide 45.16% and the reviewed primary 44.24%. The update removed 33 extras while retaining all 96 matches from the primary. The two-fit run took 15 minutes 39 seconds. [Raw pilot results](fresh_short_c14.json)

The fixed rule was also applied to 30 original DARTsort fits on C14, paired consecutively into 15 independent two-fit outputs. The first fit of each pair was the primary. Fourteen of 15 improved. Mean known-neuron accuracy went from 76.74% to 81.00% (+4.26 percentage points). Individual changes ranged from −0.77 to +13.72 points. These fits came from the original implementation. For a separate pair of original C46 fits, the first fit went from 86.82% to 92.16%. [All 15 C14 pairs](reference_pairs) · [Separate C46 reference pair](reference_c46.json)

Comparing every pair of those 15 outputs gave 105 repeatability scores. The mean across all groups rose slightly, from **0.5173 to 0.5195**. Ninety-six comparisons improved. All 105 baseline scores matched the published study to within 0.000001. Each comparison still had differences in the spike times. [All repeatability comparisons](independent_agreement.json)

The HPC saved and reopened all eight updated port exports and checked the native spike times and group labels. The local replay reproduced every updated label and independently confirmed the matched, extra and missed counts for the winning group. All spike times are preserved by construction. Across the four original-versus-port pairings, average agreement within paired groups ranged from 60.91–62.87% before to 60.85–62.87% after on C14, and from 55.54–57.54% to 55.52–57.44% on C46. The evidence supports better accuracy on the known neurons. Agreement with the original across all groups showed no comparable gain. [Local checks and all four pairings](independent_local_verification.json)

## Using the update

Use `run_dartsort(recording, output_dir, consensus=True)` in the pinned DARTsort environment. The two fits use the same raw recording. A CPU step compares same-channel spike times and each fit’s confidence before changing a group assignment. Ground truth enters only during evaluation. The seconds reported for the comparison alone exclude the time for both fits. Budget roughly two single-fit runtimes. The historical pair took about 66 minutes in total on full C14 and 63 minutes on full C46 with four CPU workers and one RTX 5000 Ada. [Port instructions](../../code/torchbci/dartsort/README.md) · [Patch for the original port at commit 07e304e](torchbci-dartsort-consensus.patch) · [HPC verification script](../../scripts/validate_dartsort_consensus.py)

The verified native NPZ outputs are on `MBZUAI-Lab` in `/l/users/nazish.baliyan/dartsort_consensus_20261210/port-363851/`. Filenames ending in `primary1.npz` use fit 1 as the starting point. Each file references the matching HDF5 from its archived source fit.
