# SpyKING CIRCUS 2 optional CPU refinement

Enable the additional cleanup with `run_spykingcircus2(recording, work_dir, seed=42, n_jobs=4, mp_context="fork", refine_contaminated_units=True)`. The ordinary call uses the earlier port. The [Week 5 module](../../repos/torchbci-official/torchbci/spykingcircus2/) implements this option. For another checkout, [the patch](spyking-circus2-refinement.patch) applies to the SC2 feature commit `475c642` with `git apply`.

The returned `sorting` contains the screened events. The returned `unfiltered_sorting` contains every earlier assignment when screening is enabled. The work directory also contains `weak_fit_audit.npz`, with the original row number, time, unit index and amplitude of each excluded event. Join its unit index to the saved `unit_ids`.

## Full-recording accuracy

Each pair gives run 1 / run 2 for the neuron with independently measured firing times. All versions ran on the CPU.

| Full recording | Original sorter | Earlier TorchBCI port | Updated TorchBCI port |
|---|---:|---:|---:|
| C14 | 49.24% / 44.70% | 39.66% / 39.66% | 54.98% / 54.98% |
| C46 | 97.00% / 96.90% | 97.13% / 97.13% | 97.13% / 97.13% |

The updated port gained 15.32 percentage points over the earlier port on C14 and retained 97.13% on C46. [Original C14 runs](../../../01-seven-sorter-baseline/reports/spykingcircus2_c14_full_292575_local_verification.json) · [Original C46 runs](../../../03-first-two-torchbci-ports/reports/sc2_c46_original_vs_port_330391.json) · [Updated C14 runs](c14_fresh_pair.json) · [Updated C46 runs](c46_fresh_pair.json)

## Spike counts for the known neuron

| Recording | Correct before → after | Extra before → after | Missed before → after |
|---|---:|---:|---:|
| C14 | 5,040 → 4,442 | 7,280 → 2,651 | 388 → 986 |
| C46 | 6,634 → 6,634 | 27 → 27 | 169 → 169 |

Each recording has one neuron with independently measured spike times. On C14 the updated group lost 598 real matches and excluded 4,629 extra spikes. Its precision rose from 40.91% to 62.63%, and its recall fell from 92.85% to 81.83%. The rule excluded 63,642 of the 873,066 assignments across 31 of 273 C14 groups. The accuracy of the other neurons is unknown. On C46 the known unit had only four short intervals, so it kept every spike. The saved C46 check verifies the known unit's train against both archives and bounds any other unit's best possible accuracy by its baseline recall. [Independent saved-output verification](saved_run_verification.json)

Across all C14 events, pooled spike-time agreement with the two original software runs changed from 77.49% and 83.14% to 75.42% and 80.58%, using a one-sample tolerance. The screened result improved the labelled neuron while reducing whole-recording timing agreement with the original software. [Whole-output comparison](c14_whole_output_overlap.json)

## Why these assignments were flagged

The sorter looks for signs that a group may contain spikes from several neurons. It checks for many pairs of consecutive spikes unusually close together. Only unmerged groups with at least 200 events, at least 20 intervals up to 1.5 ms, and a short-interval density at least 30% of the 2–10 ms reference density qualify. In those groups, it flags events whose fitted waveform scale is at most 1.0, provided that more than half the original group will survive. The rule uses the same signal measurements for every group. The sorter never reads the known neuron's spike times.

On C14 we compared the assigned shape with five similar shapes on the same signal after subtracting other nearby fits. A rival had a better fit on 244 of 12,320 events. On the first half, excluding only events better fitted by a rival raised accuracy from 30.98% to 31.52%. Screening weak fits raised it to 50.06%. The cutoff selected on that first half also improved the later half from 46.09% to 58.31%. Earlier work had already seen both recordings, and the template bank was fitted on full C14. These figures describe this experiment. Another recording with a known neuron is needed to establish how well it generalizes. [Predeclared comparison](protocol.txt) · [Measured C14 results](selection.json)

The first screen would have excluded 428,238 C14 events. A secondary interval-contrast screen failed to preserve the C14 improvement. The majority safeguard preserved it while excluding 63,642 events. We added the safeguard after inspecting the broader rule, so its performance is exploratory. [Safeguard decision record](conservative_protocol.txt)

## Fresh raw validation

The four fresh CPU workers start from independently opened raw data with seed 42 and verify their complete pre-screen outputs against the saved port. They export the initial screen and an audit of every candidate. The final majority safeguard runs on that audit. The validation compares all final spike times, labels and unit IDs and independently scores the best group. [Job IDs](jobs.json)

Both fresh C14 runs scored 54.98% and matched on every retained event and unit ID (809,424 events, 273 units). Both fresh C46 runs scored 97.13% and matched exactly on all 1,247,305 retained spike times and their group labels across 282 units. Local and HPC verification gave identical spike arrays for both runs. [C14 pair](c14_fresh_pair.json) · [C46 pair](c46_fresh_pair.json)
