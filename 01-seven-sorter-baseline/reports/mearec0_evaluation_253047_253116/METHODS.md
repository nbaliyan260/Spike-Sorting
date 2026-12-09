# Initial MEArec0 evaluation protocol

Dataset: the full 30-second, 32-channel MEArec0 recording at 32 kHz, with seven
per-neuron ground-truth spike arrays. No tuning or train/test split was applied.
The binary/channel-order assumptions remain as recorded in dataset metadata.

The primary comparison uses jobs 253047 and 253116 on ws-l1-002, with the same
TorchBCI revision 29b5064359a545da66f695020233e3641dd87124, seed 42, relaxed
determinism, memory optimization, and command arguments except separate output
directories. The package freeze, data and probe were unchanged. Additional job
253103 on ws-l1-001 produced identical outputs, but is not the primary same-node
comparison. Its live scheduler entry expired before a second archival query;
the earlier observed node/state is recorded in verification.json. The primary
pair's scheduler records are preserved separately.

## Accuracy

Spike events within each candidate GT/sorted-unit pair are matched one-to-one
within +/-32 samples (1 ms). This tolerance is provisional pending the lab's
standard. Hungarian assignment maximizes summed per-unit accuracy under a
one-to-one unit constraint; zero-overlap pairs are left unmatched. Numeric unit
labels are not assumed to encode the same neuron across results.

Per-unit accuracy is TP/(TP+FP+FN), following the thesis definition. Precision,
recall, and F1 are also saved. Macro scores include every GT neuron, including
an unmatched neuron with zero accuracy. Overall/micro counts include all
predicted spikes: spikes in unmatched sorted units are FP, and missing GT spikes
are FN. All sorted units are used; no refractory/good-unit filter is applied.
The unit assignment objective and aggregation choices are explicitly documented
adaptations from paired single-neuron evaluation to multi-neuron simulations.

Counts: 1,283 TP, 149 FP, 142 FN. Overall accuracy is 1283/1574 = 81.5121%,
precision is 1283/1432 = 89.5950%, recall is 1283/1425 = 90.0351%, and F1 is
89.8145%. Mean per-GT-unit accuracy is 81.6949%, a different aggregation.

Four unmatched sorted units contain seven spikes. GT neuron 0 has no separate
matched output unit. All 141 of its spikes align within the window with unit 4,
which also matches all 377 spikes of GT neuron 5, consistent with a merged unit.
This observation does not depend on interpreting detected cluster count as true
neuron count.

## Repeatability

Use the reference one-to-one temporal matcher with a one-sample tolerance;
compute pairwise unit F1, then Hungarian unit assignment. R_units is the number
of matched pairs with F1 strictly greater than 0.95 divided by the average unit
count. R_F1 is the mean matched-unit F1, and R_spikes is global spike-train F1.
The score is 0.4 R_units + 0.4 R_F1 + 0.2 R_spikes. All components are 1.0.
Exact spike-time and cluster-label arrays and the NPY file bytes also match.
This is evidence for the tested same-seed pair, not all seeds or datasets.

## Implementation validation and provenance

The pinned source repositories were not edited. The external scorer is
scripts/evaluate_spike_sorting.py. Its two-pointer event matcher prevents a legacy
corner case: GT [100,102], predicted [101], tolerance 1 must yield one match,
where the legacy accuracy helper counts two. On the actual MEArec0 outputs,
the legacy unit scorer and the validated scorer gave the same per-unit counts.
Seven scientific tests passed, including 2,450 matching cases checked against an
independent dynamic-programming oracle, label permutation, missing/extra units,
and empty outputs.

The weighted result was independently checked against the current reference
functions extracted without running their top-level placeholder experiments.
The evaluator also ran in the university environment; both result sets agree.
evaluation.json, evaluation_remote.json, and verification.json record inputs,
hashes, versions, assignment details, tests, and controls.

This work establishes an initial provisional MEArec0 baseline. No 30-run official
runtime benchmark, real-recording evaluation, different-seed study, or other
sorter comparison is implied. Existing per-process times are diagnostics only.
