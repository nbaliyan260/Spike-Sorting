"""Test the two saved peak orders on both signals and rebuild the archived short C14 templates."""
import argparse
import json
from pathlib import Path

import numpy as np


def fit_positions(peaks):
    # SpikeInterface 0.105.4 select_peaks, uniform, seed 42 and 0.5/1.5-ms margins.
    ix = np.random.default_rng(42).choice(len(peaks), 5000, replace=False)
    ix = ix[np.lexsort((peaks["sample_index"][ix], peaks["segment_index"][ix]))]
    return [(int(t), int(c)) for t, c in zip(peaks["sample_index"][ix], peaks["channel_index"][ix])
            if 15 < t < 900000 - 45]


def event_keys(peaks):
    return [(int(t), int(c), int(z), int(s)) for t,c,z,s in
            zip(peaks["sample_index"],peaks["channel_index"],peaks["z"],peaks["segment_index"])]


def differences(left, right):
    difference = np.abs(left.astype(float) - right.astype(float))
    return dict(changed_values=int(np.count_nonzero(difference)), max_abs=float(difference.max()))


def reconstruct(data, bank, order):
    # Reconstruct the retained units and channels from their median feature vectors.
    # The keep decisions are compared separately using the two archived masks and ID arrays.
    channels = data["peaks"]["channel_index"][order]
    labels = data["labels"][order]
    features = data["features"][order]
    model = data["svd_components"]
    support = data["sparse_mask"]
    reconstructed = np.zeros_like(bank["templates"])
    for i, unit in enumerate(bank["unit_ids"]):
        rows = np.flatnonzero(labels == unit)
        channel_ids, counts = np.unique(channels[rows], return_counts=True)
        best = channel_ids[np.argmax(counts)]
        selected = rows[channels[rows] == best]
        slots = np.searchsorted(np.flatnonzero(support[best]), np.flatnonzero(bank["mask"][i]))
        for out_slot, source_slot in enumerate(slots):
            median = np.median(features[selected, :, source_slot], axis=0)
            reconstructed[i, :, out_slot] = (median.reshape(1, -1) @ model)[0]
    return reconstructed


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {name:data[name] for name in data.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Lab results/ archive")
    parser.add_argument("output", type=Path)
    parser.add_argument("--signals", type=Path, help="Read HPC reference.bin and port.bin directly")
    args = parser.parse_args()
    cluster = args.results / "c14_first30s_sc2_port_clustering_325036"
    match = args.results / "c14_first30s_sc2_port_matching_325068"
    names = ["reference","port"]
    data = {n: load_arrays(cluster / f"{f}.npz") for n,f in zip(names,["same_stage_input","torchbci_signal_path"])}
    banks = {n: load_arrays(match / f) for n,f in zip(names,["match-ref-325063/reference.npz",
                                                               "match-native-ref-325073/reference.npz"])}
    stage_ref = load_arrays(cluster / "reference.npz")
    assert all(np.array_equal(data["reference"][k],stage_ref[k]) for k in ["peaks","unit_ids","labels","shifts"])
    keys = {n:event_keys(d["peaks"]) for n,d in data.items()}
    assert len(set(keys["reference"])) == len(keys["reference"]) and set(keys["reference"]) == set(keys["port"])
    positions = {n:{v:i for i,v in enumerate(keys[n])} for n in names}
    aligned = [positions["port"][v] for v in keys["reference"]]
    assert np.array_equal(data["reference"]["labels"],data["port"]["labels"][aligned])
    assert np.array_equal(data["reference"]["shifts"],data["port"]["shifts"][aligned])
    fit = {n:fit_positions(d["peaks"]) for n,d in data.items()}
    locations = sorted(set(fit["reference"]) | set(fit["port"]))
    loc = np.array(locations)
    if args.signals:
        snippets = {}
        for n in names:
            raw = np.memmap(args.signals / f"{n}.bin",mode="r",dtype="<f4",shape=(900000,374))
            snippets[n] = raw[loc[:,0,None] + np.arange(-15,45),loc[:,1,None]]
    else:
        snippets = load_arrays(cluster / "template-fit-snippets.npz")
        assert np.array_equal(snippets["locations"],loc)
    lookup = {v:i for i,v in enumerate(locations)}
    accepted, kept_events, by_case = {}, {}, {}
    for signal in names:
        for order in names:
            waveforms = snippets[signal][[lookup[v] for v in fit[order]]]
            keep = np.argmax(np.abs(waveforms), axis=1) == 15
            kept = waveforms[keep]
            accepted[signal, order] = kept * -np.sign(kept[:,15,None])
            kept_events[signal, order] = [v for v,k in zip(fit[order],keep) if k]
            permutation = [positions[signal][v] for v in keys[order]]
            rebuilt = reconstruct(data[signal],banks[signal],permutation)
            assert np.array_equal(rebuilt,banks[signal]["templates"])
            by_case[f"{signal}_signal_{order}_order"] = dict(sampled=len(keep),accepted=int(keep.sum()),
                templates_reconstructed_exactly=len(rebuilt))
        assert np.array_equal(accepted[signal,"reference"],accepted[signal,"port"])
    x,y = accepted["reference","reference"],accepted["port","port"]
    assert kept_events["reference","reference"] == kept_events["port","port"]
    ref,port = banks.values()
    assert np.array_equal(ref["unit_ids"],port["unit_ids"]) and np.array_equal(ref["mask"],port["mask"])
    det_dir = args.results / "c14_first30s_sc2_port_detection_325021"
    incoming = [event_keys(np.load(f)) for f in (det_dir/"reference_peaks.npy",cluster/"ordered_detector_peaks.npy")]
    def swaps(lists):
        return [dict(row=i,reference=a,port=b) for i,(a,b) in enumerate(zip(*lists)) if a!=b]
    result = dict(recording="C14 first 30 seconds",seed=42,candidates=len(keys["reference"]),
        detector_order_differences=swaps(incoming), selected_order_differences=swaps(keys.values()),
        sampled_only_reference=sorted(set(fit["reference"])-set(fit["port"])),
        sampled_only_port=sorted(set(fit["port"])-set(fit["reference"])),
        four_cases=by_case, accepted_event_identity_and_order_match=True,
        order_swap_changes_no_accepted_training_value=True,
        cross_signal_training_waveforms_changed=int(np.any(x!=y,axis=1).sum()),
        training_waveform_differences=differences(x,y), basis_differences=differences(
        data["reference"]["svd_components"],data["port"]["svd_components"]),
        aligned_spike_feature_differences=differences(data["reference"]["features"],data["port"]["features"][aligned]),
        group_labels_and_shifts_identical_when_aligned=True, final_unit_ids_and_channel_masks_identical=True,
        final_templates_changed=int(np.any(ref["templates"]!=port["templates"],axis=(1,2)).sum()),
        template_differences=differences(ref["templates"],port["templates"]))
    args.output.write_text(json.dumps(result,indent=2)+"\n")

if __name__ == "__main__":
    main()
