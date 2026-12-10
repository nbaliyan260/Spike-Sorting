"""Compare full-C14 corrected signals, learned templates and pre-merge replays."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_spike_sorting import count_matches, load_integer_array, sha256
from hpc_c14_ks4_baseline import save_report
from verify_c14_benchmark import independent_best_cluster


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k:d[k] for k in d.files}


def identity_comparison(a, b, bank):
    def sorted_events(spikes):
        return np.sort(spikes, order=["segment_index","sample_index","cluster_index","channel_index","amplitude"])
    a, b = sorted_events(a), sorted_events(b)
    same_identity = len(a)==len(b) and all(np.array_equal(a[k],b[k]) for k in ("segment_index","sample_index","cluster_index"))
    # Integer keys retain multiplicity when events share a sample and group.
    n = len(bank["ids"])
    x,cx = np.unique(a["sample_index"]*n+a["cluster_index"], return_counts=True)
    y,cy = np.unique(b["sample_index"]*n+b["cluster_index"], return_counts=True)
    _,i,j = np.intersect1d(x,y,assume_unique=True,return_indices=True)
    shared = int(np.minimum(cx[i],cy[j]).sum())
    return dict(left_events=len(a),right_events=len(b),exact_shared_time_and_group=shared,
                left_only=len(a)-shared,right_only=len(b)-shared,
                identical_spike_times_and_groups=same_identity,
                identical_channel_fields=same_identity and np.array_equal(a["channel_index"],b["channel_index"]),
                identical_amplitudes=same_identity and np.array_equal(a["amplitude"],b["amplitude"]),
                max_amplitude_error=float(np.max(np.abs(a["amplitude"]-b["amplitude"]))) if same_identity else None)


def shape_pair(a, i, b, j):
    def dense(data,row):
        mask=data["mask"][row]
        values=np.zeros((len(mask),data["values"].shape[1]),dtype=np.float64)
        values[mask,:]=data["values"][row,:,:int(mask.sum())].T
        return values
    x,y=dense(a,i),dense(b,j)
    xx,yy,xy=(float(np.einsum("ij,ij->",u,v)) for u,v in [(x,x),(y,y),(x,y)])
    return dict(reference_id=int(a["ids"][i]), port_id=int(b["ids"][j]),
                identical_waveform=np.array_equal(x,y), same_channels=np.array_equal(a["mask"][i],b["mask"][j]),
                reference_channels=int(a["mask"][i].sum()),port_channels=int(b["mask"][j].sum()),
                max_abs_difference=float(np.max(np.abs(x-y))),relative_l2_difference=float(np.linalg.norm(x-y)/np.sqrt(xx)),
                waveform_cosine=xy/np.sqrt(xx*yy))


def compare_banks(banks, clusters, known_ids):
    ref,port=banks["reference"],banks["port"]
    for k in ("channels","nbefore","fs","is_in_uV"):
        if not np.array_equal(ref[k],port[k]):
            raise ValueError(f"Different template coordinates for {k}")
    if ref["values"].shape[1]!=port["values"].shape[1]:
        raise ValueError("Different template durations")
    keys,indices,counts,positions={},{},{},{}
    for name,bank in banks.items():
        c=clusters[name]
        keys[name]=c["times"].astype(np.int64)*len(bank["channels"])+c["channels"]
        unique,first,mult=np.unique(keys[name],return_index=True,return_counts=True)
        indices[name]=(unique[mult==1],first[mult==1])
        positions[name]={v:i for i,v in enumerate(bank["ids"])}
        counts[name]=np.array([np.count_nonzero(c["labels"]==v) for v in bank["ids"]])
    ka,ia=indices["reference"]; kb,ib=indices["port"]
    _,u,v=np.intersect1d(ka,kb,assume_unique=True,return_indices=True)
    a=clusters["reference"]["labels"][ia[u]]
    b=clusters["port"]["labels"][ib[v]]
    ai=np.array([positions["reference"].get(x,-1) for x in a])
    bi=np.array([positions["port"].get(x,-1) for x in b])
    valid=(ai>=0)&(bi>=0)
    shared=np.zeros((len(ref["ids"]),len(port["ids"])),dtype=np.int64)
    np.add.at(shared,(ai[valid],bi[valid]),1)
    denominators=counts["reference"][:,None]+counts["port"][None,:]
    f1=np.divide(2*shared,denominators,out=np.zeros_like(shared,dtype=float),where=denominators>0)
    rows,cols=linear_sum_assignment(-f1)
    pairs=[dict(**shape_pair(ref,i,port,j),candidate_group_f1=float(f1[i,j]))
           for i,j in zip(rows,cols) if shared[i,j]>0]
    strong=[p for p in pairs if p["candidate_group_f1"]>=.90]
    i,j=(positions[k][uid] for k,uid in zip(("reference","port"),known_ids))
    known_candidates = {
        name: np.sort(keys[name][clusters[name]["labels"] == unit])
        for name, unit in zip(("reference", "port"), known_ids)
    }
    return dict(reference_templates=len(ref["ids"]),port_templates=len(port["ids"]),
                clustering_candidates_per_path={k:len(keys[k]) for k in keys},
                shared_unambiguous_sample_and_channel=int(len(u)),
                all_candidate_sample_channel_multisets_equal=np.array_equal(np.sort(keys["reference"]),np.sort(keys["port"])),
                positive_one_to_one_pairs=len(pairs),pairs_with_candidate_group_f1_at_least_90pct=len(strong),
                median_cosine_for_these_pairs=float(np.median([p["waveform_cosine"] for p in strong])) if strong else None,
                identical_waveforms_among_these_pairs=sum(p["identical_waveform"] for p in strong),
                known_neuron=dict(**shape_pair(ref,i,port,j),candidate_group_f1=float(f1[i,j]),
                                  candidate_counts={k:len(v) for k,v in known_candidates.items()},
                                  identical_candidate_times_and_channels=np.array_equal(
                                      known_candidates["reference"],known_candidates["port"])),
                pairs=pairs)


def main(study):
    spec=read(ROOT/"benchmarks/c14/dataset.json")
    gt_file=ROOT/"Data Sets/c14"/Path(spec["ground_truth_file"]).name
    assert sha256(gt_file)==spec["metadata_sha256"][gt_file.name]
    truth=np.sort(load_integer_array(gt_file,spec["full_samples_per_channel"]))
    banks,clusters,native={},{},{}
    for name in ("reference","port"):
        folder=study/name
        meta=read(folder/"complete.json")
        assert meta["raw_sha256"]==spec["windows"]["full"]["sha256"]
        for filename,field in [("bank.npz","bank_sha256"),("clusters.npz","cluster_sha256"),("native.npy","native_spikes_sha256")]:
            assert sha256(folder/filename)==meta[field]
        banks[name]=load_npz(folder/"bank.npz")
        clusters[name]=load_npz(folder/"clusters.npz")
        native[name]=np.load(folder/"native.npy",allow_pickle=False)
    experiments=[("port","reference","reference"),("reference","port","port"),
                 ("reference","port","reference"),("reference","reference","port")]
    replay={}
    for engine,signal,bank in experiments:
        path=study/f"{engine}_on_{signal}_signal_{bank}_bank.npy"
        assert sha256(path)==read(path.with_suffix(".json"))["sha256"]
        replay[engine,signal,bank]=np.load(path,allow_pickle=False)
    identical={name:identity_comparison(native[name],replay[other,name,name],banks[name])
               for name,other in [("reference","port"),("port","reference")]}

    # Hold matcher implementation fixed throughout the signal-by-template experiment.
    original={("reference","reference"):native["reference"]}
    original.update({(sig,b):arr for (engine,sig,b),arr in replay.items() if engine=="reference"})
    scores={}
    for (signal,bank),events in original.items():
        idx=events["cluster_index"]; t=events["sample_index"]
        assert (np.all(events["segment_index"]==0) and idx.min()>=0 and idx.max()<len(banks[bank]["ids"])
                and t.min()>=0 and t.max()<spec["full_samples_per_channel"])
        score=independent_best_cluster(truth,t,banks[bank]["ids"][idx],30)
        scores[f"{signal}_signal_{bank}_bank"]=dict(events=len(events),**score)
    port_native_score=independent_best_cluster(truth,native["port"]["sample_index"],banks["port"]["ids"][native["port"]["cluster_index"]],30)
    names=("reference","port")
    variations={}
    for fixed in names:
        for variable in ("signal","bank"):
            left,right=((original[(n,fixed)] for n in names) if variable=="signal" else (original[(fixed,n)] for n in names))
            t,u=np.sort(left["sample_index"]),np.sort(right["sample_index"])
            shared=count_matches(t,u,1)
            result=dict(left_events=len(t),right_events=len(u),one_sample_timing_matches=shared,pooled_time_f1=2*shared/(len(t)+len(u)))
            if variable=="signal":
                result.update(identity_comparison(left,right,banks[fixed]))
            variations[f"vary_{variable}_hold_{fixed}_{'bank' if variable=='signal' else 'signal'}"]=result
    known=[scores["reference_signal_reference_bank"]["matched_unit"],port_native_score["matched_unit"]]
    report=dict(dataset="Full C14", known_spikes=len(truth), scores_before_final_merging=True,
                reference="Original SpikeInterface 0.105.4, seed 42 for sorter and matched-filter calibration, deterministic detection",
                corrected_signals=read(study/"reference/signals.json"),same_input_matcher_checks=identical,
                reference_matcher_signal_by_bank=scores,port_native_score=port_native_score,
                controlled_input_comparisons=variations,learned_templates=compare_banks(banks,clusters,known),
                original_final_export_check=read(study/"reference/complete.json")["validated_against_archive"],
                port_final_export_check=read(study/"port/complete.json")["validated_against_archive"])
    save_report(study/"comparison.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    main(parser.parse_args().study.resolve())
