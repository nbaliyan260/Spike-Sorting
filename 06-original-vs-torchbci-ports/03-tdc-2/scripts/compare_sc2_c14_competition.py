"""Attribute newly assigned full-C14 events after a template is withheld."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_spike_sorting import load_integer_array, metrics, sha256
from hpc_c14_ks4_baseline import save_report


ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT/"reports/sc2_c14_matching_inputs_358264/port"
TARGET = 157


def read(path):
    return json.loads(path.read_text())


def matched_indices(left, right, tolerance):
    """Maximum one-to-one count; resolve ties chronologically as in the benchmark."""
    i = j = 0
    li, ri = [], []
    while i<len(left) and j<len(right):
        delta = int(left[i])-int(right[j])
        if abs(delta)<=tolerance:
            li.append(i)
            ri.append(j)
            i+=1
            j+=1
        elif delta<0:
            i+=1
        else:
            j+=1
    return np.array(li,dtype=int), np.array(ri,dtype=int)


def evaluate(times, truth):
    chosen, _ = matched_indices(times,truth,30)
    return metrics(len(chosen),len(times)-len(chosen),len(truth)-len(chosen))


def by_window(times, truth, cut):
    return dict(first_half=evaluate(times[times<cut],truth[truth<cut]),
                second_half=evaluate(times[times>=cut],truth[truth>=cut]), full=evaluate(times,truth))


def checked_output(root, name):
    path = root/(name+".npz")
    assert sha256(path)==read(path.with_suffix(".json"))["sha256"]
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def newly_assigned(times, units, dropout, candidates):
    added_times, added_ids = [], []
    for uid in candidates:
        before = times[units==uid]
        after = dropout["times"][dropout["units"]==uid]
        _, old_event = matched_indices(before,after,1)
        new = np.ones(len(after),dtype=bool)
        new[old_event] = False
        added_times.append(after[new])
        added_ids.append(np.full(np.sum(new),uid))
    all_t, all_u = np.concatenate(added_times),np.concatenate(added_ids)
    order = np.argsort(all_t,kind="stable")
    return all_t[order],all_u[order]


def alternatives(target, added_times, added_ids, tolerance):
    # A single replacement must be unique in both directions. Multiple possible
    # units or an event that could explain two target spikes are marked ambiguous.
    left = np.searchsorted(added_times,target-tolerance)
    right = np.searchsorted(added_times,target+tolerance,side="right")
    possible_targets = (np.searchsorted(target,added_times+tolerance,side="right")-
                        np.searchsorted(target,added_times-tolerance))
    result = np.full(len(target),-1,dtype=int)
    for i in np.flatnonzero(right>left):
        a,b=left[i],right[i]
        ids=added_ids[a:b]
        result[i]=int(ids[0]) if np.all(ids==ids[0]) and np.all(possible_targets[a:b]==1) else -2
    return result


def counts(values):
    ids, n = np.unique(values, return_counts=True)
    return {int(uid):int(k) for uid,k in zip(ids,n)}


def ranked(values):
    return [u for u,n in sorted(counts(values[values>=0]).items(), key=lambda item:(-item[1],item[0]))]


def analyze(root):
    bank_meta = read(PORT/"complete.json")
    assert sha256(PORT/"native.npy")==bank_meta["native_spikes_sha256"]
    assert sha256(PORT/"bank.npz")==bank_meta["bank_sha256"]
    events=np.load(PORT/"native.npy")
    with np.load(PORT/"bank.npz") as bank:
        ids, masks = bank["ids"],bank["mask"]
    target_row = np.flatnonzero(ids==TARGET).item()
    local = ids[np.any(masks & masks[target_row],axis=1) & (ids!=TARGET)]
    times,units=events["sample_index"],ids[events["cluster_index"]]
    assert np.all(np.diff(times)>=0)
    target = times[units==TARGET]
    spec=read(ROOT/"benchmarks/c14/dataset.json")
    gt_file=ROOT/"Data Sets/c14"/Path(spec["ground_truth_file"]).name
    assert sha256(gt_file)==spec["metadata_sha256"][gt_file.name]
    frames=spec["full_samples_per_channel"]
    truth=np.sort(load_integer_array(gt_file,frames))
    cut=frames//2
    baseline=by_window(target, truth, cut)
    assert [baseline["full"][k] for k in ("tp","fp","fn")]==[5040,7280,388]
    report=dict(cut_frame=cut, template=TARGET, baseline=baseline, local_competitor_ids=local.tolist())
    # The matcher already saves the fitted amplitude. Test a post-match flag
    # for weak fits, with a retention constraint and no second-half tuning.
    amplitudes=events["amplitude"][units==TARGET]
    assert np.isfinite(amplitudes).all() and amplitudes.min()>.6
    cutoff=.6
    best=baseline["first_half"]["accuracy"]
    levels={}
    for level in (.65,.70,.75,.80,.85,.90,.95,1.0):
        levels[level]=by_window(target[amplitudes>level],truth,cut)
        trial=levels[level]["first_half"]
        if trial["tp"]>=.95*baseline["first_half"]["tp"] and trial["accuracy"]>best:
            cutoff=level
            best=trial["accuracy"]
    report["weak_fit_check"]=dict(native_lower_bound=.6, selected_cutoff=cutoff,
            selection="Maximize first-half accuracy retaining at least 95% of baseline true matches",
            fixed_threshold_sensitivity=levels, scores=by_window(target[amplitudes>cutoff],truth,cut))
    if (root/"waveform_split.json").exists():
        split=checked_output(root,"waveform_split")
        assert np.array_equal(target,split["times"]) and int(split["cut"])==cut
        scores={k:by_window(target[split["labels"]==k],truth,cut) for k in (0,1)}
        chosen=max(scores,key=lambda k:scores[k]["first_half"]["accuracy"])
        report["split"]=dict(training_selected_group=chosen, each_group=scores,
                             retained=scores[chosen],explained_variance=split["pca_explained"].tolist())
    if (root/f"without_{TARGET}.json").exists():
        drop=checked_output(root,f"without_{TARGET}")
        assert TARGET not in drop["units"] and np.all(np.diff(drop["times"])>=0)
        added_t,added_u=newly_assigned(times,units,drop,local)
        paired, _=matched_indices(target,truth,30)
        good=np.zeros(len(target),dtype=bool)
        good[paired]=True
        close=(np.searchsorted(truth,target+30,side="right")>np.searchsorted(truth,target-30))
        primary=alternatives(target,added_t,added_u,6)
        report["replacement_counts"]={}
        for tol in (1,3,6,15,30):
            result=primary if tol==6 else alternatives(target,added_t,added_u,tol)
            report["replacement_counts"][tol]=dict(known_matches=counts(result[good]),extras=counts(result[~good]),
                extras_far_from_all_known_spikes=counts(result[~close]))
        train_good=np.zeros(np.count_nonzero(target<cut),dtype=bool)
        train_good[matched_indices(target[target<cut],truth[truth<cut],30)[0]]=True
        top=ranked(primary[target<cut][~train_good])[:3]
        flag=np.isin(primary,top)
        # Compare against a conservative single-rival flag. Select its template
        # on the first half only, using the no-flag baseline as an alternative.
        training = target<cut
        base_train=baseline["first_half"]
        candidates=[]
        for uid in ranked(primary[training][~train_good]):
            if np.sum(primary[training]==uid)<20:
                continue
            trial=evaluate(target[training & (primary!=uid)],truth[truth<cut])
            if trial["tp"]>=.95*base_train["tp"] and trial["accuracy"]>base_train["accuracy"]:
                candidates.append((trial["accuracy"],uid))
        best_rival=max(candidates)[1] if candidates else None
        keep=np.ones(len(target),dtype=bool) if best_rival is None else primary!=best_rival
        shifts=[-1500,-600,-300,300,600,1500]
        chance={}
        for shift in shifts:
            ok=(target+shift>=0)&(target+shift<frames)
            shifted=alternatives(target[ok]+shift,added_t,added_u,6)
            chance[shift]=dict(extras=counts(shifted[~good[ok]]),matched=counts(shifted[good[ok]]))
        report["dropout"]=dict(changed_template=TARGET, new_local_events=len(added_t),
                    full_rank_by_unique_extras=ranked(primary[~good]),
                    first_half_rank_top_three=top, control_offsets_in_samples=chance,
                    retained_after_flagging_top_three=by_window(target[~flag],truth,cut),
                    retained_after_flagging_only_weak_top_three=by_window(
                        target[~(flag & (amplitudes<=cutoff))], truth, cut),
                    conservative_rival_chosen_on_first_half=best_rival,
                    conservative_flag_scores=by_window(target[keep],truth,cut))
    reverse={}
    for src in sorted(root.glob("without_*.json")):
        uid=int(src.stem.split("_")[-1])
        if uid!=TARGET:
            data=checked_output(root,src.stem)
            assert uid not in data["units"]
            keep=data["times"][data["units"]==TARGET]
            reverse[uid]=by_window(keep,truth,cut)
    report["with_each_rival_removed"]=reverse
    save_report(root/"comparison.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    analyze(p.parse_args().root.resolve())
