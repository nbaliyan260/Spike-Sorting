"""Select once on earlier C14, then evaluate the frozen choice, including later C14."""
from pathlib import Path
import sys
import numpy as np
from hpc_c14_ks4_baseline import save_report
from evaluate_spike_sorting import count_matches, metrics, sha256

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'reports/sc2_port_refinement_20261210'


def eligible(times, fs):
    isi = np.diff(times)
    early = np.count_nonzero(isi <= .0015 * fs)
    later = np.count_nonzero((isi > .002 * fs) & (isi <= .010 * fs))
    return len(times) >= 200 and early >= 20 and early / 1.5 >= .30 * later / 8


def score(t, gt):
    tp = count_matches(gt, t, 30)
    return metrics(tp, len(t)-tp, len(gt)-tp)


def select():
    path = STUDY / 'c14_rival_fit.npz'
    with np.load(path) as features:
        t, a = features['times'], features['amplitudes']
        fits = features['fit_projections']
        uids = features['ids']
    archive = ROOT / 'results/c14_full_sc2_port_325127/run-1'
    ts = np.load(archive/'spike_times.npy')
    ids = np.load(archive/'spike_clusters.npy')
    if not np.array_equal(ts[ids == 157], t):
        raise ValueError('Probe must cover every event in the archived neuron group')
    gt = np.sort(np.load(ROOT / 'Data Sets/c14/c14_extracellular_spikes.npy').reshape(-1))
    cut = 32401361 // 2
    train = t < cut
    if not eligible(t[train], 30000):
        raise ValueError('Insufficient training evidence for this group')
    own, alt = fits[:,0], fits[:,1:].max(axis=1)
    masks = {'baseline': np.ones(len(t), dtype=bool), 'better_rival': alt <= own}
    for v in (.8, .9, 1.0):
        masks[f'amplitude_{v}'] = a > v
        masks[f'weak_and_rival_{v}'] = (a > v) | (alt < .8 * own)
    train_scores = {name: score(t[train & keep], gt[gt < cut]) for name, keep in masks.items()}
    qualified = [k for k in masks if train_scores[k]['tp'] >= .95*train_scores['baseline']['tp']]
    def priority(k):
        return (train_scores[k]['accuracy'], k=='baseline', k.startswith('amplitude'), k=='better_rival')
    choice = max(qualified, key=priority)
    keep = masks[choice] if eligible(t, 30000) else masks['baseline']
    out = dict(selection_using='first half only', keep_minimum_known_match_fraction=.95,
               rule=choice, rival_probe_sha256=sha256(path), protocol_sha256=sha256(STUDY/'protocol.txt'),
               compared_template_ids=uids.tolist(), all_development_scores=train_scores,
               better_rival_events=int((alt>own).sum()),
               better_rival_by_template={str(u):int(((alt>own)&(fits[:,1:].argmax(axis=1)==j)).sum())
                                         for j,u in enumerate(uids[1:])},
               known_unit_full=dict(before=score(t,gt), after=score(t[keep],gt)),
               later_c14=dict(before=score(t[~train],gt[gt>=cut]), after=score(t[~train & keep],gt[gt>=cut])))
    save_report(STUDY/'selection.json',out)
    print(choice, out['known_unit_full'],out['later_c14'])


if __name__ == '__main__':
    select()
