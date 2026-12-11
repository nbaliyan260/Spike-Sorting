"""Independently score the new stage against the saved full runs and native outputs."""
import json
from pathlib import Path
import sys

import numpy as np

from evaluate_spike_sorting import count_matches, sha256
from verify_c14_benchmark import independent_best_cluster
from hpc_c14_ks4_baseline import save_report

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'repos/torchbci-official/torchbci/spykingcircus2'))
from refinement import weak_fit_rows, eligible_for_refinement

STUDY = ROOT/'reports/sc2_port_refinement_20261210'
PORT_BANK = ROOT/'reports/sc2_c14_matching_inputs_358264/port'


def run():
    assert json.loads((STUDY/'selection.json').read_text())['rule'] == 'amplitude_1.0'
    facts = {}
    for dataset, dirname in [('c14','c14_full_sc2_port_325127'), ('c46','c46_full_sc2_port_326146')]:
        base = ROOT/'results'/dirname
        gt_path = ROOT/f'Data Sets/{dataset}/{dataset}_extracellular_spikes.npy'
        truth = np.sort(np.load(gt_path).reshape(-1))
        manifest = json.loads((ROOT/f'benchmarks/{dataset}/dataset.json').read_text())
        assert sha256(gt_path)==manifest['metadata_sha256'][gt_path.name]
        archive = json.loads((base/'report.json').read_text())
        outputs = []
        infos = []
        for number in (1, 2):
            file = base/f'run-{number}'/'native.npz'
            prior = archive['runs'][number-1]
            assert sha256(file)==prior['native.npz_sha256']
            with np.load(file) as data:
                vec, ids = data['spikes'], data['unit_ids']
            labels = ids[vec['unit_index']]
            target = prior['accuracy']['matched_unit']
            times = vec['sample_index'][labels==target]
            if dataset=='c14':
                metadata=json.loads((PORT_BANK/'complete.json').read_text())
                assert sha256(PORT_BANK/'native.npy')==metadata['native_spikes_sha256']
                assert sha256(PORT_BANK/'bank.npz')==metadata['bank_sha256']
                with np.load(PORT_BANK/'bank.npz') as bank:
                    rejected, amps, eligible=weak_fit_rows(vec,ids,np.load(PORT_BANK/'native.npy'),bank['ids'],30000)
                assert len(amps)==rejected.sum()
                refined=vec[~rejected]
                refined_labels=ids[refined['unit_index']]
                result=independent_best_cluster(truth,refined['sample_index'],refined_labels,30)
                info=dict(scope='whole saved sorting with common archived OMP fits',
                          eligible_units=len(eligible),events_before=len(vec),events_after=len(refined),
                          events_removed=int(rejected.sum()),unit_ids_with_removed_events=len(np.unique(labels[rejected])))
                outputs.append((refined,ids))
            else:
                # C46 saved amplitudes only exist for the reference-matched unit.
                # For any other unit, even perfect rejection cannot yield accuracy
                # above its old recall: this refinement can only remove events.
                fits_path=ROOT/'reports/sc2_c46_c14_cutoff_359982/unit557_fitted_amplitudes.npz'
                with np.load(fits_path) as saved:
                    assert np.array_equal(times,saved['sample_index'])
                    gate=eligible_for_refinement(times,30000)
                    refined=times[saved['fitted_amplitude']>1.] if gate else times
                result=independent_best_cluster(truth,refined,np.full(len(refined),target),30)
                best_other=max(count_matches(truth,vec['sample_index'][labels==uid],30)
                               for uid in ids if uid!=target)/len(truth)
                assert best_other<result['accuracy']
                info=dict(scope='known unit only, other units bounded by their original recall',
                          eligible=bool(gate),other_unit_max_possible_accuracy=best_other,
                          intervals_within_1_5ms=int((np.diff(times)<=45).sum()))
                outputs.append((refined,np.array([target])))
            infos.append(dict(run=number,archive_sha256=sha256(file),baseline=prior['accuracy'],result=result,**info))
        facts[dataset]=dict(runs=infos,identical_in_reported_scope=all(np.array_equal(a,b) for a,b in zip(*outputs)))
    facts['research_rule_sha256']=sha256(STUDY/'selection.json')
    save_report(STUDY/'saved_run_verification.json',facts)
    print([(d,facts[d]['runs'][0]['result']) for d in ('c14','c46')])


if __name__=='__main__':
    run()
