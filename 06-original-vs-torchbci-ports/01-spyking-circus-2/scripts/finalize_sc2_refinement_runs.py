"""Apply the final majority safeguard to raw-run screening checkpoints and compare outputs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'repos/torchbci-official/torchbci/spykingcircus2'))
import refinement
from refinement import majority_supported_removals
from evaluate_spike_sorting import sha256
from verify_c14_benchmark import independent_best_cluster
from hpc_c14_ks4_baseline import save_report

STUDY = ROOT/'reports/sc2_port_refinement_20261210'
JOBS = {'c14':('363222','363223'), 'c46':('363224','363225')}
ARCHIVES = {'c14':'c14_full_sc2_port_325127','c46':'c46_full_sc2_port_326146'}


def finish(dataset, study=STUDY, archive=None, ground_truth=None):
    gt_path = ground_truth or ROOT/f'Data Sets/{dataset}/{dataset}_extracellular_spikes.npy'
    gt=np.sort(np.load(gt_path).reshape(-1))
    root=archive or ROOT/'results'/ARCHIVES[dataset]
    original=json.loads((root/'report.json').read_text())
    saved=json.loads((study/'saved_run_verification.json').read_text())
    pair=[]; entries=[]
    for number,job in enumerate(JOBS[dataset],1):
        jobdir=study/f'{dataset}-{number}-{job}'
        report=json.loads((jobdir/'result.json').read_text())
        assert report['job']==job and report['pre_refinement_exact'] and report['run']==number
        original_file=root/f'run-{number}'/'native.npz'
        assert sha256(original_file)==original['runs'][number-1]['native.npz_sha256']
        with np.load(original_file) as f:
            vec,ids=f['spikes'],f['unit_ids']
        audit_file=jobdir/'weak_fit_audit.npz'
        assert sha256(audit_file)==report['audit_sha256']
        with np.load(audit_file) as f:
            rows=f['rejected_rows']; amps=f['fitted_amplitudes']
            assert np.array_equal(f['rejected_events'],vec[rows]) and np.array_equal(f['unit_ids'],ids)
        assert len(rows)==report['stage_counts']['weak_fits_removed'] and np.all(np.diff(rows)>0)
        assert np.all(amps<=1.) and np.isfinite(amps).all()
        supported=majority_supported_removals(vec['unit_index'],rows,len(ids))
        final_removed=rows[supported]
        keep=np.ones(len(vec),dtype=bool); keep[final_removed]=False
        final=vec[keep]
        final_file=jobdir/'refined_sorting.npz'
        np.savez_compressed(final_file,spikes=final,unit_ids=ids)
        np.savez_compressed(jobdir/'final_audit.npz',rejected_rows=final_removed,
                            rejected_events=vec[final_removed],fitted_amplitudes=amps[supported],unit_ids=ids)
        labels=ids[final['unit_index']]
        best=independent_best_cluster(gt,final['sample_index'],labels,30)
        assert best==saved[dataset]['runs'][number-1]['result']
        unit=best['matched_unit']; baseline=report['baseline']
        item=dict(run=number,job=job,original_native_sha256=sha256(original_file),
                  raw_sha256=report['raw_sha256'],first_stage_provenance=report['source_hashes'],
                  safeguards_source_sha256=sha256(Path(refinement.__file__)),
                  raw_run_seconds_through_first_screen=report['seconds'],baseline=baseline,refined=best,
                  matched_spikes_lost=baseline['tp']-best['tp'],extra_spikes_removed=baseline['fp']-best['fp'],
                  total_before=len(vec),total_after=len(final),whole_output_removed=len(final_removed),
                  changed_unit_count=len(np.unique(vec['unit_index'][final_removed])),total_units=len(ids),
                  checked_unit=int(unit),export_sha256=sha256(final_file))
        entries.append(item); pair.append((final,ids))
    exact=all(np.array_equal(a,b) for a,b in zip(*pair))
    if not exact:
        raise ValueError("Independent final outputs differ")
    result=dict(recording=dataset,runs=entries,identical_all_native_times_labels_and_unit_ids=exact,
                validation='Two independent full raw CPU runs reproduced their archived unfiltered outputs. '
                'The last majority safeguard used the saved pre-screen event vector and each fresh run’s audit.')
    save_report(study/f'{dataset}_fresh_pair.json',result)
    print(dataset,entries[0]['refined'],entries[0]['whole_output_removed'],exact)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',choices=JOBS)
    p.add_argument('--study', type=Path, default=STUDY)
    p.add_argument('--archive', type=Path)
    p.add_argument('--ground-truth', type=Path)
    args=p.parse_args()
    finish(args.recording,args.study,args.archive,args.ground_truth)
