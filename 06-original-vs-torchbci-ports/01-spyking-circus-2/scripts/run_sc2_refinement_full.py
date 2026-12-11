"""Run the opt-in port from raw data, verify its pre-refinement output, then score."""
import argparse
import json
import os
from pathlib import Path
import random
import tempfile
import time
from unittest.mock import patch

import numpy as np


def run(dataset, number, study):
    import torch
    import spikeinterface as si
    from torchbci.spykingcircus2 import sorter
    from hpc_herdingspikes_c14 import paired_inputs, make_recording
    from hpc_c14_ks4_baseline import paired_accuracy, save_report
    from evaluate_spike_sorting import sha256
    from verify_c14_benchmark import independent_best_cluster

    base = Path.home()
    project = Path.home() / 'frontier_lab'
    root = project if dataset == 'c14' else base/'frontier_lab_sc2_c46'
    archive = (base/'frontier_lab_sc2_port/full-raw-pair-325127' if dataset == 'c14' else
               base/'frontier_lab_sc2_c46/pair-full-326146-attempt-0')
    expected = json.loads((archive/'report.json').read_text())
    manifest = root/'benchmarks'/dataset/'dataset.json'
    spec, window, raw_path, truth = paired_inputs('full', manifest, root)
    assert sha256(raw_path) == expected['input_sha256'] == window['sha256']
    assert os.environ['SLURM_CPUS_PER_TASK'] == '4' and si.__version__ == '0.105.4'
    for name, digest in expected['source_sha256'].items():
        if name != 'sorter.py':
            assert sha256(Path(sorter.__file__).parent/name) == digest, name
    for name in ('sorter.py', 'refinement.py'):
        assert sha256(Path(sorter.__file__).parent/name) == sha256(study/name), name
    record, _ = make_recording(spec, window, raw_path, root=root)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    dest = study/f'{dataset}-{number}-{os.environ["SLURM_JOB_ID"]}'
    dest.mkdir()
    source = archive/f'run-{number}'/'native.npz'
    assert sha256(source) == expected['runs'][number-1]['native.npz_sha256']
    with np.load(source) as saved:
        old, old_ids = saved['spikes'], saved['unit_ids']
    original = sorter.GreedyMerging.forward
    def verified_clean(*args, **kwargs):
        out = original(*args, **kwargs)
        if not (np.array_equal(out.sorting.to_spike_vector(), old) and
                np.array_equal(out.sorting.unit_ids, old_ids)):
            raise ValueError('Fresh pre-refinement events differ from the archived full run')
        return out
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='sc2-refine-', dir=os.environ.get('SLURM_TMPDIR', '/tmp')) as scratch:
        work = Path(scratch)/'work'
        with patch.object(sorter.GreedyMerging, 'forward', verified_clean):
            output = sorter.run_spykingcircus2(record, work, seed=42, n_jobs=4, mp_context='fork',
                                               refine_contaminated_units=True)
        runtime = time.monotonic()-started
        import shutil
        shutil.copyfile(work/'weak_fit_audit.npz',dest/'weak_fit_audit.npz')
    vec, ids = output.sorting.to_spike_vector(), np.asarray(output.sorting.unit_ids)
    np.savez_compressed(dest/'native.npz', spikes=vec, unit_ids=ids)
    with np.load(dest/'weak_fit_audit.npz') as audit:
        rejected=audit['rejected_rows']
        keep = np.ones(len(old), dtype=bool)
        keep[rejected]=False
        if not (np.array_equal(old[keep],vec) and np.array_equal(old[rejected],audit['rejected_events'])
                and np.array_equal(old_ids, ids)):
            raise ValueError('Audit does not reconstruct every event')
        eligible=audit['eligible_units'].tolist()
    t = vec['sample_index']; labs = ids[vec['unit_index']]
    score = paired_accuracy(truth, {int(u):t[labs==u] for u in ids},30)
    independent = independent_best_cluster(np.sort(truth), t, labs,30)
    assert all(score[k]==independent[k] for k in independent)
    save_report(dest/'result.json',dict(dataset=dataset,run=number,job=os.environ['SLURM_JOB_ID'],
        raw_sha256=window['sha256'],pre_refinement_exact=True,baseline=expected['runs'][number-1]['accuracy'],
        refined=score,seconds=runtime,eligible_units=eligible,stage_counts=output.stage_counts,
        source_hashes={k:sha256(study/k) for k in ('sorter.py','refinement.py')},
        audit_sha256=sha256(dest/'weak_fit_audit.npz'),export_sha256=sha256(dest/'native.npz')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['c14','c46']);p.add_argument('number',type=int,choices=[1,2])
    p.add_argument('study',type=Path);a=p.parse_args()
    run(a.dataset,a.number,a.study)
