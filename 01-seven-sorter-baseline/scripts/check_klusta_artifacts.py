#!/usr/bin/env python3
"""Check transferred Klusta artifacts against their independent HPC proof."""
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from verify_c14_benchmark import digest, verify_klusta_geometry

ROOT=Path(__file__).resolve().parents[1]

def check(folder, proof_path):
    manifest=folder/'benchmark.json'
    report=json.loads(manifest.read_text())
    proof=json.loads(proof_path.read_text())
    spec=json.loads((ROOT/'benchmarks/c14/dataset.json').read_text())
    assert report['algorithm']=='Klusta' and report['status']=='completed'
    assert len(report['runs'])==len(proof['runs'])==2 and proof['all_checked_runs_passed']
    assert digest(manifest)==proof['benchmark_sha256']
    assert digest(ROOT/'scripts/verify_c14_benchmark.py')==proof['verifier_sha256']
    assert digest(ROOT/'scripts/hpc_klusta_c14.py')==report['runner_sha256']
    assert report['raw_unchanged'] and report['raw_sha256']==spec['windows'][report['window']]['sha256']
    assert report['accuracy_tolerance_samples']==30 and report['sampling_frequency_hz']==30000
    arrays=[]; configs=[]; checked=[]
    for i,(run,verified) in enumerate(zip(report['runs'],proof['runs']),1):
        path=folder/f'run-{i}'
        params=json.loads((path/'parameters.json').read_text())
        assert params==run['parameters']
        configs.append(params)
        prm={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((path/'recording.prm').read_text()).body if isinstance(n,ast.Assign)}
        assert prm['spikedetekt']==params['detection']
        assert prm['klustakwik2']=={k:params['clustering'][k] for k in ('num_cpus','num_starting_clusters')}
        assert prm['traces']['sample_rate']==30000 and prm['traces']['n_channels']==384 and prm['traces']['dtype']=='int16'
        assert verified['probe_geometry']['verified'] and verified['upstream_export']['verified']
        geometry=verify_klusta_geometry(path,spec)
        assert geometry==verified['probe_geometry']
        assert digest(path/'recording.kwik')==verified['upstream_export']['kwik_sha256']
        pair=[]
        for name in ('spike_times','spike_clusters'):
            assert digest(path/(name+'.npy'))==run[name+'_sha256']
            pair.append(np.load(path/(name+'.npy'),allow_pickle=False))
        arrays.append(pair)
        checked.append({'run':i,'accuracy':run['paired_accuracy']['accuracy'],'probe_geometry_verified':True,'upstream_export_hash_verified':True,'actual_prm_matches_record':True})
    assert configs[0]==configs[1], 'Repeated runs used different configurations'
    same_times=bool(np.array_equal(arrays[0][0],arrays[1][0]))
    same_labels=bool(np.array_equal(arrays[0][1],arrays[1][1]))
    assert same_times==proof['exact_spike_times']==report['repeatability']['exact_spike_times']
    assert same_labels==proof['exact_labels']==report['repeatability']['exact_labels']
    if same_times and same_labels:
        assert report['repeatability']['reproducibility_score']==1.0
    return {'checked_at_utc':datetime.now(timezone.utc).isoformat(),'artifact_checks_passed':True,
            'benchmark_sha256':digest(manifest),'proof_file':str(proof_path),'window':report['window'],
            'identical_configurations':True,'exact_spike_times':same_times,'exact_labels':same_labels,
            'weighted_repeatability_needs_separate_review':not(same_times and same_labels),'runs':checked}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('proof',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=check(args.folder,args.proof)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
