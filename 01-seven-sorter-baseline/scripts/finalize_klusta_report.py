#!/usr/bin/env python3
"""Save a terminal Klusta status after the dependent full C14 Slurm job ends."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
root=Path(__file__).resolve().parents[1]
job=sys.argv[1]
assert job.isdigit()
manifest=root/f'results/c14_full_klusta_{job}/benchmark.json'
proof_file=root/f'reports/klusta_c14_full_{job}_independent.json'
status_file=root/'reports/klusta_setup.json'
status=json.loads(status_file.read_text())
report=json.loads(manifest.read_text()) if manifest.exists() else {}
proof=json.loads(proof_file.read_text()) if proof_file.exists() else {}
agreement=report.get('repeatability') or {}
repeat_verified=(proof.get('exact_spike_times') is True and proof.get('exact_labels') is True
                 and agreement.get('exact_spike_times') is True and agreement.get('exact_labels') is True
                 and agreement.get('reproducibility_score')==1.0)
verified=(report.get('status')=='completed' and proof.get('all_checked_runs_passed')
          and repeat_verified
          and len(proof.get('runs',[]))==2 and len(report.get('runs',[]))==2
          and all(r.get('probe_geometry',{}).get('verified') and r.get('upstream_export',{}).get('verified') for r in proof.get('runs',[]))
          and proof.get('benchmark_sha256')==hashlib.sha256(manifest.read_bytes()).hexdigest())
status['updated_at_utc']=datetime.now(timezone.utc).isoformat()
status.setdefault('full_job',{}).update({'job_id':job,'status':'completed_and_verified' if verified else 'ended_without_verified_pair',
                    'manifest':str(manifest.relative_to(root)), 'verification':str(proof_file.relative_to(root)) if proof else None})
status['status']=status['full_job']['status']
lines=['KLUSTA C14 STATUS',status['updated_at_utc'],'',f'Full C14 job {job}: {status["status"]}.']
if verified:
    status['full_job']['accuracy']=[r['paired_accuracy']['accuracy'] for r in report['runs']]
    status['full_job']['process_seconds']=[r['process_seconds'] for r in report['runs']]
    status['full_job']['repeatability']=report['repeatability']
    for i,r in enumerate(report['runs'],1):
        lines.append(f'Run {i}: accuracy {r["paired_accuracy"]["accuracy"]:.2%}; process time {r["process_seconds"]:.2f} seconds.')
    lines.append('Repeatability: '+str(report['repeatability']))
    status['scores']['full']=status['full_job']['accuracy']
    status['resume']='Full C14 Klusta pair completed and independently verified. Use the full comparison and preserved manifests. The earlier empty-graph diagnostic remains excluded.'
    comparison_file=root/'reports/c14_full_comparison.json'
    comparison=json.loads(comparison_file.read_text())
    assert report['raw_sha256']==comparison['raw_sha256']
    assert report['ground_truth_count']==comparison['ground_truth_spikes']
    assert report['accuracy_tolerance_samples']==comparison['accuracy_tolerance_samples']
    row={'algorithm':'Klusta 3.0.16 / KlustaKwik2 0.2.7','job_id':job,
         'compute':f'CPU, {report["allocated_cpus"]} allocated cores',
         'status':'completed','completed_runs':2,'node':report['node'],
         'result':str(manifest.relative_to(root)),
         'runs':[{'accuracy':r['paired_accuracy'],'process_seconds':r['process_seconds']} for r in report['runs']],
         'repeatability':report['repeatability'],'timing_scope':report['timing_scope'],
         'independent_verification':str(proof_file.relative_to(root)),
         'independently_verified':True,
         'verification_scope':'Both full-recording runs; independent spike matching, probe geometry, upstream KWIK export, and exact output-array comparison',
         'configuration_notes':['Pinned SpikeInterface detection/clustering preset, including 50 starting clusters; not all upstream defaults.',
             'All 374 connected channels in six non-overlapping spatial groups (maximum 64); 100 um adjacency, no cross-group merging.',
             'Grouping can split units at group boundaries. The earlier empty-graph diagnostic 289860 is excluded.'],
         'preset_source':report['preset_source']}
    row['hardware_record']=status['full_job'].get('hardware_record')
    row['slurm_record']=status['full_job'].get('slurm_record')
    row['versions']=report['versions']
    row['environment_freeze']='reports/klusta-environment-289838.txt'
    comparison['sorters']=[r for r in comparison['sorters'] if not r['algorithm'].startswith('Klusta')]+[row]
    comparison['updated_at_utc']=status['updated_at_utc']
    comparison['status']='completed_four_full_pairs_independently_verified'
    comparison['interpretation_limits']=[s for s in comparison['interpretation_limits'] if not s.startswith('Original Circus and HerdingSpikes2')]
    comparison['interpretation_limits'].append('Circus, HerdingSpikes2 and Klusta use upstream benchmark adapters; native TorchBCI rewrites and dashboard integration remain separate work. Klusta uses an explicit grouping and reference preset.')
    comparison_file.write_text(json.dumps(comparison,indent=2)+'\n')
    from render_c14_report import render
    (root/'reports/C14_BENCHMARK_REPORT.txt').write_text(render(comparison))
else:
    status['full_job']['error']=report.get('error','Consult Slurm log; both runs and independent verification did not complete.')
    if report.get('status')=='completed' and not repeat_verified:
        status['full_job']['error']='Both sorting runs completed, but repeatability needs separate review before publishing the verified comparison.'
    lines.append(status['full_job']['error'])
lines += ['', 'Accuracy refers to C14\'s one paired neuron; 1 ms = 30 samples at 30 kHz.',
          'All 374 connected channels are processed in six fixed spatial groups (maximum 64).',
          'Grouping may split neurons at boundaries; no cross-group merge is performed.',
          'This is the upstream CPU reference through a benchmark adapter, not a native TorchBCI port.',
          'Process times are diagnostic; no controlled CPU/GPU speedup is claimed.',
          'Manifest: '+str(manifest), 'Verification: '+str(proof_file), '']
status_file.write_text(json.dumps(status,indent=2)+'\n')
(root/'reports/KLUSTA_FULL_STATUS.txt').write_text('\n'.join(lines))
print('\n'.join(lines))
