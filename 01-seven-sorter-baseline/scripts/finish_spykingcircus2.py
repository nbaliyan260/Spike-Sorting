#!/usr/bin/env python3
"""Collect and independently verify an existing SpyKING CIRCUS 2 job; never submit jobs."""
import json, subprocess, sys, time, hashlib
from pathlib import Path
from datetime import datetime, timezone
from render_c14_report import render

ROOT=Path(__file__).resolve().parents[1]
JOB='292575'
REMOTE='MBZUAI-Lab:/home/nazish.baliyan/frontier_lab/'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','MBZUAI-Lab']
SOURCE='''import json,subprocess
from pathlib import Path
root=Path('/home/nazish.baliyan/frontier_lab')
d=json.loads((root/'results/c14_full_spykingcircus2_292575/benchmark.json').read_text())
q=subprocess.check_output(['squeue','-h','-u','nazish.baliyan','-o','%i %T %M'],text=True)
lines=(root/'logs/c14-spykingcircus2-292575.out').read_text(errors='replace').replace('\\r','\\n').splitlines()
print(json.dumps({'status':d['status'],'runs':[r.get('paired_accuracy') for r in d['runs']], 'error':d.get('error'), 'repeatability':d.get('repeatability'),'queue':q,'last_log':lines[-1] if lines else '', 'proof_exists':(root/'reports/spykingcircus2_c14_full_292575_independent.json').exists()}))
'''

def save(p,d):
    p.write_text(json.dumps(d,indent=2)+'\n')

def rsync(source,dest,filters=()):
    dest.mkdir(parents=True,exist_ok=True)
    subprocess.run(['rsync','-rt','--timeout=60','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',*filters,REMOTE+source,str(dest)+'/'],check=True)

def collect():
    folder=ROOT/f'results/c14_full_spykingcircus2_{JOB}'
    names=['run-*/','benchmark.json','parameters.json','input_mapping.json','unit_id_mapping.json','spike_times.npy','spike_clusters.npy']
    rsync(f'results/c14_full_spykingcircus2_{JOB}/',folder,[*['--include='+s for s in names],'--exclude=*'])
    proof=ROOT/f'reports/spykingcircus2_c14_full_{JOB}_independent.json'
    rsync('reports/'+proof.name,ROOT/'reports')
    rsync(f'logs/c14-spykingcircus2-{JOB}.out',ROOT/'reports/spykingcircus2')
    local_proof=ROOT/f'reports/spykingcircus2_c14_full_{JOB}_local_verification.json'
    subprocess.run([sys.executable,str(ROOT/'scripts/verify_c14_benchmark.py'),str(folder/'benchmark.json'),str(local_proof)],check=True)
    d=json.loads((folder/'benchmark.json').read_text());v=json.loads(local_proof.read_text())
    assert d['status']=='completed' and d['window']=='full' and len(d['runs'])==len(v['runs'])==2
    assert hashlib.sha256((ROOT/'scripts/hpc_spykingcircus2_c14.py').read_bytes()).hexdigest()==d['runner_sha256']
    assert d['raw_unchanged'] and v['all_checked_runs_passed']
    from verify_spykingcircus2_repeatability import verify
    verify()
    comp_path=ROOT/'reports/c14_full_comparison.json';comp=json.loads(comp_path.read_text())
    assert d['raw_sha256']==comp['raw_sha256'] and d['ground_truth_count']==comp['ground_truth_spikes']
    row={'algorithm':'SpyKING CIRCUS 2 2025.12','job_id':JOB,'status':'completed','completed_runs':2,'node':d['node'],
         'compute':'CPU, 4 allocated cores and workers; 1-second chunks; folder cache','result':str((folder/'benchmark.json').relative_to(ROOT)),
         'runs':[{'accuracy':r['paired_accuracy'],'process_seconds':r['process_seconds']} for r in d['runs']],
         'repeatability':d['repeatability'],'timing_scope':d['timing_scope'],'versions':d['versions'],
         'independently_verified':True,'independent_verification':str(local_proof.relative_to(ROOT)),
         'configuration_notes':['Pinned SpikeInterface 0.105.4 scientific defaults; all 374 connected channels; seed 42; disk preprocessing cache, four workers and one-second chunks.','Upstream CPU sorter via benchmark adapter; no native TorchBCI rewrite.']}
    comp['sorters']=[r for r in comp['sorters'] if r.get('job_id')!=JOB]+[row]
    comp['status']='completed_six_full_pairs_independently_verified';comp['updated_at_utc']=datetime.now(timezone.utc).isoformat()
    save(comp_path,comp);(ROOT/'reports/C14_BENCHMARK_REPORT.txt').write_text(render(comp))
    p=ROOT/'reports/spykingcircus2_setup.json';setup=json.loads(p.read_text())
    setup.update(status='completed_and_verified',full_accuracy=[r['paired_accuracy']['accuracy'] for r in d['runs']],
                 full_repeatability=d['repeatability'],full_result=row['result'],full_verification=row['independent_verification'],updated_at_utc=comp['updated_at_utc'])
    save(p,setup)
    scores=' / '.join(f"{r['paired_accuracy']['accuracy']:.2%}" for r in d['runs'])
    output_note='identical outputs' if d['repeatability']['exact_spike_times'] and d['repeatability']['exact_labels'] else 'outputs differ between runs'
    summary=f'SpyKING CIRCUS 2 2025.12: both full C14 runs completed and independently verified; accuracy {scores}, repeatability {d["repeatability"]["reproducibility_score"]:.6f}; {output_note}. Full job {JOB}. Accuracy covers one paired neuron at 1 ms. See reports/spykingcircus2_setup.json and reports/C14_BENCHMARK_REPORT.txt. This is an upstream CPU benchmark adapter, not a native TorchBCI port.'
    (ROOT/'reports/SPYKINGCIRCUS2_FULL_STATUS.txt').write_text(summary+'\n')
    sync=['reports/spykingcircus2_setup.json','reports/c14_full_comparison.json','reports/C14_BENCHMARK_REPORT.txt','reports/SPYKINGCIRCUS2_FULL_STATUS.txt','reports/spykingcircus2_full_repeatability_verification.json',str(local_proof.relative_to(ROOT))]
    subprocess.run(['rsync','-rtR','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',*sync,REMOTE],cwd=ROOT,check=True)
    print(summary,flush=True)

if __name__=='__main__':
    while True:
        try:
            result=subprocess.run(SSH+['python3 -'],input=SOURCE,capture_output=True,text=True,timeout=30,check=True)
            status=json.loads(result.stdout);save(ROOT/'reports/spykingcircus2_live_status.json',status)
            print(json.dumps({k:v for k,v in status.items() if k!='repeatability'}),flush=True)
            if status['status']=='failed':raise ValueError(status['error'])
            if status['status']=='completed' and status['proof_exists']:
                collect();break
            if not any(line.split()[0]==JOB for line in status['queue'].splitlines() if line.split()):
                raise ValueError('Job ended without a verified pair; inspect its Slurm log')
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
            print('Connection/transfer failed; retrying: '+str(error),flush=True)
        time.sleep(45)
