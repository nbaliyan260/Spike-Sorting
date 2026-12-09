#!/usr/bin/env python3
"""Collect this study's two submitted full pairs; never submit or overwrite baselines."""
import json, subprocess, sys, time, hashlib
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
TRIALS={'tridesclous':'c14_full_tridesclous_stable_292996','spykingcircus2':'c14_full_spykingcircus2_seeded_parallel_293029'}
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','MBZUAI-Lab','python3 -']
baseline=ROOT/'reports/c14_full_comparison.json'
baseline_hash=hashlib.sha256(baseline.read_bytes()).hexdigest()
pending=dict(TRIALS);last={};deadline=time.monotonic()+26*3600
while pending and time.monotonic()<deadline:
    for algorithm,name in list(pending.items()):
        code=f'''import json
from pathlib import Path
r=Path('/home/nazish.baliyan/frontier_lab')
p=r/'reports/repeatability/{name}_summary.json'
b=r/'results/{name}/benchmark.json'
d=json.loads(b.read_text()) if b.exists() else {{'status':'not_started','runs':[]}}
print(json.dumps({{'status':d['status'],'completed_runs':len(d.get('runs',[])),'error':d.get('error'),'summary':json.loads(p.read_text()) if p.exists() else None}}))
'''
        try:
            x=subprocess.run(SSH,input=code,text=True,capture_output=True,timeout=40,check=True)
            state=json.loads(x.stdout)
            signature=(state['status'],state['completed_runs'],bool(state['summary']))
            if last.get(name)!=signature:
                print(datetime.now(timezone.utc).isoformat(),name,signature,flush=True);last[name]=signature
            if state['status']=='failed':raise RuntimeError(str(state['error']))
            if state['summary']:
                subprocess.run([sys.executable,str(ROOT/'scripts/collect_c14_variant.py'),name],check=True,cwd=ROOT)
                assert hashlib.sha256(baseline.read_bytes()).hexdigest()==baseline_hash,'Original baseline changed unexpectedly'
                summary=state['summary'];summary['locally_verified']=True
                (ROOT/f'reports/repeatability/{name}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
                p=ROOT/'reports/repeatability/study.json';d=json.loads(p.read_text());d[algorithm]['full_result']=summary
                d['updated_at_utc']=datetime.now(timezone.utc).isoformat()
                del pending[algorithm]
                if not pending:d['status']='both_full_controls_completed_and_independently_verified'
                p.write_text(json.dumps(d,indent=2)+'\n')
                print('VERIFIED FULL RESULT',algorithm,summary['accuracy'],summary['repeatability']['reproducibility_score'],flush=True)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            print('Connection/collection retry:',name,type(e).__name__,flush=True)
    if pending:time.sleep(45)
if pending:raise TimeoutError('Collection timed out; remote jobs and reports remain available')
print('Both experimental pairs collected. Original six baselines unchanged.',flush=True)
