#!/usr/bin/env python3
"""Monitor existing jobs and optionally collect verified results; never submit jobs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
REMOTE = r'''
import json,subprocess,re,time
from pathlib import Path
root=Path('/home/nazish.baliyan/frontier_lab')
job=JOB
report_job=REPORT_JOB
user_queue=subprocess.check_output(['squeue','-h','-u','nazish.baliyan','-o','%i %T %M'],text=True)
queue='\n'.join(line.strip() for line in user_queue.splitlines() if line.split() and line.split()[0] in (job,report_job))
p=root/f'results/c14_full_klusta_{job}/benchmark.json'
d=json.loads(p.read_text()) if p.exists() else {}
log=root/f'logs/c14-klusta-{job}.out'
lines=log.read_text(errors='replace').replace('\r','\n').splitlines() if log.exists() else []
last=next((s.strip() for s in reversed(lines) if s.strip()),'')
group=next((s.strip() for s in reversed(lines) if 'Clustering group ' in s),'')
setup=json.loads((root/'reports/klusta_setup.json').read_text())
result={'time_dubai':time.strftime('%Y-%m-%d %H:%M:%S'),'job_id':job,'queue':queue,
        'status':d.get('status'),'completed_runs':sum('paired_accuracy' in r for r in d.get('runs',[])),
        'runs':[{'accuracy':r.get('paired_accuracy'),'process_seconds':r.get('process_seconds')} for r in d.get('runs',[])],
        'repeatability':d.get('repeatability'),'error':d.get('error'),
        'latest_log':last,'latest_group':group,'finalized_status':setup.get('full_job',{}).get('status')}
print(json.dumps(result))
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job')
    parser.add_argument('report_job')
    parser.add_argument('--collect-on-completion', action='store_true',
                        help='Download and verify completed results, then update the saved project reports')
    args=parser.parse_args()
    if not (args.job.isdigit() and args.report_job.isdigit()):
        parser.error('Job identifiers must be numeric')
    (ROOT/'reports/klusta_monitor.pid').write_text(str(os.getpid())+'\n')
    print(f'Monitor PID {os.getpid()}; collect on completion: {args.collect_on_completion}',flush=True)
    source=REMOTE.replace('job=JOB','job='+repr(args.job)).replace('report_job=REPORT_JOB','report_job='+repr(args.report_job))
    destination=ROOT/'reports/klusta_live_status.json'
    previous={}
    while True:
        current=None
        try:
            result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                '-o','ServerAliveInterval=5','-o','ServerAliveCountMax=1','MBZUAI-Lab','python3 -'],
                input=source,text=True,capture_output=True,timeout=25)
            if result.returncode:
                raise RuntimeError(result.stderr.strip())
            current=json.loads(result.stdout)
            previous=current
            destination.write_text(json.dumps(current,indent=2)+'\n')
            group=re_group(current['latest_group'])
            latest=current['latest_log'].split('score=')[0].strip()
            print(f"{current['time_dubai']} run {current['completed_runs']}/2; {group}; {latest}",flush=True)
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
            destination.write_text(json.dumps({'connection_error':str(error),'last_verified_status':previous},indent=2)+'\n')
            print('Connection check failed: '+str(error),flush=True)
        if current is not None and not current['queue']:
            print(json.dumps(current,indent=2),flush=True)
            if args.collect_on_completion:
                from collect_klusta_completion import collect, save
                try:
                    collect(args.job)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
                    print('Collection transport failed; will retry: '+str(error),flush=True)
                    time.sleep(45)
                    continue
                except Exception as error:
                    save(ROOT/f'reports/klusta_completion_{args.job}/collection_status.json',
                         {'status':'needs_review','error':str(error),'job_id':args.job})
                    raise
            return
        time.sleep(45)

def re_group(line):
    import re
    match=re.search(r'Clustering group (\d+)',line)
    return 'channel group '+str(int(match.group(1))+1)+'/6' if match else 'pre-clustering'

if __name__=='__main__':
    main()
