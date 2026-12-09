#!/usr/bin/env python3
"""Copy and locally verify a completed experimental C14 pair, without baseline edits."""
import argparse, json, subprocess, sys
from pathlib import Path
from verify_c14_variant_repeatability import verify
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('result_name')
a=p.parse_args()
if Path(a.result_name).name!=a.result_name or not a.result_name.startswith('c14_'):
    raise ValueError('Use one C14 results directory name')
folder=ROOT/'results'/a.result_name;folder.mkdir(parents=True,exist_ok=True)
includes=['run-*/','benchmark.json','parameters.json','input_mapping.json','unit_id_mapping.json','spike_times.npy','spike_clusters.npy','repeatability_control.json','stage_audit.jsonl']
subprocess.run(['rsync','-rt','--timeout=60','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',*['--include='+x for x in includes],'--exclude=*','MBZUAI-Lab:/home/nazish.baliyan/frontier_lab/results/'+a.result_name+'/',str(folder)+'/'],check=True)
out=ROOT/'reports/repeatability';out.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,str(ROOT/'scripts/verify_c14_benchmark.py'),str(folder/'benchmark.json'),str(out/(a.result_name+'_local_accuracy_proof.json'))],check=True)
verify(folder,out/(a.result_name+'_local_repeatability_proof.json'))
print('Collected and independently verified '+a.result_name)
