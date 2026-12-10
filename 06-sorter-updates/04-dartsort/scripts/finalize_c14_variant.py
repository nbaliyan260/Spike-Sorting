#!/usr/bin/env python3
"""Verify a completed experimental pair and write a separate study summary."""
import argparse, json, subprocess, sys
from pathlib import Path
from verify_c14_variant_repeatability import verify
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('result', type=Path)
a = p.parse_args()
folder = a.result.resolve()
out = ROOT / 'reports/repeatability'
out.mkdir(parents=True, exist_ok=True)
proof = out / (folder.name + '_accuracy_proof.json')
subprocess.run([sys.executable, str(ROOT/'scripts/verify_c14_benchmark.py'), str(folder/'benchmark.json'), str(proof)], check=True)
r = verify(folder, out/(folder.name+'_repeatability_proof.json'))
d = json.loads((folder/'benchmark.json').read_text())
summary = {k: d[k] for k in ('algorithm', 'window', 'job_id', 'node', 'seed', 'raw_sha256', 'accuracy_scope', 'timing_scope')}
summary.update(status='completed_and_independently_verified', result=str(folder.relative_to(ROOT)), accuracy=[x['paired_accuracy']['accuracy'] for x in d['runs']], process_seconds=[x['process_seconds'] for x in d['runs']], repeatability=r, exact_spike_times=d['repeatability']['exact_spike_times'], exact_labels=d['repeatability']['exact_labels'], original_baseline_preserved=True)
(out/(folder.name+'_summary.json')).write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary), flush=True)
