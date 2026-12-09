#!/usr/bin/env python3
"""Collect an already completed Klusta pair; never submit or rerun sorting jobs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from check_klusta_artifacts import check
from render_c14_report import render

ROOT = Path(__file__).resolve().parents[1]
REMOTE = 'MBZUAI-Lab:/home/nazish.baliyan/frontier_lab/'
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=2'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def transfer(source, destination, filters=()):
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-rt', '--timeout=60', '-e', SSH, *filters,
                    REMOTE + source, str(destination) + '/'], check=True)


def collect(job):
    if not str(job).isdigit():
        raise ValueError('A numeric existing job ID is required')
    result = ROOT / f'results/c14_full_klusta_{job}'
    stage = ROOT / f'reports/klusta_completion_{job}'
    proof_name = f'klusta_c14_full_{job}_independent.json'
    for name in ('klusta_setup.json', proof_name, 'c14_full_comparison.json', 'KLUSTA_FULL_STATUS.txt'):
        transfer('reports/' + name, stage)
    setup = json.loads((stage / 'klusta_setup.json').read_text())
    if setup['full_job']['job_id'] != str(job) or setup['full_job']['status'] != 'completed_and_verified':
        raise ValueError('HPC completion record is not a verified full pair for this job')
    allowed = ['run-*/', 'benchmark.json', 'parameters.json', 'recording.prm', 'probe.prb',
               'unit_id_mapping.json', 'recording.kwik', 'spike_times.npy', 'spike_clusters.npy']
    transfer(f'results/c14_full_klusta_{job}/', result,
             [*[f'--include={pattern}' for pattern in allowed], '--exclude=*'])
    transfer(f'logs/c14-klusta-{job}.out', stage)
    validation = check(result, stage / proof_name)
    if validation['weighted_repeatability_needs_separate_review']:
        raise ValueError('Outputs differ: independently review weighted repeatability before publishing')
    artifact_name = f'klusta_c14_full_{job}_artifact_verification.json'
    save(stage / artifact_name, validation)
    comparison = json.loads((stage / 'c14_full_comparison.json').read_text())
    previous = json.loads((ROOT / 'reports/c14_full_comparison.json').read_text())
    prior_rows = [row for row in previous['sorters'] if not row['algorithm'].startswith('Klusta')]
    new_prior_rows = [row for row in comparison['sorters'] if not row['algorithm'].startswith('Klusta')]
    if prior_rows != new_prior_rows:
        raise ValueError('Existing non-Klusta comparison rows changed; review before merging')
    row = next(r for r in comparison['sorters'] if r['algorithm'].startswith('Klusta'))
    benchmark = json.loads((result / 'benchmark.json').read_text())
    assert benchmark['window'] == 'full', 'A short diagnostic must not be published as a full-C14 result'
    assert row['job_id'] == str(job) and row['completed_runs'] == 2
    assert [r['accuracy'] for r in row['runs']] == [r['paired_accuracy'] for r in benchmark['runs']]
    assert row['repeatability'] == benchmark['repeatability']
    now = datetime.now(timezone.utc).isoformat()
    setup['updated_at_utc'] = now
    setup['full_job']['last_verified_progress'] = 'Both full runs and transferred artifacts verified: ' + now
    setup['report_job']['status'] = 'completed'
    setup['local_artifact_verification'] = 'reports/' + artifact_name
    setup['local_artifacts_collected_at_utc'] = now
    targets = ['reports/KLUSTA_SETUP.txt', 'reports/klusta_setup.json',
               'reports/c14_full_comparison.json', 'reports/c14_expansion_progress.json',
               'benchmarks/ks4/confirmed_protocol.json']
    for name in (proof_name, artifact_name, 'KLUSTA_FULL_STATUS.txt'):
        shutil.copy2(stage / name, ROOT / 'reports' / name)
    save(ROOT / 'reports/klusta_setup.json', setup)
    save(ROOT / 'reports/c14_full_comparison.json', comparison)
    (ROOT / 'reports/C14_BENCHMARK_REPORT.txt').write_text(render(comparison))
    protocol_path = ROOT / 'benchmarks/ks4/confirmed_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    protocol['next_requested_sorter'].update(status='full_C14_pair_completed_and_verified',
                                            verification='reports/' + proof_name)
    protocol['latest_batch_status'] = 'completed_four_full_pairs_independently_verified'
    protocol['next_action'] = 'Four full C14 pairs completed. Use the verified comparison; native TorchBCI integration and formal timing studies remain subsequent work.'
    save(protocol_path, protocol)
    progress_path = ROOT / 'reports/c14_expansion_progress.json'
    progress = json.loads(progress_path.read_text())
    progress.update(status=protocol['latest_batch_status'], updated_at_utc=now)
    progress['full_run_jobs'] = [r for r in progress['full_run_jobs'] if r.get('job') != str(job)] + [{
        'algorithm': row['algorithm'], 'job': str(job), 'status': 'completed_and_verified',
        'completed_runs': 2, 'accuracy_per_run': [r['accuracy']['accuracy'] for r in row['runs']],
        'repeatability': row['repeatability']['reproducibility_score'], 'exact_outputs': True,
        'verification': 'reports/' + proof_name, 'artifact_verification': 'reports/' + artifact_name}]
    save(progress_path, progress)
    scores = ' / '.join(f"{r['accuracy']['accuracy']:.2%}" for r in row['runs'])
    times = ' / '.join(f"{r['process_seconds']:.2f}" for r in row['runs'])
    completion = (f'Klusta full C14 job `{job}` is complete: two independently verified runs, accuracy {scores}, '
                  f'identical spike times and labels (repeatability 1.0), diagnostic process times {times} seconds. '
                  'Local artifacts match the HPC proof. This is the upstream CPU implementation with the pinned '
                  'SpikeInterface preset and six fixed spatial groups; it is not a native TorchBCI port. '
                  'Accuracy refers to C14’s one paired neuron. The earlier empty-graph 40.11% diagnostic remains excluded.')
    setup_text = ROOT / 'reports/KLUSTA_SETUP.txt'
    old = setup_text.read_text()
    marker = '\n\nHISTORICAL SETUP NOTES\n'
    history = old.split(marker, 1)[-1]
    setup_text.write_text('CURRENT VERIFIED STATUS\n' + completion.replace('`', '') + marker + history)
    save(stage / 'collection_status.json', {'status': 'completed_and_locally_verified', 'job_id': str(job),
                                           'updated_at_utc': now, 'report': 'reports/C14_BENCHMARK_REPORT.txt'})
    sync_paths = targets + ['reports/C14_BENCHMARK_REPORT.txt', 'reports/' + artifact_name,
                           str((stage / 'collection_status.json').relative_to(ROOT))]
    subprocess.run(['rsync', '-rtR', '--timeout=60', '-e', SSH, *sync_paths, REMOTE],
                   cwd=ROOT, check=True)
    print(completion, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job')
    args = parser.parse_args()
    collect(args.job)
