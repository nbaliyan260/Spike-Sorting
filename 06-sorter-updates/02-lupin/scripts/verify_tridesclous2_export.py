"""Compare normalized benchmark arrays to the upstream final sorting, without SI."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify_run(folder):
    folder = Path(folder)
    native = folder / 'sorter/sorter_output/sorting'
    info = json.loads((native / 'numpysorting_info.json').read_text())
    assert info['sampling_frequency'] == 30000 and info['num_segments'] == 1
    spikes = np.load(native / 'spikes.npy', allow_pickle=False)
    assert set(spikes.dtype.names) == {'sample_index', 'unit_index', 'segment_index'}
    assert len(spikes) and np.all(spikes['segment_index'] == 0)
    assert np.all(spikes['sample_index'] >= 0)
    assert np.all((spikes['unit_index'] >= 0) & (spikes['unit_index'] < len(info['unit_ids'])))
    times = np.load(folder / 'spike_times.npy', allow_pickle=False)
    labels = np.load(folder / 'spike_clusters.npy', allow_pickle=False)
    mapping = json.loads((folder / 'unit_id_mapping.json').read_text())
    assert len(times) == len(labels) == len(spikes)
    assert set(map(str, np.unique(labels))) == set(mapping)
    native_ids = {str(uid): i for i, uid in enumerate(info['unit_ids'])}
    assert len(set(mapping.values())) == len(mapping)
    assert set(mapping.values()) == {str(info['unit_ids'][i]) for i in np.unique(spikes['unit_index'])}
    for normalized_id, original_id in mapping.items():
        expected = spikes['sample_index'][spikes['unit_index'] == native_ids[original_id]]
        assert np.array_equal(np.sort(expected), times[labels == int(normalized_id)])
    proof = dict(verified=True, units=len(mapping), spikes=len(times),
                 native_sha256=hashlib.sha256((native / 'spikes.npy').read_bytes()).hexdigest(),
                 method='Direct NumPy parsing of final upstream sorting; every spike and unit mapping checked; zero-based sample clock')
    (folder / 'export_verification.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    proofs = [verify_run(args.folder / f'run-{i}') for i in (1, 2)]
    (args.folder / 'export_verification.json').write_text(json.dumps(dict(verified=True, runs=proofs), indent=2) + '\n')
    print(json.dumps(proofs))
