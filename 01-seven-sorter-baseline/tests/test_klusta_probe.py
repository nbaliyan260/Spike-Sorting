"""Regression check for unsigned C14 coordinates silently dropping graph edges."""
import sys
import unittest
from pathlib import Path
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from hpc_klusta_c14 import build_probe_groups

class KlustaProbeTest(unittest.TestCase):
    def test_c14_graph_against_integer_distance_oracle(self):
        source = ROOT / 'Data Sets/c14/chanMap.mat'
        if not source.exists():
            source = ROOT / 'data/c14/chanMap.mat'
        mat = loadmat(source)
        self.assertEqual(mat['xcoords'].dtype.kind, 'u')
        groups = build_probe_groups(mat)
        observed_channels = []
        edge_counts = []
        for group in groups.values():
            channels = group['channels']
            coordinates = {int(k): tuple(map(int, xy)) for k, xy in group['geometry'].items()}
            expected = set()
            for i, a in enumerate(channels):
                for b in channels[i + 1:]:
                    dx = coordinates[a][0] - coordinates[b][0]
                    dy = coordinates[a][1] - coordinates[b][1]
                    if dx * dx + dy * dy <= 10000:
                        expected.add((a, b))
            self.assertEqual(set(map(tuple, group['graph'])), expected)
            self.assertTrue(expected)
            edge_counts.append(len(expected))
            observed_channels.extend(channels)
        self.assertEqual(edge_counts, [495, 486, 487, 495, 493, 406])
        expected_channels = mat['chanMap0ind'].ravel()[mat['connected'].ravel().astype(bool)]
        self.assertEqual(sorted(observed_channels), sorted(map(int, expected_channels)))
        self.assertEqual(len(set(observed_channels)), 374)

if __name__ == '__main__':
    unittest.main()
