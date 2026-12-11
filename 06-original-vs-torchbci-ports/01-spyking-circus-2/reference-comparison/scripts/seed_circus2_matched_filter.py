"""Scoped seed plumbing for SI 0.105.4's matched-filter noise sampler.

The sorter seed does not reach MatchedFilteringPeakDetector.random_chunk_kwargs.
Passing this through the sorter detection dictionary also reaches the initial
locally-exclusive detector, which cannot accept that keyword. Intercept only
the matched-filter call; preserve all thresholds and the default five chunks.
No upstream installation files or NumPy RNG APIs are modified.
"""
import functools
from importlib.metadata import version

def install(seed):
    if version('spikeinterface') != '0.105.4':
        raise RuntimeError('Re-audit seed plumbing before using a different SpikeInterface version')
    import spikeinterface.sortingcomponents.peak_detection as module
    original = module.detect_peaks
    @functools.wraps(original)
    def seeded(*args, **kwargs):
        if kwargs.get('method') == 'matched_filtering':
            method = dict(kwargs.get('method_kwargs') or {})
            chunks = dict(method.get('random_chunk_kwargs', {'num_chunks_per_segment': 5}))
            chunks.setdefault('seed', seed)
            method['random_chunk_kwargs'] = chunks
            kwargs['method_kwargs'] = method
        return original(*args, **kwargs)
    module.detect_peaks = seeded
