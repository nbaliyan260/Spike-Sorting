import numpy as np
from importlib.util import find_spec
from unittest import skipUnless

from torchbci.spykingcircus2 import GreedyMerging
from torchbci.spykingcircus2.matching import SPIKE_DTYPE


def test_candidate_screen_applies_exact_boundaries():
    # The first pair is exactly at 50 um, 100 spikes and 20% contamination.
    positions = np.array([[0., 0.], [30., 40.], [0., 0.], [0., 0.], [51., 0.]])
    similarities = np.ones((5, 5))
    result = GreedyMerging.candidate_mask([100, 100, 99, 100, 100], [.2, .2, 0., .21, 0.],
                                          positions, similarities, 50., .25)
    assert np.argwhere(result).tolist() == [[0, 1], [1, 4]]
    similarities[0, 1] = .75
    assert not GreedyMerging.candidate_mask([100]*5, [0.]*5, positions, similarities, 50., .25)[0, 1]


@skipUnless(find_spec("spikeinterface"), "Requires the pinned SC2 runtime")
def test_merge_and_censor_spikes():
    """Two copies of a unit with known close spike pairs exercise an actual merge."""
    import spikeinterface as si
    from probeinterface import Probe
    from spikeinterface.sorters.internal.spyking_circus2 import final_cleaning_circus
    from spikeinterface.core.base import minimum_spike_dtype

    fs = 30000
    rec = si.NumpyRecording(np.zeros((160000, 4), dtype="f4"), fs)
    probe = Probe(ndim=2)
    probe.set_contacts(positions=[[0., 0.], [0., 20.], [0., 40.], [0., 60.]], shapes="circle",
                       shape_params={"radius": 5.})
    probe.set_device_channel_indices(np.arange(4))
    rec.set_probe(probe, in_place=True)
    wave = np.exp(-((np.arange(60) - 15) / 3.)**2)
    shapes = np.tile(-wave[:, None] * [10., 5., 2., 1.], (2, 1, 1)).astype("f4")
    bank = si.Templates(shapes, fs, 15, sparsity_mask=np.ones((2, 4), bool), channel_ids=rec.channel_ids,
                        unit_ids=np.array([7, 19]), probe=probe)
    frames = np.arange(100, 150000, 1000)
    later = frames + 400
    later[::10] = frames[::10] + 60  # 2 ms, inside the merge censor window
    spikes = np.zeros(2*len(frames), dtype=SPIKE_DTYPE)
    spikes["sample_index"][::2], spikes["sample_index"][1::2] = frames, later
    spikes["cluster_index"][1::2] = 1
    spikes["amplitude"] = 1
    v = np.zeros(len(spikes), dtype=minimum_spike_dtype)
    v["sample_index"], v["unit_index"] = spikes["sample_index"], spikes["cluster_index"]
    base = si.NumpySorting(v, fs, bank.unit_ids)
    noise = np.ones(4)
    expected = final_cleaning_circus(rec, base, bank, amplitude_scalings=spikes["amplitude"], noise_levels=noise,
                                     job_kwargs={"n_jobs": 1})
    actual = GreedyMerging()(rec, bank, spikes, noise_levels=noise, job_kwargs={"n_jobs": 1})
    assert len(actual.merge_history) == 1
    assert actual.merge_history[0][1] == [7, 19]
    np.testing.assert_array_equal(expected.unit_ids, actual.sorting.unit_ids)
    output = actual.sorting.to_spike_vector()
    np.testing.assert_array_equal(output, expected.sorting.to_spike_vector())
    assert len(output) == len(spikes) - len(later[::10])
