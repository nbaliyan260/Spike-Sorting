"""Same-input comparisons against the installed upstream kernels on a pilot recording."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from dartsort.clustering.agglomerate import clean_final_sorting
from dartsort.peel.matching import ObjectiveUpdateTemplateMatchingPeeler
from dartsort.peel.subtract_util import LinearMatchedFilterProposer
from dartsort.util.preprocess_util import ibllikecmr
from torchbci.dartsort.clustering import clean
from torchbci.dartsort.detection import SubtractionDetector, TemporalPCAProposer
from torchbci.dartsort.matching import TemplateMatcher
from torchbci.dartsort.preprocessing import preprocess


def proof(name):
    return Path(os.environ["DARTSORT_AUDIT_DIR"]) / (name + ".json")


def passed(path, **details):
    path.write_text(json.dumps(details, indent=2) + "\n")


def check_preprocessing(recording):
    port, reference = preprocess(recording), ibllikecmr(recording, "float32")
    count = recording.get_num_samples()
    for begin in range(0, count, 30000):
        end = min(begin + 30000, count)
        a = port.get_traces(start_frame=begin, end_frame=end)
        b = reference.get_traces(start_frame=begin, end_frame=end)
        np.testing.assert_array_equal(a, b)
    passed(proof("preprocessing"), frames=count, channels=port.get_num_channels(), exact=True)


class CheckedProposer(TemporalPCAProposer):
    def dense(self, traces):
        observed = super().dense(traces)
        path = proof("detection")
        if not path.exists():
            reference = LinearMatchedFilterProposer.dense(self, traces)
            torch.testing.assert_close(observed, reference, rtol=0, atol=0)
            passed(path, shape=list(observed.shape), exact=True)
        return observed


class CheckedDetector(SubtractionDetector):
    proposer_class = CheckedProposer


class CheckedMatcher(TemplateMatcher):
    def find_peaks(self, **kwargs):
        port = super().find_peaks(**kwargs)
        path = proof("matching")
        if not path.exists() and port.n_spikes:
            # Compare identical inputs before and after TorchScript specialization.
            def upstream():
                return ObjectiveUpdateTemplateMatchingPeeler.find_peaks(self, **kwargs)

            early = upstream()
            steady = upstream()
            repeated_port = super().find_peaks(**kwargs)
            fields = ("times", "template_inds", "scores", "scalings", "up_inds", "time_shifts")
            def differences(left, right):
                result = {}
                for field in fields:
                    x, y = getattr(left, field), getattr(right, field)
                    if x is None or y is None or x.shape != y.shape:
                        result[field] = 0 if x is y else "different shape or missing"
                    else:
                        result[field] = float((x - y).abs().max()) if x.numel() else 0
                return result
            record = dict(first_port_vs_first_reference=differences(port, early),
                          reference_vs_reference=differences(early, steady),
                          steady_port_vs_reference=differences(repeated_port, steady),
                          port_vs_port=differences(port, repeated_port))
            passed(proof("matching_diagnostics"), **record)
            for field in fields:
                torch.testing.assert_close(getattr(repeated_port, field), getattr(steady, field),
                                           rtol=0, atol=0, msg=lambda msg: f"{field}: {msg}")
                if field in ("times", "template_inds", "up_inds", "time_shifts"):
                    torch.testing.assert_close(getattr(port, field), getattr(early, field), rtol=0, atol=0)
            passed(path, accepted=port.n_spikes, exact=True, comparison="steady-state on identical inputs",
                   **record)
        return port


def checked_clean(sorting, motion, radius):
    reference, _ = clean_final_sorting(sorting, motion=motion, dedup_ms=radius, in_place=False)
    port = clean(sorting, motion, radius)
    np.testing.assert_array_equal(port.labels, reference.labels)
    np.testing.assert_array_equal(port.times_samples, reference.times_samples)
    path = proof("initial_clean")
    if path.exists():
        path = proof("final_clean")
    passed(path, events=len(port), exact=True)
    return port
