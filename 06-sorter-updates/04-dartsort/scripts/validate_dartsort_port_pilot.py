"""Replay upstream drift registration and final clustering on the port's saved 30-second stage inputs."""
import argparse
import dataclasses
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import os

import numpy as np
import torch
from dartsort import DARTsortSorting, DARTsortUserConfig, cluster
from dartsort.util.internal_config import to_internal_config
from dartsort.peel.matching import ObjectiveUpdateTemplateMatchingPeeler
from dartsort.templates import TemplateData
from dartsort.util.peel_util import run_peeler
from torchbci.dartsort.matching import TemplateMatcher
from dartsort.util.main_util import _matching_step_cfgs, ds_all_to_workdir, motion_needs_peaks
from dartsort.util.motion import MotionInfo, get_motion_info
from dartsort.util.preprocess_util import ibllikecmr
from hpc_herdingspikes_c14 import paired_inputs, make_recording


class ReferenceFirstMatcher(TemplateMatcher):
    """Evaluate the upstream implementation first on a fresh process's first nonempty GPU chunk."""
    def find_peaks(self, **kwargs):
        first = ObjectiveUpdateTemplateMatchingPeeler.find_peaks(self, **kwargs)
        destination = Path(os.environ["DART_MATCH_REPLAY"])
        if first.n_spikes and not destination.exists():
            again = ObjectiveUpdateTemplateMatchingPeeler.find_peaks(self, **kwargs)
            port = super().find_peaks(**kwargs)
            result = {}
            for field in ("times", "template_inds", "up_inds", "time_shifts", "scores", "scalings"):
                a, b, c = (getattr(x, field) for x in (first, again, port))
                torch.testing.assert_close(b, c, atol=0, rtol=0)
                if field in ("times", "template_inds", "up_inds", "time_shifts"):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                result[field] = 0 if a is None else float((a-b).abs().max())
            destination.write_text(json.dumps(result))
        return first


def replay_matching(signal, scratch, sort_dir, cfg, motion, features, sampling):
    model = "matching1_models"
    shutil.copytree(sort_dir / model, scratch / model)
    templates = TemplateData.from_npz(scratch / model / "template_data.npz")
    matcher = ReferenceFirstMatcher.from_config(signal, waveform_cfg=cfg.waveform_cfg, matching_cfg=cfg.matching_cfg,
                                                featurization_cfg=features, sampling_cfg=sampling,
                                                template_data=templates, motion=motion)
    os.environ["DART_MATCH_REPLAY"] = str(scratch / "reference_first.json")
    run_peeler(matcher, output_directory=scratch, hdf5_filename="replay.h5", model_subdir=model,
               featurization_cfg=features, computation_cfg=cfg.computation_cfg, chunk_starts_samples=np.array([0]),
               skip_resid_snips=True)
    return json.loads((scratch / "reference_first.json").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    root = args.manifest.resolve().parents[2]
    spec, window, raw, _ = paired_inputs("first30s", args.manifest, root)
    source = json.loads((args.run / "run.json").read_text())
    assert source["dataset"] == spec["dataset"] and source["raw_sha256"] == window["sha256"]
    sort_dir = args.run / "sorter"
    cfg = to_internal_config(DARTsortUserConfig(already_preprocessed="no", preprocessing="ibllikecmr",
        seed=42, device="cuda:0", n_jobs_cpu=4, n_jobs_gpu=1, n_jobs_small=4, n_jobs_small_gpu=1,
        motion_n_jobs_gpu=1, work_in_tmpdir=False, copy_recording_to_tmpdir="if_preprocessing",
        tmpdir_parent=json.loads((args.run / "parameters.json").read_text())["tmpdir"]))
    assert json.loads(json.dumps(dataclasses.asdict(cfg))) == json.loads((sort_dir / "_dartsort_internal_config.json").read_text())
    record, _ = make_recording(spec, window, raw, root=root)
    torch.set_num_threads(4)
    reference_signal = ibllikecmr(record, "float32")
    with TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        scratch = Path(tmp)
        signal, _ = ds_all_to_workdir(internal_cfg=cfg, output_dir=sort_dir, work_dir=scratch, recording=reference_signal)
        sub = DARTsortSorting.from_peeling_hdf5(sort_dir / "subtraction.h5", load_simple_features=False)
        # The complete short recording supplies all motion peaks directly.
        assert not motion_needs_peaks(cfg, signal, sub)
        expected_motion = get_motion_info(recording=signal, sorting=sub, motion_cfg=cfg.motion_estimation_cfg,
                                          computation_cfg=cfg.motion_computation_cfg, waveform_cfg=cfg.waveform_cfg,
                                          sampling_cfg=cfg.peeler_sampling_cfg)
        saved = MotionInfo.try_load(sort_dir)
        a, b = expected_motion.to_spikeinterface(), saved.to_spikeinterface()
        np.testing.assert_array_equal(a.temporal_bins_s[0], b.temporal_bins_s[0])
        np.testing.assert_array_equal(a.spatial_bins_um, b.spatial_bins_um)
        np.testing.assert_allclose(a.displacement[0], b.displacement[0], atol=1e-4, rtol=1e-6)
        matched = DARTsortSorting.from_peeling_hdf5(sort_dir / "matching1.h5", load_simple_features=False)
        init, feats, steps, match_features, sampling = _matching_step_cfgs(True, cfg)
        cold_reference = replay_matching(signal, scratch, sort_dir, cfg, saved, match_features, sampling)
        reference = cluster(signal, matched, saved, clustering_cfg=init, clustering_features_cfg=feats,
                            refinement_cfgs=steps, computation_cfg=cfg.computation_cfg)
        with np.load(sort_dir / "dartsort_sorting.npz", allow_pickle=False) as final:
            np.testing.assert_array_equal(final["times_samples"], reference.times_samples)
            np.testing.assert_array_equal(final["labels"], reference.labels)
        result = dict(dataset=spec["dataset"], window="first30s", source_job=source["job"], verified=True,
                      full_displacement_shape=list(a.displacement[0].shape),
                      max_drift_error_um=float(np.max(np.abs(a.displacement[0]-b.displacement[0]))),
                      upstream_final_labels_exact=True, final_events=len(reference),
                      first_vs_second_upstream_peak_difference=cold_reference, steady_reference_vs_port_exact=True)
        args.report.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
