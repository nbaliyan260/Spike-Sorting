"""Compare 30-second detection/matching event lists with both implementations using identical fitted models."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import random
import shutil

import h5py
import numpy as np
import torch
from dartsort import DARTsortUserConfig, SubtractionPeeler, ObjectiveUpdateTemplateMatchingPeeler, TemplateData
from dartsort.util.internal_config import to_internal_config
from dartsort.util.main_util import ds_all_to_workdir, _matching_step_cfgs
from dartsort.util.motion import MotionInfo
from dartsort.util.peel_util import run_peeler
from dartsort.util.preprocess_util import ibllikecmr
from torchbci.dartsort.detection import SubtractionDetector
from torchbci.dartsort.matching import TemplateMatcher
from hpc_herdingspikes_c14 import paired_inputs, make_recording


def compare(first, second, names):
    def rows(path):
        with h5py.File(path) as data:
            return np.sort(np.rec.fromarrays([data[k][:].astype('int64') for k in names], names=names))
    a, b = rows(first), rows(second)
    ua, na = np.unique(a, return_counts=True)
    ub, nb = np.unique(b, return_counts=True)
    _, ia, ib = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    common = int(np.minimum(na[ia], nb[ib]).sum())
    return dict(reference=len(a), port=len(b), identical_events=common,
                exact=np.array_equal(a,b), event_f1=2*common/(len(a)+len(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    root = args.manifest.resolve().parents[2]
    spec, window, raw, _ = paired_inputs("first30s", args.manifest, root)
    record, _ = make_recording(spec, window, raw, root=root)
    torch.set_num_threads(4)
    cfg = to_internal_config(DARTsortUserConfig(already_preprocessed="no", preprocessing="ibllikecmr",
        seed=42, device="cuda:0", n_jobs_cpu=4, n_jobs_gpu=1, n_jobs_small=4, n_jobs_small_gpu=1,
        motion_n_jobs_gpu=1, work_in_tmpdir=False, copy_recording_to_tmpdir="if_preprocessing", tmpdir_parent=os.environ["TMPDIR"]))
    models = args.run / "sorter"
    motion = MotionInfo.try_load(models)
    _, _, _, match_features, match_sampling = _matching_step_cfgs(True, cfg)
    result = dict(dataset=spec["dataset"], window="first30s", source=str(models), stages={})
    with TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        signal, _ = ds_all_to_workdir(internal_cfg=cfg, output_dir=models, work_dir=Path(tmp),
                                      recording=ibllikecmr(record,"float32"))
        for stage in ("subtraction","matching1"):
            for kind in ("upstream","port"):
                random.seed(42)
                np.random.seed(42)
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                out = args.output / kind
                out.mkdir(exist_ok=True)
                model_dir = stage+"_models"
                shutil.copytree(models / model_dir, out / model_dir)
                if stage == "subtraction":
                    detector = SubtractionPeeler if kind=="upstream" else SubtractionDetector
                    features = cfg.featurization_cfg
                    peeler = detector.from_config(recording=signal, waveform_cfg=cfg.waveform_cfg,
                        subtraction_cfg=cfg.initial_detection_cfg, featurization_cfg=features,
                        sampling_cfg=cfg.peeler_sampling_cfg)
                else:
                    matcher = ObjectiveUpdateTemplateMatchingPeeler if kind=="upstream" else TemplateMatcher
                    features = match_features
                    peeler = matcher.from_config(recording=signal, waveform_cfg=cfg.waveform_cfg,
                        matching_cfg=cfg.matching_cfg, featurization_cfg=features, sampling_cfg=match_sampling,
                        template_data=TemplateData.from_npz(out/model_dir/"template_data.npz"), motion=motion)
                run_peeler(peeler, output_directory=out, hdf5_filename=stage+".h5", model_subdir=model_dir,
                           featurization_cfg=features, computation_cfg=cfg.computation_cfg, skip_resid_snips=True)
            names = ["times_samples","channels"]
            if stage=="matching1":
                names.append("labels")
            result["stages"][stage] = compare(args.output/"upstream"/(stage+".h5"), args.output/"port"/(stage+".h5"), names)
            (args.output/"proof.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
