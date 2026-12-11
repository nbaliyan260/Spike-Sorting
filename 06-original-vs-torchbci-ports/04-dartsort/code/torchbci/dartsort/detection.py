"""Subtraction detection with a TorchBCI temporal-PCA proposal field."""
from dataclasses import fields

import torch.nn.functional as F
from dartsort.peel import SubtractionPeeler
from dartsort.peel.subtract_util import LinearMatchedFilterProposer
from dartsort.util.data_util import DARTsortSorting
from dartsort.util.peel_util import run_peeler


class TemporalPCAProposer(LinearMatchedFilterProposer):
    def dense(self, traces):
        count = traces.shape[0] - self.receptive_field + 1
        result = traces.new_empty((count, traces.shape[1]))
        width = self.time_chunk or count
        for start in range(0, count, width):
            end = min(start + width, count)
            signal = traces[start:end + self.receptive_field - 1].T.unsqueeze(1)
            response = F.conv1d(signal, self.filters.unsqueeze(1))
            result[start:end] = response.square().sum(dim=1).T
        return result


class SubtractionDetector(SubtractionPeeler):
    proposer_class = TemporalPCAProposer

    def _build_chunk_subtracter(self):
        engine = super()._build_chunk_subtracter()
        proto = engine.proposer
        # The model-fit pass uses voltage peaks until the PCA filters exist.
        if isinstance(proto, LinearMatchedFilterProposer):
            if proto.reduction != "sum":
                raise ValueError("Expected the temporal PCA proposal bank")
            args = {f.name: getattr(proto, f.name) for f in fields(proto) if f.init}
            # Construction normalizes the original filters once.
            args["filters"] = self.b.proposal_filters
            engine.proposer = self.proposer_class(**args)
        return engine


def detect(recording, directory, cfg, detector_class=SubtractionDetector):
    peeler = detector_class.from_config(recording=recording, waveform_cfg=cfg.waveform_cfg,
                                        subtraction_cfg=cfg.initial_detection_cfg,
                                        featurization_cfg=cfg.featurization_cfg, sampling_cfg=cfg.peeler_sampling_cfg)
    limit = cfg.subsampling_spikes_per_channel
    path = run_peeler(peeler, output_directory=directory, hdf5_filename="subtraction.h5",
                      model_subdir="subtraction_models", featurization_cfg=cfg.featurization_cfg,
                      computation_cfg=cfg.computation_cfg, save_fit_data=cfg.save_fit_data,
                      stop_after_n_spikes=None if limit is None else limit * recording.get_num_channels(),
                      ensure_coverage=cfg.subsampling_fraction(recording))
    return DARTsortSorting.from_peeling_hdf5(path, load_simple_features=False)
