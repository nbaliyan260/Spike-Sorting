"""Drift-aware template matching with a PyTorch coarse proposal and lag search."""
from math import ceil

import torch
from dartsort.peel.matching import ObjectiveUpdateTemplateMatchingPeeler
from dartsort.peel.matching_util import MatchingPeaks
from dartsort.templates import estimate_template_library
from dartsort.util.data_util import DARTsortSorting
from dartsort.util.peel_util import run_peeler
from dartsort.util.spiketorch import _nonzero_static, argrelmax_dedup_mask_no_thresh


def scaled_proposals(bank, conv, objective, *, radius, threshold, arange, padding, margin, scales):
    """Score the optimal template and time shift for each separated local maximum."""
    length = conv.shape[1]
    torch.add(-bank.obj_normsq[:, None], conv, alpha=2.0, out=objective)
    mask = argrelmax_dedup_mask_no_thresh(x=objective.amax(dim=0), dedup_radius=bank.filter_length_samples + radius,
                                          arange=arange[:length], padding=padding + margin)
    # DARTsort uses fixed-width GPU buffers even when few candidates survive.
    # Keep the same evaluation shape for the amplitude and fine-lag kernels.
    centers = _nonzero_static(mask, size=ceil(length / bank.filter_length_samples), le_ok=True).reshape(-1)
    valid = centers >= 0
    offsets = torch.arange(-radius, radius + 1, device=conv.device)
    windows = centers[:, None] + offsets
    windows.masked_fill_(~valid[:, None], 0)
    values = conv[:, windows.reshape(-1)]
    scores = torch.empty_like(values)
    amplitudes = torch.empty_like(values)
    bank.obj_from_conv_known_pos(conv=values, out=scores, scalings_out=amplitudes)
    best, choice = scores.T.reshape(len(centers), -1).max(dim=1)
    shift = choice // conv.shape[0]
    units = choice % conv.shape[0]
    times = centers + offsets[shift]
    keep = valid & (best >= threshold) & (times >= padding + margin) & (times < length - padding - margin)
    row = keep.nonzero(as_tuple=True)[0]
    if not len(row):
        return MatchingPeaks()
    amplitude = amplitudes.reshape(conv.shape[0], *windows.shape)[units[row], row, shift[row]] if scales else None
    return MatchingPeaks(times=times[row] - padding, template_inds=units[row], scores=best[row], scalings=amplitude)


class TemplateMatcher(ObjectiveUpdateTemplateMatchingPeeler):
    def find_peaks(self, *, residual, padded_conv, padded_objective, chunk_template_data, coarse_only=False):
        bank = chunk_template_data
        if not bank.scaling:
            return super().find_peaks(residual=residual, padded_conv=padded_conv, padded_objective=padded_objective,
                                      chunk_template_data=bank, coarse_only=coarse_only)
        peaks = scaled_proposals(bank, padded_conv, padded_objective[:-1], radius=self.p.peak_dt,
                                 threshold=self.thresholdsq, arange=self.b.obj_arange, padding=self.obj_pad_len,
                                 margin=self.whiten_pad // 2, scales=coarse_only or not self.is_upsampling)
        if coarse_only or not peaks.n_spikes:
            return peaks
        return bank.fine_match(peaks=peaks, residual=residual, conv=padded_conv, padding=self.obj_pad_len)


def match(recording, directory, sorting, motion, cfg, features, sampling, matcher_class=TemplateMatcher):
    params = cfg.matching_cfg
    model_dir = directory / "matching1_models"
    _, templates = estimate_template_library(
        recording=recording, sorting=sorting, motion=motion, min_template_ptp=params.min_template_ptp,
        always_keep_ptp=params.always_keep_ptp, min_template_snr=params.min_template_snr,
        min_template_count=params.min_template_count, depth_order=params.depth_order, waveform_cfg=cfg.waveform_cfg,
        template_cfg=cfg.template_cfg, realign_cfg=params.template_realignment_cfg,
        template_merge_cfg=params.template_merge_cfg, computation_cfg=cfg.computation_cfg,
        fit_featurization_tsvd=features.tpca_from_templates, featurization_cfg=features,
        template_npz_path=model_dir / "template_data.npz")
    matcher = matcher_class.from_config(recording=recording, waveform_cfg=cfg.waveform_cfg,
                                        matching_cfg=params, sampling_cfg=sampling, featurization_cfg=features,
                                        template_data=templates, motion=motion)
    path = run_peeler(matcher, output_directory=directory, hdf5_filename="matching1.h5",
                      model_subdir=model_dir.name, featurization_cfg=features, computation_cfg=cfg.computation_cfg,
                      ensure_coverage=1.0, save_fit_data=cfg.save_fit_data)
    return DARTsortSorting.from_peeling_hdf5(path, load_simple_features=False)
