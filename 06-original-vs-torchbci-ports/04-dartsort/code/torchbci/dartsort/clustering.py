"""Run motion-aware mixture refinements, then deduplicate and order surviving units."""
import numpy as np
from dartsort.clustering import SimpleMatrixFeatures, StableWaveformFeatures, get_clusterer
from dartsort.clustering.agglomerate import dedup_unit
from dartsort.clustering.cluster_util import reorder_by_depth
from dartsort.util.internal_config import WaveformConfig


def clean(sorting, motion, radius_ms):
    labels = sorting.labels.copy()
    scores = None
    for name in ("gmm_log_liks", "scores"):
        if sorting.has_dataset(name):
            selection = (slice(None), 0) if name == "gmm_log_liks" else ()
            scores = sorting.load_dataset(name, sl=selection)
            if scores is not None:
                break
    if scores is not None and radius_ms >= 0:
        if scores.ndim > 1:
            scores = scores[:, 0]
        radius = WaveformConfig.ms_to_samples(ms=radius_ms, sampling_frequency=sorting.sampling_frequency)
        # Group once, preserving input order when unit and timestamp both tie.
        order = np.lexsort((sorting.times_samples, labels))
        groups = np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
        for group in groups:
            if len(group) < 2 or labels[group[0]] < 0:
                continue
            times = sorting.times_samples[group]
            gaps = np.diff(times)
            if np.any(gaps <= radius):
                discard = dedup_unit(times, gaps, scores[group], radius)
                labels[group[discard]] = -1
    cleaned = sorting.ephemeral_replace(labels=labels)
    return reorder_by_depth(cleaned, motion=motion, in_place=True)[0]


def cluster(recording, sorting, motion, cfg, initialization, feature_cfg, refinements, clean_stage=clean):
    """The supported benchmark configurations end each refinement chain with cleaning."""
    steps = [r for r in refinements if r is not None]
    if not steps or steps[-1].refinement_strategy != "clean":
        raise ValueError("Expected a final clean refinement")
    model = get_clusterer(clustering_cfg=initialization, refinement_cfgs=steps[:-1],
                          computation_cfg=cfg.computation_cfg)
    inputs = dict(sorting=sorting, motion=motion, clustering_features_cfg=feature_cfg,
                  computation_cfg=cfg.computation_cfg)
    features = SimpleMatrixFeatures.from_config(**inputs) if model.needs_simple_features() else None
    stable = StableWaveformFeatures.from_config(**inputs) if model.needs_stable_features() else None
    refined = model.cluster(recording=recording, sorting=sorting, features=features,
                            stable_features=stable, motion=motion)
    return clean_stage(refined, motion, steps[-1].dedup_ms)
