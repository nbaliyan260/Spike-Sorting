"""Modular signal conditioning for SpyKING CIRCUS 2."""

from .cleaning import GreedyMerging
from .clustering import IterativeHDBSCAN
from .detection import MatchedFilterDetection
from .matching import OrthogonalMatchingPursuit, matching_templates
from .motion import MotionCorrection
from .preprocessing import BandpassCMR
from .sorter import run_spykingcircus2
from .whitening import LocalWhitening

__all__ = ["BandpassCMR", "LocalWhitening", "MotionCorrection", "MatchedFilterDetection", "IterativeHDBSCAN",
           "OrthogonalMatchingPursuit", "matching_templates", "GreedyMerging", "run_spykingcircus2"]
