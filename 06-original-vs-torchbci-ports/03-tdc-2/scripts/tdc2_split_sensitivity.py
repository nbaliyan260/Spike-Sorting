"""Full-recording test of one ISO-SPLIT setting in the deterministic TDC 2 port."""
import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torchbci.tridesclous2 as port
import torchbci.lupin.clustering as clustering

from hpc_sc2_port_pair import run_worker

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    find_clusters = clustering.find_clusters_from_peaks

    def split_with_lower_threshold(*cluster_args, method_kwargs, **kwargs):
        params = deepcopy(method_kwargs)
        options = params["split"]["method_kwargs"]["clusterer"]
        if options["isocut_threshold"] != 2.0:
            raise ValueError("Unexpected baseline ISO-SPLIT threshold")
        options["isocut_threshold"] = 1.0
        return find_clusters(*cluster_args, method_kwargs=params, **kwargs)

    with patch.object(clustering, "find_clusters_from_peaks", split_with_lower_threshold), patch.object(
        port, "run_tridesclous2", partial(port.run_tridesclous2, deterministic_sampling=True)
    ):
        run_worker("full", args.output, args.manifest, "tdc2")
