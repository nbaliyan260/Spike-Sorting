"""Finish a replay from its saved fit arrays, preserving distinct rows at tied times."""
import json
import sys
from pathlib import Path
import numpy as np
from tdc2_rival_replay import write_refined
out, ref, manifest, job = sys.argv[1:]
out = Path(out)
with np.load(out/"fits.npz") as fits:
    write_refined(out, Path(ref), 802, fits, json.loads(Path(manifest).read_text())["windows"]["full"]["sha256"], job)
