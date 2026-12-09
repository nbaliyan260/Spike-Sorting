"""Stage C14 outputs on Lustre and submit the pinned sorter launchers from there."""
from pathlib import Path
import os
import subprocess
import json
import tempfile

lab = (Path.home() / "frontier_lab")
root = (Path.home() / "frontier_lab_consensus_recovery/fresh_c14_20261119")
os.chdir(root)
try:
    with tempfile.NamedTemporaryFile(dir=lab/"logs") as probe:
        probe.write(b"test")
        probe.flush()
    print("Home log creation succeeded", flush=True)
except OSError as e:
    print("Home log write:", e, flush=True)
for name in ("scripts","reports/repeatability"):
    (root/name).mkdir(parents=True, exist_ok=True)
for name in ("benchmarks","data","repos",".venv",".venv-dartsort",".venv-spyking-circus-v1"):
    if not (root/name).exists():
        (root/name).symlink_to(lab/name)
for name in ("hpc_dartsort_c14.py","hpc_herdingspikes_c14.py","hpc_c14_ks4_baseline.py","hpc_spyking_circus_v1.py","hpc_c14_circus_pair.py","evaluate_spike_sorting.py","verify_dartsort_export.py"):
    src=(lab/"scripts"/name).read_text().replace("is_relative_to(repo)", "is_relative_to(repo.resolve())")
    (root/"scripts"/name).write_text(src)
for name in ("hpc_dartsort_c14.sbatch","hpc_c14_ks4_baseline.sbatch","hpc_c14_circus_pair.sbatch"):
    src=(lab/"scripts"/name).read_text()
    if name=="hpc_dartsort_c14.sbatch":
        src=src.replace("cd "+str(lab),"cd "+str(root))
        src=src[:src.index('if [[ "$window" = full')] + src[src.index('.venv-dartsort/bin/python scripts/hpc_dartsort_c14.py'):src.index('.venv-dartsort/bin/python scripts/finalize')]
    src=src.replace('set -euo pipefail','set -euo pipefail\nexport PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$SLURM_SUBMIT_DIR/cache" MPLCONFIGDIR="$SLURM_SUBMIT_DIR/cache/matplotlib"')
    (root/"scripts"/name).write_text(src)
score=(root/"score.sbatch").read_text().replace('$lab/results/', '$PWD/results/')
(root/"score-retry.sbatch").write_text(score)
def submit(stage,args):
    marker=root/"jobs"/("retry-"+stage)
    if not marker.exists():
        job=subprocess.check_output(["sbatch","--parsable",*args],text=True).strip()
        marker.write_text(job)
    return marker.read_text().strip()
jobs={}
for stage,script in (("dartsort","hpc_dartsort_c14"),("ks4","hpc_c14_ks4_baseline"),("circus","hpc_c14_circus_pair")):
    jobs[stage]=submit(stage,["--mem=64G","--time=04:00:00","--output="+str(root/"logs"/(stage+"-%j.out")),"scripts/"+script+".sbatch","full"])
ids=list(jobs.values())
jobs["score"]=submit("score",["--dependency=afterok:"+":".join(ids),"--kill-on-invalid-dep=yes","score-retry.sbatch",*ids])
print(json.dumps(jobs),flush=True)
