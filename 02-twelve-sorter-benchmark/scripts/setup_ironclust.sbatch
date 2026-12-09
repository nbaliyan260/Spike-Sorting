#!/bin/bash
#SBATCH --job-name=ironclust-install
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:nvidia-rtx-5000-ada-generation:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ironclust-install-%j.out
set -euo pipefail
cd "$HOME"/frontier_lab
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SINGULARITY_CACHEDIR="$HOME"/frontier_lab/containers/cache
export SINGULARITY_TMPDIR=/tmp/benchmark-ironclust-build-${SLURM_JOB_ID}
mkdir -p containers "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
python3 - <<'PY'
import json, urllib.request
from pathlib import Path
p=Path('reports/ironclust_image.json')
if not p.exists():
    url='https://hub.docker.com/v2/repositories/spikeinterface/ironclust-compiled-base/tags/latest'
    d=json.load(urllib.request.urlopen(url,timeout=60))
    images=[x for x in d['images'] if x['architecture']=='amd64' and x['os']=='linux']
    assert len(images)==1
    digest=images[0]['digest']
    r={'registry_url':url,'repository':'spikeinterface/ironclust-compiled-base','tag_at_resolution':'latest','digest':digest,'platform':'linux/amd64','uri':'docker://spikeinterface/ironclust-compiled-base@'+digest,'sif':'containers/ironclust-'+digest.split(':')[1][:12]+'.sif','registry_metadata':d}
    p.write_text(json.dumps(r,indent=2)+'\n')
print(p.read_text())
PY
image=$(python3 -c "import json;print(json.load(open('reports/ironclust_image.json'))['sif'])")
uri=$(python3 -c "import json;print(json.load(open('reports/ironclust_image.json'))['uri'])")
if [[ ! -f "$image" ]]; then singularity pull "$image" "$uri"; fi
sha256sum "$image" > reports/ironclust-image-sha256.txt
singularity inspect --json "$image" > reports/ironclust-image-inspect.json
singularity exec --cleanenv --nv "$image" bash -ec 'command -v p_ironclust; command -v python; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum "$(command -v p_ironclust)"' > reports/ironclust-container-preflight.txt
if [[ ! -x .venv-ironclust/bin/python ]]; then .venv/bin/python -m venv .venv-ironclust; fi
p=.venv-ironclust/bin/python
$p -m pip install 'spikeinterface==0.105.4' 'numpy==2.2.6' 'scipy==1.15.3'
$p -m pip check
$p -m pip freeze > reports/ironclust-environment-${SLURM_JOB_ID}.txt
$p - <<'PY'
import json,os,platform,inspect,hashlib
from pathlib import Path
from importlib.metadata import version
import spikeinterface.sorters as ss
p=Path(inspect.getfile(ss.IronClustSorter))
r={'status':'container_and_host_environment_ready','job_id':os.environ['SLURM_JOB_ID'],'python':platform.python_version(),'versions':{x:version(x) for x in ('spikeinterface','numpy','scipy')},'wrapper_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'image':json.loads(Path('reports/ironclust_image.json').read_text()),'image_sha256':Path('reports/ironclust-image-sha256.txt').read_text().split()[0],'default_parameters':ss.get_default_sorter_params('ironclust')}
Path('reports/ironclust_environment.json').write_text(json.dumps(r,indent=2)+'\n')
print('IronClust container and host environment ready; actual sorter execution still needs short C14 validation.')
PY
