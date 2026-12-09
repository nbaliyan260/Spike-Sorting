"""Independently reconstruct public clusters from preserved segment assignments."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import hashlib
folder=Path(sys.argv[1]);proof=[]
root=Path(__file__).resolve().parents[1]
spec=json.loads((root/'benchmarks/c14/dataset.json').read_text())
probe=root/spec['probe_file']
if not probe.exists(): probe=root/'Data Sets/c14'/probe.name
assert hashlib.sha256(probe.read_bytes()).hexdigest()==spec['metadata_sha256'][probe.name]
mat=loadmat(probe);connected=mat['connected'].ravel().astype(bool)
expected_ids=mat['chanMap0ind'].ravel()[connected]
expected_positions=np.column_stack((mat['xcoords'].ravel(),mat['ycoords'].ravel()))[connected]
for i in (1,2):
 p=folder/f'run-{i}';s=json.loads((p/'upstream_structure.json').read_text());z=np.load(p/'upstream_segments.npz')
 mapping_in=json.loads((p/'input_mapping.json').read_text())
 assert np.array_equal(mapping_in['raw_channel_ids'],expected_ids)
 assert np.array_equal(mapping_in['positions_um'],expected_positions)
 ids=[];trains=[]
 for cid in range(s['segment_cluster_counts'][0]):
  current=cid;parts=[z[f'segment_0_unit_{cid}']]
  for j in range(1,len(s['segment_cluster_counts'])):
   current=int(z[f'assignment_{j-1}'][current])
   if current<0: break
   parts.append(z[f'segment_{j}_unit_{current}'])
  else:
   ids.append(cid);trains.append(np.concatenate(parts))
 assert ids==s['public_unit_ids'] and len(trains)>0
 mapping=json.loads((p/'unit_id_mapping.json').read_text())
 t=np.load(p/'spike_times.npy');c=np.load(p/'spike_clusters.npy')
 assert len(t)==sum(len(a) for a in trains)
 for cid,st in zip(ids,trains):
  norm=next(int(k) for k,v in mapping.items() if int(v)==cid)
  assert np.array_equal(t[c==norm],np.sort(st)),(i,cid)
 assert json.loads((p/'input_verification.json').read_text())['all_samples_verified']
 proof.append(dict(run=i,verified=True,units=len(ids),spikes=len(t)))
(folder/'export_verification.json').write_text(json.dumps(dict(verified=True,runs=proof,method='Independent traversal of all segment assignments; exact public cluster export and zero-based samples'),indent=2)+'\n')
print(proof)
