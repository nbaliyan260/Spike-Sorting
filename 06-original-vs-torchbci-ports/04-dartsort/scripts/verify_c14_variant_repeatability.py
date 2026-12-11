import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
def verify(folder, output):
 p=Path(folder);d=json.loads((p/'benchmark.json').read_text())
 assert d['status']=='completed' and len(d['runs'])==2
 params=[json.loads((p/f'run-{i}/parameters.json').read_text()) for i in (1,2)]
 for config in params: config.get('cache_preprocessing', {}).pop('folder', None)
 assert params[0]==params[1]
 controls=[p/f'run-{i}/repeatability_control.json' for i in (1,2)]
 if any(x.exists() for x in controls):
  assert all(x.exists() for x in controls)
  assert json.loads(controls[0].read_text())==json.loads(controls[1].read_text())
 assert json.loads((p/'run-1/input_mapping.json').read_text())==json.loads((p/'run-2/input_mapping.json').read_text())
 pairs=[(np.load(p/f'run-{i}/spike_times.npy'),np.load(p/f'run-{i}/spike_clusters.npy')) for i in (1,2)]
 def count(a,b):
  lo=np.searchsorted(b,a-1);hi=np.searchsorted(b,a+1,side='right');idx=np.flatnonzero(hi>lo)
  rows=np.repeat(idx,(hi-lo)[idx]);cols=np.concatenate([np.arange(lo[k],hi[k]) for k in idx]) if len(idx) else np.empty(0,dtype=int)
  g=csr_matrix((np.ones(len(rows),dtype=np.int8),(rows,cols)),shape=(len(a),len(b)))
  return int(np.count_nonzero(maximum_bipartite_matching(g,perm_type='column')>=0))
 trains=[[t[c==u] for u in np.unique(c)] for t,c in pairs]
 f=np.array([[2*count(a,b)/(len(a)+len(b)) for b in trains[1]] for a in trains[0]],dtype=np.float32)
 rows,cols=linear_sum_assignment(-f);matched=f[rows,cols]
 ru=float(np.sum(matched>.95)/(.5*(len(trains[0])+len(trains[1]))));rf=float(matched.mean());rs=2*count(pairs[0][0],pairs[1][0])/(len(pairs[0][0])+len(pairs[1][0]))
 result={'R_units':ru,'R_F1':rf,'R_spikes':rs,'reproducibility_score':.4*ru+.4*rf+.2*rs}
 for k,v in result.items(): assert np.isclose(v,d['repeatability'][k],rtol=0,atol=2e-7),(k,v,d['repeatability'][k])
 result.update(verified=True,method='Independent sparse maximum bipartite spike matching for every unit pair and all spikes; optimal F1 unit assignment',identical_parameters=True,identical_input_mapping=True,tolerance_samples=1)
 Path(output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
 return result
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description='Independently verify weighted C14 repeatability for a separate experimental pair')
 parser.add_argument('folder', type=Path);parser.add_argument('output', type=Path)
 args=parser.parse_args();verify(args.folder,args.output)
