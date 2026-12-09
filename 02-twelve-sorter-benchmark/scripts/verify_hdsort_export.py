"""Independently read original MATLAB result units and verify normalized exports."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import h5py
from scipy.io import loadmat

def read_units(path):
    if h5py.is_hdf5(path):
        with h5py.File(path,'r') as f:
            def deref(ds):
                value=ds[()]
                if h5py.check_dtype(ref=ds.dtype):
                    return [f[x][()] for x in value.ravel()]
                return value
            u=f['Units'];units=[]
            if isinstance(u,h5py.Group):
                a=deref(u['ID']);b=deref(u['spikeTrain'])
                if not isinstance(a,list): a=[a];b=[b]
                units=[(int(np.asarray(x).item()),np.asarray(y).ravel()) for x,y in zip(a,b)]
            else:
                for ref in u[()].ravel():
                    group=f[ref];units.append((int(np.asarray(deref(group['ID'])).item()),np.asarray(deref(group['spikeTrain'])).ravel()))
            start=int(np.asarray(f['sortingInfo/startTimes'][()]).ravel()[0])
            sr=float(np.asarray(f['samplingRate'][()]).item())
    else:
        d=loadmat(path,squeeze_me=True,struct_as_record=False)
        units=[(int(u.ID),np.asarray(u.spikeTrain).reshape(-1)) for u in np.atleast_1d(d['Units'])]
        start=int(np.asarray(d['sortingInfo'].startTimes).ravel()[0]);sr=float(d['samplingRate'])
    assert sr==30000 and start==0
    return units

def verify(folder):
    proofs=[]
    for i in (1,2):
        p=folder/f'run-{i}';policy=json.loads((p/'export_policy.json').read_text());src=p/policy['source']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==policy['source_sha256']
        units=read_units(src);mapping=json.loads((p/'unit_id_mapping.json').read_text())
        times=np.load(p/'spike_times.npy');labels=np.load(p/'spike_clusters.npy')
        expected={str(uid):st for uid,st in units if uid%1000!=0 and len(st)}
        assert set(mapping.values())==set(expected)
        assert len(times)==sum(len(x) for x in expected.values())
        for norm,uid in mapping.items():
            st=expected[uid];assert np.isfinite(st).all() and np.all(st==np.rint(st))
            assert np.array_equal(times[labels==int(norm)],np.sort(st))
        assert json.loads((p/'input_verification.json').read_text())['all_samples_verified']
        proofs.append(dict(run=i,verified=True,units=len(expected),spikes=len(times)))
    (folder/'export_verification.json').write_text(json.dumps(dict(verified=True,runs=proofs,method='Independent MAT reading; recorded zero-based frame clock and explicit upstream noise filtering'),indent=2)+'\n')
    print(proofs)
if __name__=='__main__': verify(Path(sys.argv[1]))
