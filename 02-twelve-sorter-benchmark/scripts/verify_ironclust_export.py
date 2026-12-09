"""Verify normalized events directly against the final IronClust MDA matrix."""
import argparse, json, struct
from pathlib import Path
import numpy as np
from evaluate_spike_sorting import sha256

def read_matrix(path):
    # Independent minimal MDA reader (do not use the exporter's SI reader).
    types={-3:'<f4',-4:'<i2',-5:'<i4',-6:'<u2',-7:'<f8',-8:'<u4'}
    with path.open('rb') as f:
        code,itemsize,ndims=struct.unpack('<iii',f.read(12))
        assert code in types
        wide=ndims<0;ndims=abs(ndims)
        assert ndims==2
        shape=struct.unpack('<'+('q' if wide else 'i')*ndims,f.read((8 if wide else 4)*ndims))
        dtype=np.dtype(types[code]);assert dtype.itemsize==itemsize
        a=np.fromfile(f,dtype=dtype)
        assert a.size==np.prod(shape)
        return a.reshape(shape,order='F')

def verify(folder):
    proofs=[]
    for i in (1,2):
        run=folder/f'run-{i}';source=run/'sorter/sorter_output/tmp/firings.mda'
        m=read_matrix(source);assert m.shape[0]==3
        policy=json.loads((run/'export_policy.json').read_text())
        assert policy['sample_index_offset']==-1 and policy['exclude_labels_le']==0
        assert policy['source_sha256']==sha256(source)
        mapping=json.loads((run/'unit_id_mapping.json').read_text())
        assert {int(v) for v in mapping.values()}==set(m[2,m[2]>0].astype(int).tolist())
        times,labels=[],[]
        for normal,original in mapping.items():
            t=np.sort(m[1,m[2]==int(original)]).astype(np.int64)-1
            times.append(t);labels.append(np.full(len(t),int(normal),dtype=np.int64))
        times=np.concatenate(times);labels=np.concatenate(labels);order=np.argsort(times,kind='stable')
        assert np.array_equal(times[order],np.load(run/'spike_times.npy'))
        assert np.array_equal(labels[order],np.load(run/'spike_clusters.npy'))
        proofs.append({'run':i,'verified':True,'mda_sha256':sha256(source),'sample_offset':-1,'units':len(mapping)})
    (folder/'export_verification.json').write_text(json.dumps(proofs,indent=2)+'\n')
    print(json.dumps(proofs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);verify(p.parse_args().folder)
