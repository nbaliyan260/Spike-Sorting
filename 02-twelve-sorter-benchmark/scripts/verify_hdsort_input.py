"""Verify converted HDF5 signals and channel geometry against untouched C14."""
import json
from pathlib import Path
import numpy as np
import h5py
from scipy.io import loadmat

def verify_input(folder,spec,window,raw):
    root=Path(__file__).resolve().parents[1]
    m=loadmat(root/spec['probe_file']);connected=m['connected'].ravel().astype(bool)
    ids=m['chanMap0ind'].ravel()[connected].astype(int)
    xy=np.column_stack((m['xcoords'].ravel(),m['ycoords'].ravel()))[connected]
    n=window['n_samples_per_channel'];source=np.memmap(raw,dtype=spec['data_dtype'],mode='r',shape=(n,spec['n_channels']))
    with h5py.File(folder/'sorter/sorter_output/recording.h5','r') as f:
        assert float(f['ephys/frame_rate'][()])==30000
        a=f['ephys/signal'];assert a.shape==(374,n)
        mapping=f['ephys/mapping'][()]
        assert np.array_equal(mapping['electrode'],ids)
        assert np.array_equal(mapping['channel'],np.arange(374))
        assert np.array_equal(np.column_stack((mapping['x'],mapping['y'])),xy)
        for k in range(0,n,30000):
            stop=min(k+30000,n)
            assert np.array_equal(a[:,k:stop].T,source[k:stop,ids])
            assert np.array_equal(f['ephys/frame_numbers'][k:stop],np.arange(k,stop))
    result=dict(verified=True,all_samples_verified=True,frames=n,channels=374,sampling_rate=30000,clock='zero-based input frame_numbers')
    (folder/'input_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
