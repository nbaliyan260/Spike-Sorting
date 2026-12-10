"""Read-only hashes of stage inputs/outputs; no random draws or numerical edits."""
import functools, hashlib, importlib, json
from pathlib import Path
import numpy as np

def install(folder):
    dest=Path(folder)/'stage_audit.jsonl'
    def describe(x):
        if isinstance(x,np.ndarray):
            return {'shape':list(x.shape),'dtype':str(x.dtype),'sha256':hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()}
        if isinstance(x,(list,tuple)):return [describe(y) for y in x]
        if isinstance(x,dict):return {str(k):describe(v) for k,v in x.items()}
        if isinstance(x,(str,int,float,bool)) or x is None:return x
        if hasattr(x,'components_'):return {'components':describe(x.components_)}
        if hasattr(x,'templates_array'):return {'templates':describe(x.templates_array)}
        return {'type':type(x).__name__}
    def hook(module,name):
        mod=importlib.import_module(module);original=getattr(mod,name)
        @functools.wraps(original)
        def wrapped(*args,**kwargs):
            before={'stage':module+'.'+name,'args':describe(args),'kwargs':describe(kwargs)}
            result=original(*args,**kwargs)
            before['result']=describe(result)
            with dest.open('a') as f:f.write(json.dumps(before)+'\n')
            return result
        setattr(mod,name,wrapped)
    for module,name in [
        ('spikeinterface.sorters.internal.spyking_circus2','get_noise_levels'),
        ('spikeinterface.sortingcomponents.peak_detection','detect_peaks'),
        ('spikeinterface.sortingcomponents.peak_selection','select_peaks'),
        ('spikeinterface.sortingcomponents.tools','get_prototype_and_waveforms_from_peaks'),
        ('spikeinterface.sortingcomponents.clustering.iterative_hdbscan','extract_peaks_svd'),
        ('spikeinterface.sortingcomponents.clustering.iterative_hdbscan','split_clusters'),
        ('spikeinterface.sortingcomponents.clustering','find_clusters_from_peaks'),
        ('spikeinterface.sortingcomponents.matching','find_spikes_from_templates'),
    ]:hook(module,name)
