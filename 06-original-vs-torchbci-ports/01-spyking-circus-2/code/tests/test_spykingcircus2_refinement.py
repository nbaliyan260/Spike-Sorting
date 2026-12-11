import numpy as np

from torchbci.spykingcircus2.refinement import weak_fit_rows, majority_supported_removals


def test_majority_protects_ties_and_remove_only_within_supported_units():
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1])
    # Remove 1/4 in group 0; leave groups with 2/4 and 2/3 protected.
    rows = np.array([0, 1, 2, 4, 5])
    assert majority_supported_removals(labels, rows, 3).tolist() == [True,False,False,False,False]


def test_weak_fit_rows_matches_by_unit_identity_and_protects_clean_trains():
    n = 240
    dirty = np.arange(n)*30
    clean = np.arange(n)*100
    times = np.r_[dirty,clean]
    index = np.repeat([0,1],n)
    order=np.argsort(times,kind='stable')
    vec=np.zeros(2*n,dtype=[('sample_index','i8'),('unit_index','i8'),('segment_index','i8')])
    vec['sample_index'],vec['unit_index']=times[order],index[order]
    fits=np.zeros(2*n,dtype=[('sample_index','i8'),('cluster_index','i8'),('amplitude','f8'),('segment_index','i8')])
    fits['sample_index']=vec['sample_index']
    fits['cluster_index']=1-vec['unit_index']
    fits['amplitude']=np.where(vec['sample_index']%90==0,.85,1.25)
    rejected,amps,eligible=weak_fit_rows(vec,np.array([20,10]),fits,np.array([10,20]),30000.)
    assert eligible.tolist()==[20]
    assert np.all(amps==.85) and rejected.sum()==80 and not np.any(rejected[vec['unit_index']==1])
    # An unmatched merged ID must retain all events despite identical times.
    rejected,_,_=weak_fit_rows(vec,np.array([30,10]),fits,np.array([10,20]),30000.)
    assert not np.any(rejected)
