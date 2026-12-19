import numpy as np
from scipy.spatial.distance import cdist

def adaptive_graph(X,k=10,metric='euclidean',eps=1e-12):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not np.isfinite(X).all() or not 1<=k<len(X) or eps<=0:
        raise ValueError('Invalid data or graph parameters')
    D=cdist(X,X,metric=metric)
    if not np.isfinite(D).all() or np.any(D<0) or not np.allclose(D,D.T):
        raise ValueError('Distance must be finite, symmetric and nonnegative')
    np.fill_diagonal(D,np.inf)
    idx=np.argsort(D,axis=1)[:,:k]
    sigma=np.maximum(np.take_along_axis(D,idx,axis=1)[:,-1],eps)
    W=np.exp(-D**2/(2*sigma[:,None]*sigma[None,:]))
    mask=np.zeros_like(W,dtype=bool); np.put_along_axis(mask,idx,True,axis=1)
    W*=mask|mask.T
    return (W+W.T)/2
