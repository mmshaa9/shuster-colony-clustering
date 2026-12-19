"""SCC V8 candidate energy, equations 34–49 of draft 0.2."""
import numpy as np
from scipy.special import xlogy

class Energy:
    def __init__(self, W, J=1., lam=.2, mu=.5):
        W=np.asarray(W,dtype=float)
        if W.ndim!=2 or W.shape[0]!=W.shape[1] or not len(W):
            raise ValueError('W must be nonempty and square')
        if not np.isfinite(W).all() or np.any(W<0) or not np.allclose(W,W.T) or not np.allclose(W.diagonal(),0):
            raise ValueError('W must be finite, symmetric, nonnegative, zero diagonal')
        if not np.isfinite([J,lam,mu]).all() or min(J,lam,mu)<0:
            raise ValueError('Invalid coefficients')
        self.W=(W+W.T)/2; np.fill_diagonal(self.W,0)
        self.L=np.diag(self.W.sum(1))-self.W
        self.J,self.lam,self.mu=J,lam,mu
    def _check(self,s,T,interior=False):
        s=np.asarray(s,dtype=float)
        if s.shape!=(len(self.W),) or not np.isfinite(s).all() or np.any((s<0)|(s>1)) or not np.isfinite(T) or T<0:
            raise ValueError('Invalid state or temperature')
        if interior and T>0 and np.any((s<=0)|(s>=1)):
            raise ValueError('Positive-temperature derivatives require interior state')
        return s
    def value(self,s,T=0.):
        s=self._check(s,T)
        return float(-self.J/2*s@self.W@s+self.lam*s@self.L@s+T*np.sum(xlogy(s,s)+xlogy(1-s,1-s))+self.mu*s.sum())
    def gradient(self,s,T=0.):
        s=self._check(s,T,True)
        g=-self.J*self.W@s+2*self.lam*self.L@s+self.mu
        return g+T*(np.log(s)-np.log1p(-s)) if T else g
    def hessian(self,s,T=0.):
        s=self._check(s,T,True)
        H=-self.J*self.W+2*self.lam*self.L
        return H+np.diag(T/(s*(1-s))) if T else H
    @property
    def mu_cross(self):
        return self.J*self.W.sum()/(2*len(self.W))
    @property
    def convexity_bound(self):
        return self.J*np.linalg.eigvalsh(self.W)[-1]/4
