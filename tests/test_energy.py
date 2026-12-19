import numpy as np
import pytest
from scc.energy import Energy
from scc.geometry import adaptive_graph
from scc.dynamics import evolve

@pytest.mark.parametrize('T',[0.,.1,1.])
def test_derivatives(T):
    rng=np.random.default_rng(42); W=adaptive_graph(rng.normal(size=(12,3)),4); e=Energy(W); s=rng.uniform(.2,.8,12); h=1e-5; I=np.eye(12)
    g=np.array([(e.value(s+h*v,T)-e.value(s-h*v,T))/(2*h) for v in I])
    H=np.column_stack([(e.gradient(s+h*v,T)-e.gradient(s-h*v,T))/(2*h) for v in I])
    np.testing.assert_allclose(g,e.gradient(s,T),atol=1e-8)
    np.testing.assert_allclose(H,e.hessian(s,T),atol=1e-8)

def test_global_minimum():
    W=np.ones((5,5))-np.eye(5); e=Energy(W,mu=0); rng=np.random.default_rng(2)
    assert all(e.value(s)>=e.value(np.ones(5)) for s in rng.random((100,5)))

def test_crossing():
    W=np.ones((5,5))-np.eye(5); e=Energy(W,mu=2)
    assert e.mu_cross==2 and e.value(np.ones(5))==e.value(np.zeros(5))

def test_convexity():
    e=Energy(np.ones((5,5))-np.eye(5)); assert np.linalg.eigvalsh(e.hessian(np.full(5,.5),e.convexity_bound+.01)).min()>0

def test_graph():
    W=adaptive_graph([[0],[1],[10]],1); assert W[0,1]>0 and W[0,2]==0; np.testing.assert_allclose(W,W.T); assert not W.diagonal().any()

def test_dynamics():
    e=Energy(np.ones((5,5))-np.eye(5)); a=evolve(e,np.full(5,.5)); b=evolve(e,np.full(5,.5)); np.testing.assert_array_equal(a['states'],b['states']); assert np.all((a['states']>0)&(a['states']<1))

def test_descent():
    e=Energy(np.ones((5,5))-np.eye(5)); a=evolve(e,np.linspace(.2,.8,5),T0=.5,alpha=1,eta=.005,stochastic=False); assert np.max(np.diff(a['energy']))<1e-10

def test_invalid():
    with pytest.raises(ValueError): Energy([[0,1],[0,0]])
    with pytest.raises(ValueError): Energy([[0,1],[1,0]]).gradient([0,1],1)
