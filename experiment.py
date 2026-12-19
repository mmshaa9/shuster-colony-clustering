import numpy as np
from scc.energy import Energy
from scc.dynamics import evolve
# Two disconnected cliques of unequal degree, 8 and 4 nodes.
W=np.zeros((12,12)); W[:8,:8]=1-np.eye(8); W[8:,8:]=1-np.eye(4)
print('mu,mean_large,mean_small,energy')
for mu in [0,1,2,3,4,5,7]:
 e=Energy(W,mu=mu); a=evolve(e,np.full(12,.5),steps=1500,eta=.02,T0=.3,alpha=.99,stochastic=False); s=a['states'][-1]; print(f'{mu},{s[:8].mean():.6f},{s[8:].mean():.6f},{a["energy"][-1]:.6f}')
