import numpy as np

def evolve(energy, initial, *, steps=500, eta=.02, T0=.3, alpha=.99, delta=1e-6, seed=42, stochastic=True):
    if not isinstance(steps,int) or steps<1 or not np.isfinite([eta,T0,alpha,delta]).all() or not (eta>0 and T0>=0 and 0<alpha<=1 and 0<delta<.5):
        raise ValueError('Invalid integration parameters')
    s=np.clip(energy._check(initial,T0),delta,1-delta)
    rng=np.random.default_rng(seed); states=[s.copy()]; temperatures=[T0]; values=[energy.value(s,T0)]
    for t in range(steps):
        T=T0*alpha**t
        noise=np.sqrt(2*eta*T)*rng.standard_normal(s.size) if stochastic else 0.
        g=energy.gradient(s,T)
        candidate=np.clip(s-eta*g+noise,delta,1-delta)
        if not stochastic:
            step=eta
            while energy.value(candidate,T)>energy.value(s,T):
                step*=.5
                candidate=np.clip(s-step*g,delta,1-delta)
                if step<1e-16:
                    candidate=s.copy(); break
        s=candidate
        next_T=T0*alpha**(t+1)
        states.append(s.copy()); temperatures.append(next_T); values.append(energy.value(s,next_T))
    return dict(states=np.array(states), temperatures=np.array(temperatures), energy=np.array(values))
