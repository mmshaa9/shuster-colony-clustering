# SCC V8 Energy Model — research prototype
Python 3.10+; install dependencies with `python -m pip install -r requirements.txt`.
Run `python -m pytest -q` and `python experiment.py` from this directory.
Implements the candidate energy, gradient, Hessian, adaptive symmetric union-kNN graph, projected stochastic Euler updates and deterministic backtracking. Backtracking compares energies at the same temperature; cooling and stochastic trajectories need not decrease energy. Dense matrices require quadratic memory. The example uses two disconnected cliques and is a diagnostic, not a clustering benchmark. No membrane, cluster extraction or consensus is implemented yet. Default parameters are illustrative, not tuned.
