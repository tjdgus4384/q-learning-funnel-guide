"""Quick checks (coarse grid, seconds).
1. Gibbs closed forms against brute-force quadrature, and the sampler against its mean.
2. Exploratory HJB value equals the Feynman-Kac value of its own Gibbs policy.
3. As gamma -> 0 the exploratory value approaches the classical (midterm) value."""
import time
from dataclasses import replace
import numpy as np
import explore as E

t0 = time.time()
prm = replace(E.P(), nx=801, nt=1200)
a = np.linspace(-prm.abar, prm.abar, 400001)
err = 0
for p in (-50.0, -1.0, -0.16, 0.0, 0.1, 0.16, 0.5, 3.0, 40.0):
    st = E.gibbs(np.array([p]), prm)
    e = (a * p - prm.c * np.abs(a)) / prm.gamma
    wts = np.exp(e - e.max()); Z = np.trapezoid(wts, a)
    G = prm.gamma * (np.log(Z) + e.max()); m = np.trapezoid(a * wts, a) / Z; am = np.trapezoid(np.abs(a) * wts, a) / Z
    err = max(err, abs(G - st['G'][0]), abs(m - st['m'][0]), abs(am - st['absmean'][0]))
rng = np.random.default_rng(0)
smp = E.sample(np.full(400000, 0.3), prm, rng)
print('1. closed forms max err', err, '| sampler mean', smp.mean(), 'vs', E.gibbs(np.array([0.3]), prm)['m'][0])
x, s, J, Pf = E.solve_explore(prm)
r = E.evaluate(prm, Pf)
m = np.abs(x) <= prm.ell
print('2. HJB value', float(J[0][m].mean()), 'vs policy evaluation', r['value'], r)
for g in (0.1, 0.03, 0.01, 0.003):
    q = replace(prm, gamma=g)
    x, s, J, Pf = E.solve_explore(q)
    print(f'3. gamma={g}: value {J[0][m].mean():.5f}', E.evaluate(q, Pf))
print('elapsed', round(time.time() - t0, 1))
