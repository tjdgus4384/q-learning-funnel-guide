"""Compare learned parameters with the exploratory HJB solution and the classical (midterm) solution.
Run after the training runs: python analyze.py RUNDIR FIGDIR   (writes summary.json and figures)"""
import sys
import glob
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import explore as E
import rl

RUN, FIG = Path(sys.argv[1]), Path(sys.argv[2]); FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
G0 = 1e-3                                           # "greedy" evaluation: Gibbs policy at almost zero temperature

base = replace(E.P(), nx=801, nt=1200)
runs = {}
for f in sorted(RUN.glob('main_g*_s*.json')):
    d = json.load(open(f)); z = np.load(str(f).replace('.json', '.npz'))
    runs[f.stem] = dict(gamma=d['params']['gamma'], seed=d['seed'], hist=d['hist'], theta=z['theta'], psi=z['psi'])

opt, summary = {}, {}
for g in sorted({r['gamma'] for r in runs.values()}):
    prm = replace(base, gamma=g)
    x, s, J, Pf = E.solve_explore(prm)
    opt[g] = dict(x=x, s=s, J=J, Pf=Pf, eval=E.evaluate(prm, Pf), greedy=E.evaluate(replace(prm, gamma=G0), Pf))
prmc = replace(base, gamma=G0)
x, s, Jc, Pc = E.solve_explore(prmc)
classical = E.evaluate(prmc, Pc)

for name, r in runs.items():
    prm = replace(base, gamma=r['gamma'])
    Pl = rl.to_pde_grid(prm, r['psi'])
    summary[name] = dict(gamma=r['gamma'], seed=r['seed'], learned=E.evaluate(prm, Pl),
                         learned_greedy=E.evaluate(replace(prm, gamma=G0), Pl),
                         optimal=opt[r['gamma']]['eval'], optimal_greedy=opt[r['gamma']]['greedy'])
summary['classical_gamma0'] = classical
json.dump(summary, open(RUN / 'summary.json', 'w'), indent=1)
for k, v in summary.items():
    print(k, json.dumps(v, default=lambda o: round(o, 4))[:400])

# 1. learning curves (gamma = 0.1)
main = [r for r in runs.values() if r['gamma'] == 0.1]
fig, ax = plt.subplots(1, 3, figsize=(11, 2.8))
for r in main:
    it = [h['it'] for h in r['hist']]
    ax[0].plot(it, [h['value'] for h in r['hist']], label=f"seed {r['seed']}")
    ax[1].plot(it, [100 * (1 - h['success']) for h in r['hist']])
    ax[2].plot(it, [h['push'] for h in r['hist']])
o = opt[0.1]['eval']
ax[0].axhline(o['value'], c='k', ls='--', lw=.8, label='exploratory HJB'); ax[0].set_ylabel('exploratory value'); ax[0].legend(fontsize=7)
ax[1].axhline(100 * (1 - o['success']), c='k', ls='--', lw=.8); ax[1].set_ylabel('reject [%]'); ax[1].set_yscale('log')
ax[2].axhline(o['push'], c='k', ls='--', lw=.8); ax[2].set_ylabel('expected push [mm]')
for q in ax: q.set_xlabel('iteration (batch of 2000 episodes)')
fig.tight_layout(); fig.savefig(FIG / 'learning.pdf'); plt.close(fig)

# 2. learned slope and critic against the HJB solution (gamma = 0.1, seed 0)
r0 = [r for r in main if r['seed'] == 0][0]
prm = replace(base, gamma=0.1); O = opt[0.1]
fig, ax = plt.subplots(2, 4, figsize=(12, 5), sharex=True)
m = np.abs(O['x']) <= 6
for k, tq in enumerate((0.0, 0.5, 0.9, 0.98)):
    n = int(np.argmin(abs(O['s'] - tq)))
    _, Jl = rl.critic_on_grid(prm, r0['theta'], [O['s'][n]])
    pl = rl.ev(r0['psi'], rl.locate(np.full(len(O['x']), np.sqrt((prm.T - O['s'][n]) / prm.T)), O['x']))
    ax[0, k].plot(O['x'][m], O['J'][n, m], 'k--', lw=1, label=r'$J^*$'); ax[0, k].plot(O['x'][m], Jl[0][m], c='C0', label=r'$J^\theta$')
    ax[0, k].set_title(f't = {O["s"][n]:.2f}', fontsize=9)
    ax[1, k].plot(O['x'][m], np.clip(O['Pf'][n, m], -3, 3), 'k--', lw=1, label=r'$\partial_x J^*$')
    ax[1, k].plot(O['x'][m], np.clip(pl[m], -3, 3), c='C3', label=r'$p_\psi$')
    ax[1, k].axhline(prm.c, c='0.6', lw=.6, ls=':'); ax[1, k].axhline(-prm.c, c='0.6', lw=.6, ls=':')
    ax[1, k].set_xlabel('x [mm]')
ax[0, 0].set_ylabel('value'); ax[1, 0].set_ylabel('slope (clipped to $\\pm3$)')
ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / 'fields.pdf'); plt.close(fig)

# 3. optimal Gibbs policy densities at a few states, with the learned ones
fig, ax = plt.subplots(1, 3, figsize=(10, 2.6), sharey=False)
a = np.linspace(-prm.abar, prm.abar, 2001)
n = int(np.argmin(abs(O['s'] - 0.5)))
for k, xq in enumerate((0.5, 1.5, 3.0)):
    j = int(np.argmin(abs(O['x'] - xq)))
    for p, sty, lab in ((O['Pf'][n, j], 'k--', 'optimal'),
                        (rl.ev(r0['psi'], rl.locate(np.array([np.sqrt(0.5)]), np.array([xq])))[0], 'C3', 'learned')):
        e = (a * p - prm.c * np.abs(a)) / prm.gamma; dens = np.exp(e - e.max()); dens /= np.trapezoid(dens, a)
        ax[k].plot(a, dens, sty, label=lab)
    ax[k].set_title(f't = 0.5, x = {xq} mm', fontsize=9); ax[k].set_xlabel('push a [mm/s]')
ax[0].set_ylabel(r'$\pi(a\,|\,t,x)$'); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / 'policy.pdf'); plt.close(fig)
print('figures written')
