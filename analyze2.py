"""Second analysis: learned funnels, unknown belt bias, course (plain) update, constrained problem.
Run: python analyze2.py RUNDIR FIGDIR   (writes summary2.json and figures)"""
import sys
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import explore as E
import rl

RUN, FIG = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight'})
G0 = 1e-3
base = replace(E.P(), nx=801, nt=1200)
x, s = E.grids(base)


def load(name):
    z = np.load(RUN / f'{name}.npz'); return z['theta'], z['psi']


def boundary(P, c):
    """Inner edges of the no-push band of the deployed policy (push where |p| > c): upper and lower curves."""
    up = np.full(len(s), np.nan); lo = np.full(len(s), np.nan)
    for n in range(len(s)):
        push = np.abs(P[n]) > c
        i0 = int(np.argmin(np.abs(x)))
        r = np.flatnonzero(push[i0:]); l = np.flatnonzero(push[:i0 + 1][::-1])
        if len(r): up[n] = x[i0 + r[0]]
        if len(l): lo[n] = x[i0 - l[0]]
    return up, lo


out = {}
# ---------- unknown belt bias ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
_, _, _, Pnom = E.solve_explore(replace(base, gamma=G0))
for k, d0 in enumerate((0.0, 3.0)):
    env = replace(base, d0=d0)
    _, _, _, Ptrue = E.solve_explore(replace(env, gamma=G0))
    names = ['main_g0.1_s0', 'main_g0.1_s1', 'main_g0.1_s2'] if d0 == 0 else [f'drift_d{int(d0)}']
    up, lo = boundary(Ptrue, env.c); ax[k].plot(s, up, 'k', lw=1.6, label='HJB, true model'); ax[k].plot(s, lo, 'k', lw=1.6)
    if d0 > 0:
        up, lo = boundary(Pnom, env.c); ax[k].plot(s, up, c='0.5', ls='--', lw=1.2, label='HJB, model without bias'); ax[k].plot(s, lo, c='0.5', ls='--', lw=1.2)
    for j, nm in enumerate(names):
        _, psi = load(nm)
        Pl = rl.to_pde_grid(env, psi)
        up, lo = boundary(Pl, env.c)
        ax[k].plot(s, up, c=f'C{j + 3}', lw=1, label='learned' if j == 0 else None); ax[k].plot(s, lo, c=f'C{j + 3}', lw=1)
    ax[k].plot([1, 1], [-env.w, env.w], c='g', lw=4)
    ax[k].set_ylim(-6, 6); ax[k].set_xlabel('position along the guide, s [s]')
    ax[k].set_title('no belt bias' if d0 == 0 else f'unknown belt bias $d_0$ = {d0:g} mm/s', fontsize=9)
    ax[k].legend(fontsize=7, loc='lower left')
ax[0].set_ylabel('rail position x [mm]')
fig.tight_layout(); fig.savefig(FIG / 'funnels.pdf'); plt.close(fig)

drift = {}
for d0 in (2.0, 3.0):
    env = replace(base, d0=d0)
    _, _, _, Pt = E.solve_explore(replace(env, gamma=G0))
    _, _, Jx, Px = E.solve_explore(env)                    # exploratory optimum in the true environment
    _, psi = load(f'drift_d{int(d0)}')
    Pl = rl.to_pde_grid(env, psi)
    drift[d0] = dict(nominal=E.evaluate(replace(env, gamma=G0), Pnom), true_opt=E.evaluate(replace(env, gamma=G0), Pt),
                     learned=E.evaluate(replace(env, gamma=G0), Pl),
                     learned_explore=E.evaluate(env, Pl), explore_opt=E.evaluate(env, Px))
out['drift'] = drift

# ---------- course (plain) update ----------
plain = {}
for f in sorted(RUN.glob('plain_*.json')):
    d = json.load(open(f)); plain[f.stem] = dict(a_th=d['a_th'], a_ps=d['a_ps'], hist=[(h['it'], h['value']) for h in d['hist']])
ref = json.load(open(RUN / 'lr_0.5_0.2.json'))
out['plain'] = plain
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot([h['it'] for h in ref['hist']], [h['value'] for h in ref['hist']], 'k', label='with per-coordinate scaling (0.5, 0.2)')
for k, (nm, v) in enumerate(plain.items()):
    ax.plot([a for a, b in v['hist']], [b for a, b in v['hist']], c=f'C{k}', label=f"course update ({v['a_th']:g}, {v['a_ps']:g})")
ax.axhline(0.7462, c='k', ls='--', lw=.8)
ax.set_xlabel('iteration'); ax.set_ylabel('exploratory value'); ax.legend(fontsize=6, loc='lower right')
fig.tight_layout(); fig.savefig(FIG / 'plain.pdf'); plt.close(fig)

# ---------- constrained ----------
cf = RUN / 'constrained_eps1.json'
if cf.exists():
    out['constrained'] = json.load(open(cf))
    L = out['constrained']['log']
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.6))
    k = [l['step'] for l in L]
    ax[0].plot(k, [l['c'] for l in L], 'o-'); ax[0].axhline(0.159, c='k', ls='--', lw=.8); ax[0].set_ylabel('multiplier c')
    ax[1].plot(k, [100 * l['reject_sim'] for l in L], 'o-', label='simulated'); ax[1].plot(k, [100 * l['reject_pde'] for l in L], 's--', label='Feynman-Kac')
    ax[1].axhline(1, c='k', ls='--', lw=.8); ax[1].set_ylabel('reject [%]'); ax[1].set_yscale('log'); ax[1].legend(fontsize=7)
    ax[2].plot(k, [l['push_pde'] for l in L], 'o-'); ax[2].axhline(2.412, c='k', ls='--', lw=.8); ax[2].set_ylabel('expected push [mm]')
    for q in ax: q.set_xlabel('outer step')
    fig.tight_layout(); fig.savefig(FIG / 'constrained.pdf'); plt.close(fig)

json.dump(out, open(RUN / 'summary2.json', 'w'), indent=1, default=float)
print(json.dumps(out['drift'], indent=0, default=lambda o: round(o, 4))[:1500])
print('figures written')
