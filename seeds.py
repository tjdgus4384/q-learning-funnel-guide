"""Seed spread for the unknown-bias run (d0 = 3) and the constrained loop.
Run: python seeds.py RUNDIR   (writes seeds.json)"""
import sys
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import explore as E
import rl

RUN = Path(sys.argv[1])
G0 = 1e-3
env = replace(E.P(), nx=801, nt=1200, d0=3.0)
out = dict(drift_d3=[], constrained=[])
for nm in ('drift_d3', 'drift_d3_s1', 'drift_d3_s2'):
    psi = np.load(RUN / f'{nm}.npz')['psi']
    Pl = rl.to_pde_grid(env, psi)
    out['drift_d3'].append(dict(run=nm, greedy=E.evaluate(replace(env, gamma=G0), Pl), explore=E.evaluate(env, Pl)))
for nm in ('constrained_eps1', 'constrained_eps1_s1'):
    out['constrained'].append(dict(run=nm, last=json.load(open(RUN / f'{nm}.json'))['log'][-1]))
json.dump(out, open(RUN / 'seeds.json', 'w'), indent=1)
for r in out['drift_d3']:
    print(r['run'], {k: round(v, 4) for k, v in r['greedy'].items()}, 'explore', round(r['explore']['value'], 4))
for r in out['constrained']:
    print(r['run'], {k: round(v, 4) for k, v in r['last'].items()})
