"""Back to the midterm's constrained problem: reject probability <= eps with the least push.
Outer loop (dual ascent on the multiplier c), inner loop (actor-critic of rl.py at fixed c, warm started).
The reject probability of the deployed policy (gamma -> 0, i.e. push abar when |p_psi| > c, else 0) is estimated
from simulated greedy episodes only, so the loop never uses sigma.
Run: python constrained.py SEED EPS C0 OUTER INNER OUT.json"""
import sys
import json
from dataclasses import replace
import numpy as np
import explore as E
import rl


def greedy_rollout(prm, psi, M, rng):
    t, u = rl.time_grid(prm)
    X = rng.uniform(-prm.ell, prm.ell, M); push = np.zeros(M)
    for i in range(rl.K):
        dt = t[i + 1] - t[i]
        p = rl.ev(psi, rl.locate(np.full(M, u[i]), X))
        a = np.where(np.abs(p) > prm.c, prm.abar * np.sign(p), 0.0)
        X = X + (a + prm.d0) * dt + prm.sigma * np.sqrt(dt) * rng.standard_normal(M)
        push += np.abs(a) * dt
    return float(np.mean(np.abs(X) > prm.w)), float(push.mean())


if __name__ == '__main__':
    seed, eps, c, outer, inner, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    rng = np.random.default_rng(seed + 100)
    theta = psi = None
    log = []
    for k in range(outer):
        prm = replace(E.P(), c=c)
        init = None if theta is None else (theta, psi)
        theta, psi, _ = rl.train(prm, seed + k, inner, 2000, init=init, log=False)
        R, U = greedy_rollout(prm, psi, 40000, rng)
        ev = E.evaluate(replace(prm, gamma=1e-3, nx=801, nt=1200), rl.to_pde_grid(replace(prm, nx=801, nt=1200), psi))
        log.append(dict(step=k, c=c, reject_sim=R, push_sim=U, reject_pde=1 - ev['success'], push_pde=ev['push']))
        print(log[-1], flush=True)
        c = float(np.clip(c * np.exp(-0.5 * (R - eps) / eps), c / 2, c * 2))   # too many rejects -> cheaper push
    np.savez_compressed(out.replace('.json', '.npz'), theta=theta, psi=psi)
    json.dump(dict(eps=eps, log=log), open(out, 'w'), indent=1)
    print('done')
