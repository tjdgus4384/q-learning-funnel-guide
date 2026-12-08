"""Actor-critic q-learning (Jia-Zhou, case with known normaliser) for the exploratory funnel-guide problem.

The agent does not know sigma. It observes states, its own actions, rewards r = -c|a| and the terminal reward h(X_T).
Parameterisation (both linear in their parameters, bilinear hat functions on a (u, x) grid, u = sqrt((T-t)/T)):
    critic  J^theta(t,x) = sum_k theta_k phi_k(t,x)   for t < T,   J^theta(T,x) = h(x)
    q       q^psi(t,x,a) = a p_psi(t,x) - c|a| - gamma log Z(p_psi(t,x)),   p_psi = sum_k psi_k phi_k
so that int_A exp(q^psi/gamma) da = 1 for every psi and pi^psi = exp(q^psi/gamma) is the Gibbs policy with slope p_psi.
Updates (course algorithm), with
    delta_i = J^theta(t_{i+1}, x_{i+1}) - J^theta(t_i, x_i) + r_i dt_i - q^psi(t_i, x_i, a_i) dt_i,
    theta <- theta + alpha_theta * sum_i grad_theta J^theta(t_i, x_i) delta_i
    psi   <- psi   + alpha_psi   * sum_i grad_psi q^psi(t_i, x_i, a_i) delta_i,   grad_psi q = (a - m(p_psi)) phi.
A batch of episodes is used per update and each coordinate is divided by its accumulated weight
(sum of phi for theta, sum of (a - m)^2 phi dt for psi), i.e. a diagonal step-size normalisation.
Run: python rl.py SEED ITERS BATCH OUT.npz
"""
import sys
import time
import json
from dataclasses import replace, asdict
import numpy as np
import explore as E

NU, NX, XL = 21, 81, 8.0
K = 100                                           # time steps per episode


def time_grid(prm):
    i = np.arange(K + 1)
    t = prm.T * (1 - (1 - i / K) ** 2)            # u = sqrt((T - t)/T) = 1 - i/K is uniform
    return t, 1 - i / K


def locate(u, x):
    gu = u * (NU - 1); ku = np.minimum(np.floor(gu).astype(int), NU - 2); fu = gu - ku
    gx = np.clip((x + XL) / (2 * XL) * (NX - 1), 0, NX - 1)
    jx = np.minimum(np.floor(gx).astype(int), NX - 2); fx = gx - jx
    idx = np.stack([ku * NX + jx, ku * NX + jx + 1, (ku + 1) * NX + jx, (ku + 1) * NX + jx + 1])
    wts = np.stack([(1 - fu) * (1 - fx), (1 - fu) * fx, fu * (1 - fx), fu * fx])
    return idx, wts


def ev(par, loc):
    idx, wts = loc
    return (par[idx] * wts).sum(0)


def h(prm, x):
    return (np.abs(x) <= prm.w).astype(float)


def run_batch(prm, theta, psi, M, rng):
    t, u = time_grid(prm)
    n = theta.size
    gth = np.zeros(n); cth = np.zeros(n); gps = np.zeros(n); cps = np.zeros(n)
    X = rng.uniform(-prm.ell, prm.ell, M)
    loc = locate(np.full(M, u[0]), X)
    Jc = ev(theta, loc)
    tot_r = np.zeros(M); tot_push = np.zeros(M)
    for i in range(K):
        dt = t[i + 1] - t[i]
        p = ev(psi, loc)
        st = E.gibbs(p, prm)
        a = E.sample(p, prm, rng)
        q = a * p - prm.c * np.abs(a) - st['G']
        r = -prm.c * np.abs(a)
        Xn = X + (a + prm.d0) * dt + prm.sigma * np.sqrt(dt) * rng.standard_normal(M)   # environment (sigma, d0 unknown to agent)
        if i + 1 < K:
            locn = locate(np.full(M, u[i + 1]), Xn); Jn = ev(theta, locn)
        else:
            locn = None; Jn = h(prm, Xn)
        delta = Jn - Jc + r * dt - q * dt
        idx, wts = loc
        gth += np.bincount(idx.ravel(), (wts * delta).ravel(), n)
        cth += np.bincount(idx.ravel(), wts.ravel(), n)
        da = a - st['m']
        gps += np.bincount(idx.ravel(), (wts * da * delta).ravel(), n)
        cps += np.bincount(idx.ravel(), (wts * da * da * dt).ravel(), n)
        tot_r += r * dt; tot_push += np.abs(a) * dt
        X, loc, Jc = Xn, locn, Jn
    return gth, cth, gps, cps, dict(success=float(np.mean(np.abs(X) <= prm.w)), push=float(tot_push.mean()))


def to_pde_grid(prm, psi):
    """Slope field p_psi on the PDE grid (s_n, x) used by explore.evaluate."""
    x, s = E.grids(prm)
    Pf = np.empty((len(s), len(x)))
    for n in range(len(s)):
        u = np.sqrt(max(prm.T - s[n], 0.0) / prm.T)
        Pf[n] = ev(psi, locate(np.full(len(x), u), x))
    return Pf


def critic_on_grid(prm, theta, s_query):
    x, _ = E.grids(prm)
    return x, np.array([ev(theta, locate(np.full(len(x), np.sqrt((prm.T - sq) / prm.T)), x)) for sq in s_query])


def train(prm, seed, iters, M, a_th=0.5, a_ps=0.2, eval_every=25, eval_prm=None, log=True, plain=False, init=None):
    rng = np.random.default_rng(seed)
    theta = np.zeros(NU * NX) if init is None else init[0].copy()
    psi = np.zeros(NU * NX) if init is None else init[1].copy()
    hist = []
    t0 = time.time()
    for j in range(1, iters + 1):
        lr = 1.0 / (1 + j / 200)                   # l(j): decreasing schedule
        gth, cth, gps, cps, roll = run_batch(prm, theta, psi, M, rng)
        if plain:                                  # course update: average over the batch, no per-coordinate scaling
            theta += lr * a_th * gth / M
            psi += lr * a_ps * gps / M
        else:
            theta += lr * a_th * gth / (cth + 1.0)
            psi += lr * a_ps * gps / (cps + 1e-3)
        if eval_prm is not None and (j % eval_every == 0 or j == 1):
            r = E.evaluate(eval_prm, to_pde_grid(eval_prm, psi))
            hist.append(dict(it=j, **r, rollout_success=roll['success'], rollout_push=roll['push']))
            if log:
                print(j, round(time.time() - t0, 1), {k: round(v, 4) for k, v in hist[-1].items()}, flush=True)
    return theta, psi, hist


if __name__ == '__main__':
    seed, iters, M, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    a_th = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
    a_ps = float(sys.argv[6]) if len(sys.argv) > 6 else 0.2
    gamma = float(sys.argv[7]) if len(sys.argv) > 7 else 0.1
    d0 = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    plain = len(sys.argv) > 9 and sys.argv[9] == 'plain'
    prm = replace(E.P(), gamma=gamma, d0=d0)
    ev_prm = replace(prm, nx=801, nt=1200)
    theta, psi, hist = train(prm, seed, iters, M, a_th=a_th, a_ps=a_ps, eval_every=50, eval_prm=ev_prm, plain=plain)
    np.savez_compressed(out, theta=theta, psi=psi)
    json.dump(dict(params=asdict(prm), seed=seed, iters=iters, batch=M, a_th=a_th, a_ps=a_ps, plain=plain, hist=hist), open(out.replace('.npz', '.json'), 'w'))
    print('done')
