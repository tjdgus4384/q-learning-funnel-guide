"""Exploratory (entropy-regularised) version of the funnel-guide problem.

Classical problem (midterm, Lagrangian form):
    dX_s = (a_s + d0) ds + sigma dW_s (d0 = 0 in the midterm),  a_s in A = [-abar, abar],  r(a) = -c|a|,  h(x) = 1{|x| <= w},  beta = 0.
Hamiltonian H(t,x,a,p,xi) = a p + sigma^2/2 xi - c|a|.

Every stochastic policy used here is a Gibbs density on A indexed by one number p (a "slope"):
    pi_p(a) = exp((a p - c|a|)/gamma) / Z(p),   Z(p) = int_A exp((a p - c|a|)/gamma) da.
The optimal exploratory policy has this form with p = d_x J*(t,x).
For pi_p:  mean m(p) = dG/dp,  G(p) = gamma log Z(p),
           running exploratory reward  R(p) = int (r - gamma log pi_p) pi_p da = G(p) - m(p) p.
Exploratory HJB:  J_t + sigma^2/2 J_xx + G(J_x) = 0,  J(T,x) = h(x).
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class P:
    T: float = 1.0
    ell: float = 5.0      # entry offsets uniform on [-ell, ell]
    w: float = 0.5        # exit tolerance
    sigma: float = 1.0
    abar: float = 10.0
    c: float = 0.16       # cost per mm of push (multiplier); about eps = 1% for sigma = 1 in the midterm
    gamma: float = 0.1    # exploration temperature
    d0: float = 0.0       # extra constant drift of the environment (belt bias); never used by the learner
    L: float = 10.0
    nx: int = 1001
    nt: int = 2000


# ---------- one-sided exponential integrals on [0, abar], stable for any rate ----------
def _logE1(z):
    """log of (e^z - 1)/z, z real (value 1 at z = 0)."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-6
    pos = (z >= 1e-6)
    neg = (z <= -1e-6)
    out[small] = z[small] / 2
    zp = z[pos]; out[pos] = zp + np.log(-np.expm1(-zp)) - np.log(zp)
    zn = z[neg]; out[neg] = np.log(-np.expm1(zn)) - np.log(-zn)
    return out


def _logF(z):
    """log of (e^z (z-1) + 1)/z^2 = int_0^1 u e^{z u} du (value 1/2 at z = 0)."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-4
    pos = z >= 1e-4
    neg = z <= -1e-4
    zs = z[small]; out[small] = np.log(0.5 + zs / 3 + zs ** 2 / 8)
    zp = z[pos]; out[pos] = zp + np.log(zp - 1 + np.exp(-zp)) - 2 * np.log(zp)
    zn = z[neg]; out[neg] = np.log1p(np.exp(zn) * (zn - 1)) - 2 * np.log(-zn)
    return out


def gibbs(p, prm):
    """For slope p (array): G = gamma log Z, mean m, E|a|, and pieces needed for sampling."""
    g, A, c = prm.gamma, prm.abar, prm.c
    z1 = (p - c) * A / g            # positive side: exp(k1 a), a in [0, A]
    z2 = -(p + c) * A / g           # negative side: a = -u, exp(-(p+c) u / g) = exp(z2 u / A)
    lZ1 = np.log(A) + _logE1(z1)
    lZ2 = np.log(A) + _logE1(z2)
    lZ = np.logaddexp(lZ1, lZ2)
    w1 = np.exp(lZ1 - lZ)           # probability of a >= 0
    M1 = np.exp(2 * np.log(A) + _logF(z1) - lZ)     # int_0^A a e^{..} / Z
    M2 = np.exp(2 * np.log(A) + _logF(z2) - lZ)     # int_0^A u e^{..} / Z   (u = -a)
    return dict(G=g * lZ, m=M1 - M2, absmean=M1 + M2, w_pos=w1, z1=z1, z2=z2)


def sample(p, prm, rng):
    """Draw a ~ pi_p for each entry of p (inverse cdf on the chosen side)."""
    st = gibbs(p, prm)
    A = prm.abar
    side = rng.random(p.shape) < st['w_pos']
    u = rng.random(p.shape)
    z = np.where(side, st['z1'], st['z2'])          # density on [0,A] proportional to exp(z s / A)
    # inverse cdf of density e^{z v}/E on v in [0,1]: v = log(1 + u (e^z - 1)) / z
    zz = np.where(np.abs(z) < 1e-8, 1e-8, z)
    v = np.empty_like(zz)
    pos = zz > 0
    v[pos] = 1 + np.log(u[pos] + (1 - u[pos]) * np.exp(-zz[pos])) / zz[pos]
    v[~pos] = np.log1p(u[~pos] * np.expm1(zz[~pos])) / zz[~pos]
    v = np.clip(v, 0.0, 1.0)
    return np.where(side, A * v, -A * v)


# ---------- grids and linear backward step ----------
def grids(prm):
    x = np.linspace(-prm.L, prm.L, prm.nx)
    k = np.arange(prm.nt + 1) / prm.nt
    s = prm.T * (1 - (1 - k) ** 2)
    return x, s


def inside(prm, x):
    dx = x[1] - x[0]
    return np.clip((np.minimum(x + dx / 2, prm.w) - np.maximum(x - dx / 2, -prm.w)) / dx, 0.0, 1.0)


def step(u_next, drift, src, prm, dx, dt):
    """Implicit step for u_t + drift u_x + sigma^2/2 u_xx + src = 0; central differences, reflecting ends."""
    assert np.max(np.abs(drift)) * dx <= prm.sigma ** 2 + 1e-12
    n = len(u_next)
    D = 0.5 * prm.sigma ** 2 / dx ** 2
    up = D + drift / (2 * dx); dn = D - drift / (2 * dx)
    dn[0] = 0.0; up[-1] = 0.0
    ab = np.zeros((3, n))
    ab[0, 1:] = -dt * up[:-1]; ab[1] = 1 + dt * (up + dn); ab[2, :-1] = -dt * dn[1:]
    return solve_banded((1, 1), ab, u_next + dt * src)


def dxc(u, dx):
    d = np.zeros_like(u); d[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
    return d


def solve_explore(prm, iters=30, tol=1e-11):
    """Exploratory HJB by policy iteration at each time step. Returns x, s, J*, slope field p*(s_n, x)."""
    x, s = grids(prm); dx = x[1] - x[0]
    J = np.empty((len(s), len(x))); Pf = np.zeros((len(s), len(x)))
    J[-1] = inside(prm, x)
    p = dxc(J[-1], dx)
    for n in range(len(s) - 1, 0, -1):
        dt = s[n] - s[n - 1]
        for _ in range(iters):
            st = gibbs(p, prm)
            u = step(J[n], st['m'] + prm.d0, st['G'] - st['m'] * p, prm, dx, dt)
            p_new = dxc(u, dx)
            if np.max(np.abs(p_new - p)) < tol:
                p = p_new; break
            p = p_new
        J[n - 1] = u; Pf[n - 1] = p
    Pf[-1] = Pf[-2]
    return x, s, J, Pf


def evaluate(prm, Pf):
    """Feynman-Kac evaluation of the Gibbs policy with slope field Pf(s_n, x):
    exploratory value, success probability, expected push E int |a|, entropy term."""
    x, s = grids(prm); dx = x[1] - x[0]
    V = inside(prm, x); S = inside(prm, x); U = np.zeros(len(x))
    for n in range(len(s) - 1, 0, -1):
        dt = s[n] - s[n - 1]
        st = gibbs(Pf[n - 1], prm)
        V = step(V, st['m'] + prm.d0, st['G'] - st['m'] * Pf[n - 1], prm, dx, dt)
        S = step(S, st['m'] + prm.d0, 0.0, prm, dx, dt)
        U = step(U, st['m'] + prm.d0, st['absmean'], prm, dx, dt)
    m = np.abs(x) <= prm.ell
    return dict(value=float(V[m].mean()), success=float(S[m].mean()), push=float(U[m].mean()),
                entropy_term=float((V - S + prm.c * U)[m].mean()))
