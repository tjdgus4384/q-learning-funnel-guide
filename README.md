# q-learning for the funnel guide problem

Continuous-time reinforcement learning (entropy-regularised exploratory control and the q-learning / martingale
approach of Jia and Zhou, 2023) applied to the conveyor alignment guide problem of
[stochastic-funnel-guide](https://github.com/tjdgus4384/stochastic-funnel-guide).

## Problem

    dX_s = a_s ds + sigma dW_s,   a_s in A = [-abar, abar],   r(a) = -c|a|,   h(x) = 1{|x| <= w}.

Exploratory value with temperature `gamma`:

    J(t,x;pi) = E[ int_t^T ( -c|a_s| - gamma ln pi(a_s|s,X_s) ) ds + h(X_T) ].

Because `A` is an interval, the exploratory HJB equation has a closed-form Hamiltonian,

    J_t + sigma^2/2 J_xx + gamma ln Z(J_x) = 0,   Z(p) = int_A exp((a p - c|a|)/gamma) da,

and the optimal policy is a two-sided exponential density on `A` with slope `p = J_x`.
The q-function is parameterised as `q(t,x,a) = a p(t,x) - c|a| - gamma ln Z(p(t,x))`, so that
`int_A exp(q/gamma) da = 1` for every parameter, and both the critic `J` and the slope `p` are learned by the
actor-critic algorithm based on the martingale characterisation. The agent never uses `sigma`.

## Files

| file | content |
| --- | --- |
| `explore.py` | closed-form Gibbs policy (normaliser, mean, sampler), exploratory HJB solver, Feynman-Kac evaluation of a policy |
| `rl.py` | simulator and actor-critic q-learning |
| `check.py` | quick checks: closed forms against quadrature, HJB value against evaluation of its own policy, gamma -> 0 limit |
| `analyze.py` | compares learned parameters with the HJB solution and writes figures |
| `constrained.py` | outer dual-ascent loop on `c` that recovers the reject-probability constraint from simulated episodes |
| `analyze2.py` | learned funnels, unknown belt bias, course update without scaling, constrained run |
| `seeds.py` | seed spread for the unknown-bias and constrained runs |

## Usage

```
pip install -r requirements.txt
python check.py                                               # about 15 seconds
mkdir runs
python rl.py 0 3000 2000 runs/main_g0.1_s0.npz 0.5 0.2 0.1    # seed, updates, episodes per update, out, alpha_theta, alpha_psi, gamma
python rl.py 1 3000 2000 runs/main_g0.1_s1.npz 0.5 0.2 0.1
python rl.py 2 3000 2000 runs/main_g0.1_s2.npz 0.5 0.2 0.1
python rl.py 0 3000 2000 runs/main_g0.03_s0.npz 0.5 0.2 0.03
python rl.py 0 3000 2000 runs/main_g0.3_s0.npz 0.5 0.2 0.3
python analyze.py runs figures
# unknown belt bias d0 (last two arguments of rl.py: d0, 'plain' for the course update without scaling)
python rl.py 0 3000 2000 runs/drift_d2.npz 0.5 0.2 0.1 2.0
python rl.py 0 3000 2000 runs/drift_d3.npz 0.5 0.2 0.1 3.0
python rl.py 0 1500 2000 runs/lr_0.5_0.2.npz 0.5 0.2 0.1
python rl.py 0 1500 2000 runs/plain_5_100.npz 5 100 0.1 0.0 plain
# reject probability <= 1 % by adjusting c from simulated greedy episodes
python constrained.py 0 0.01 0.4 8 400 runs/constrained_eps1.json
python analyze2.py runs figures
python rl.py 1 3000 2000 runs/drift_d3_s1.npz 0.5 0.2 0.1 3.0
python rl.py 2 3000 2000 runs/drift_d3_s2.npz 0.5 0.2 0.1 3.0
python constrained.py 1 0.01 0.4 8 400 runs/constrained_eps1_s1.json
python seeds.py runs
```

The environment can include a constant drift `d0` (belt bias) that the learner never uses. The q-function family is
unchanged by such a drift because the drift does not depend on the action.

Each training run takes about 12 minutes on one CPU core. Parameter values are assumptions, not measurements.

## License

MIT
