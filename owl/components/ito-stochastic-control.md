# ito-stochastic-control

models real-world actuator jitter, slip friction, wind gusts, and sensor noise as continuous-time itô stochastic differential equations in `.sel`, deriving risk-sensitive optimal control laws, belief-tube covariances, and parallel path-integral policies.

## state

- controlled itô sde on state $x = (q, v) \in \mathbb{R}^n$:
  $$dx_t = f(x_t, u_t)\,dt + G(x_t, u_t)\,dW_t$$
  where $f(x, u)$ is deterministic rigid-body + contact drift, $G(x, u) \in \mathbb{R}^{n \times m}$ couples state- and control-dependent noise (signal-dependent motor torque noise, stochastic Coulomb friction coefficient $\mu_t$, aerodynamic gust tensor, and payloads), and $W_t$ is an $m$-dimensional Wiener process [not-implemented: greenfield spec]
- observation sde / filtering belief: mean state $\hat{x}_t$ and symmetric positive-semidefinite covariance $\Sigma_t \in \mathbb{R}^{n \times n}$ updated from noisy proprioception and visual keypoints [not-implemented: greenfield spec]
- stochastic optimal control horizon: horizon steps $H$, temperature / risk-sensitivity parameter $\lambda > 0$, running cost $\ell(x, u)$, terminal cost $\Phi(x_H)$, and 4,096 parallel WebGPU rollout trajectories [not-implemented: greenfield spec]

## capabilities

- evaluate the exact itô infinitesimal generator $\mathcal{L}^u V(x) = \nabla_x V^\top f(x, u) + \frac{1}{2}\operatorname{Tr}\!\big(G(x, u)^\top \nabla_x^2 V(x)\, G(x, u)\big)$ using nested second-order `.sel` symbolic differentiation without hand-coded Hessians [not-implemented: greenfield spec]
- integrate stochastic trajectories with both Euler–Maruyama and derivative-exact Milstein schemes (using symbolic $\partial G / \partial x$ from `.sel` for multiplicative signal-dependent actuator and contact-slip noise) [not-implemented: greenfield spec]
- propagate continuous-discrete Extended / Unscented Fokker–Planck moment tubes ($\dot{\Sigma} = A\Sigma + \Sigma A^\top + G G^\top$, where $A = \partial f / \partial x$ comes directly from `sel2metal`) so the controller anticipates and avoids high-variance slip or collision zones [not-implemented: greenfield spec]
- solve nonlinear stochastic Hamilton–Jacobi–Bellman (HJB) control in real time via path-integral Model Predictive Path Integral (MPPI) / Feynman–Kac importance sampling across 4,096 parallel WebGPU rollouts, weighting trajectories by $\exp(-S(\tau)/\lambda)$ [not-implemented: greenfield spec]
- compute risk-sensitive Linear-Exponential-Quadratic-Gaussian (LEQG) / tube-iLQR feedback gains $u_t = \bar{u}_t + K_t(\hat{x}_t - \bar{x}_t)$ around the nominal trajectory so fast 1 kHz local feedback rejects disturbances between slower visual planning ticks [not-implemented: greenfield spec]
- differentiate expected stochastic rollout cost $\mathbb{E}[J_\theta]$ end-to-end with respect to policy or morphology parameters $\theta$ via pathwise reparameterization (wise-smooth contact) and Malliavin / score-function likelihood ratios across contact discontinuities [not-implemented: greenfield spec]

## interfaces

exposes:
- `sel/stochastic.sel` - itô drift-diffusion wrappers, Milstein diffusion-derivative terms, Fokker–Planck covariance RHS, and HJB running/terminal cost functionals [not-implemented: greenfield spec]
- `propagateBeliefTube(model, x0, Sigma0, controls, dt)` - returns nominal trajectory $(\bar{x}_{0:H}, \Sigma_{0:H})$ and collision-probability bounds [not-implemented: greenfield spec]
- `solveStochasticMPC(model, belief, target, options)` - dispatches 4,096 WebGPU Itô rollouts and returns optimal open-loop control sequence $\bar{u}_{0:H}$ plus local feedback gains $K_{0:H}$ [not-implemented: greenfield spec]

depends on:
- [articulated-dynamics](articulated-dynamics.md) for deterministic drift $f(x, u)$ and symbolic state-control Jacobians

## invariants

- when diffusion $G(x, u) \equiv 0$, Milstein rollouts, Fokker–Planck mean propagation, and stochastic HJB/iLQR reduce identically (within `1e-11` float64) to deterministic dynamics and deterministic iLQR
- covariance $\Sigma_t$ remains symmetric and positive-semidefinite ($\lambda_{\min}(\Sigma_t) \ge -10^{-12}$) across all integration steps via square-root / Joseph-form updates
- on linear-quadratic stochastic benchmarks (ornstein-uhlenbeck damped pendulum with additive and multiplicative noise), the 4,096-path WebGPU Monte Carlo distribution mean and covariance match the analytical Fokker–Planck / Lyapunov ODE solution to within `2e-2` relative error
- under multiplicative actuator noise ($G(x, u) \propto \|u\|$), risk-averse control explicitly trades off aggressive torque commands against Itô Hessian variance blowup ($\frac{1}{2}\operatorname{Tr}(G^\top V_{xx} G)$), achieving strictly lower collision/fall failure rates on icy/noisy terrain than certainty-equivalent deterministic MPC
