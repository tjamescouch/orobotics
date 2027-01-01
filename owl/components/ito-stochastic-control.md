# ito-stochastic-control

continuous-time itô stochastic differential equation disturbance engine deriving risk-sensitive optimal control laws, Fokker–Planck `2σ` belief-tube covariances, and `4,096`-path WebGPU path-integral policies.

## state

- controlled Itô SDE `dx_t = f(x_t, u_t) dt + G(x_t, u_t) dW_t` over state `x = (q, v)`, coupling deterministic rigid-body and contact drift `f(x, u)` with state- and control-dependent noise `G(x, u)` (signal-dependent motor torque jitter, stochastic friction coefficient volatility, aerodynamic wind gusts, and payload uncertainty)
- filtering belief state: nominal mean `x_hat` and symmetric positive-semidefinite covariance `Sigma` updated from noisy proprioception and visual observations
- stochastic planning horizon: rollout horizon `H`, temperature / risk-sensitivity `lambda > 0`, running and terminal task costs, and `4,096` parallel WebGPU trajectory rollouts

## capabilities

- evaluate the exact Itô infinitesimal generator including its second-order Hessian diffusion trace (`0.5 * Tr(G^T * V_xx * G)`) via nested symbolic differentiation without hand-coded Hessians
- integrate stochastic trajectories with both Euler–Maruyama and derivative-exact Milstein stepping using symbolic spatial diffusion derivatives from `.sel`
- propagate continuous-discrete Fokker–Planck covariance tubes (`dSigma/dt = A * Sigma + Sigma * A^T + G * G^T`) so the planner anticipates and avoids high-variance slip or collision zones
- solve nonlinear stochastic Hamilton–Jacobi–Bellman control in real time via Model Predictive Path Integral (`MPPI`) Feynman–Kac importance sampling across `4,096` parallel WebGPU rollouts weighted by `exp(-S(tau) / lambda)`
- compute risk-sensitive `LEQG` / tube-`iLQR` local feedback gains `u_t = u_bar_t + K_t * (x_hat_t - x_bar_t)` around the nominal trajectory so `1 kHz` local feedback rejects disturbances between slower visual planning ticks
- differentiate expected stochastic rollout cost with respect to policy or morphology parameters via pathwise reparameterization on smoothed contact and likelihood-ratio score weights across contact transitions

## interfaces

exposes:
- Fokker–Planck belief-tube propagator returning nominal mean trajectory, `2σ` covariance ellipsoids, and collision-risk estimates
- `4,096`-path WebGPU stochastic MPPI and tube-`iLQR` solver returning optimal open-loop controls and local feedback gain matrices

depends on:
- [articulated-dynamics](articulated-dynamics.md) for deterministic drift `f(x, u)` and symbolic state-control Jacobians

## invariants

- when diffusion `G(x, u) == 0`, Milstein rollouts, Fokker–Planck mean propagation, and stochastic `iLQR` reduce within `1e-11` in float64 to deterministic dynamics and deterministic `iLQR`
- belief covariance `Sigma_t` remains symmetric and positive-semidefinite (`lambda_min >= -1e-12`) across all steps via eigenvalue projection of the discrete Lyapunov update
- on linear-quadratic stochastic oscillator benchmarks with additive and multiplicative noise, the Monte Carlo ensemble mean and covariance match the analytical Fokker–Planck / Lyapunov ODE solution within `2e-2` relative error
- under multiplicative actuator and slip noise, risk-sensitive Itô control achieves strictly lower fall and slip failure rates than certainty-equivalent deterministic MPC on seeded benchmarks
