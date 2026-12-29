# differential-verification

every `.sel` kinematic transform, dynamics solver, analytical Jacobian, itô stochastic integrator, and verilog reflex module is verified differentially against established robotics and stochastic-calculus ground truths in CI.

## flow

1. `src/live.py` lowers `sel/dynamics.sel`, `sel/stochastic.sel`, and `sel/reflex_rtl.sel` through `sel2metal` and `sel2rtl` into Python, ES modules, WebGPU WGSL, and Verilog-2005, failing CI if checked-in generated kernels drift from `.sel` sources.
2. symbolic derivative tests check every `.sel`-emitted Jacobian and Itô generator Hessian trace ($\partial f / \partial q$, $\partial f / \partial v$, $\partial f / \partial u$, $\partial G / \partial x$, $\operatorname{Tr}(G^\top V_{xx} G)$) against float64 central finite differences across random configurations and active contact manifolds (`max error < 1e-7`).
3. multi-body oracle tests compare forward kinematics, inverse dynamics (`RNEA`), mass-matrix (`CRBA`), forward accelerations (`ABA`), and free-fall / contact trajectories across a corpus of standard URDF/MJCF robots (pendulum, acrobot, cart-pole, 6-DOF arm, quadruped) against `MuJoCo` (`mujoco` Python bindings) and/or `Pinocchio` (`< 1e-8` float64 single-step kinematics/RNEA/ABA parity; `< 1e-4` energy conservation over `10,000` frictionless steps).
4. stochastic calculus verification compares 16,384-path Milstein Monte Carlo ensembles against analytical Fokker–Planck / Lyapunov covariance ODEs on linear and multiplicative-noise mechanical oscillators (`mean/cov error < 2e-2`), and verifies that risk-sensitive Itô control beats deterministic certainty-equivalent MPC on seeded high-slip benchmarks.
5. hardware RTL verification compiles emitted Verilog from `sel/reflex_rtl.sel` under `iverilog` (Icarus Verilog) and asserts bit-exact cycle-by-cycle equality against the `.sel` fixed-point reference simulator.

## failure modes

- **hand-coded derivative detected**: CI audit fails if Python, JS, or WGSL files implement manual partial derivatives of dynamics, contact potentials, or Itô drift/diffusion outside `.sel` lowering.
- **oracle mismatch or privileged-state leak**: CI fails if `MuJoCo` kinematic/dynamic parity exceeds tolerance or if the pure-pixel Gym observation dictionary exposes any ground-truth target coordinate key.
