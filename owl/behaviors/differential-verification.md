# differential-verification

continuous oracle verification holding `.sel` kinematics, articulated dynamics, symbolic Jacobians, Itô stochastic integrators, and synthesized Verilog motor reflexes against analytical physics, closed-form Euler-Lagrange / spatial-mechanics references, and `iverilog`.

## flow

1. code-generation parity checks lower `sel/dynamics.sel`, `sel/stochastic.sel`, and `sel/reflex_rtl.sel` through `sel2metal` and `sel2rtl`, failing if committed Python, ES-module, WebGPU WGSL, or Verilog-2005 kernels drift from `.sel` sources or contain hand-coded partial derivatives.
2. symbolic derivative checks compare every `.sel`-emitted dynamics Jacobian, Milstein diffusion derivative, and second-order Itô generator Hessian trace against float64 central finite differences across free-flight and active frictional-contact configurations (`max error < 1e-7`).
3. multi-body physics checks verify symmetric positive-definite mass matrices, `RNEA` / `CRBA` / `ABA` consistency, single-step kinematic and dynamic parity (`< 1e-8` float64) against independent Lagrangian/spatial reference equations across the benchmark embodiments, and `10,000`-step frictionless implicit-midpoint energy conservation (`< 1e-4` relative drift).
4. stochastic calculus checks compare `16,384`-path Milstein Monte Carlo ensembles against analytical Fokker–Planck / Lyapunov covariance ODEs on additive- and multiplicative-noise mechanical oscillators (`mean/covariance error < 2e-2`), and confirm risk-sensitive Itô control outperforms deterministic MPC under multiplicative slip noise.
5. hardware RTL and headless browser checks simulate `examples/reflex_rtl.v` in Icarus Verilog (`iverilog`) for bit-exact cycle-by-cycle equality with the `.sel` fixed-point specification, verify pure-pixel observation honesty and wall-clock latency coupling, and assert zero console/WebGPU errors, synchronous terrain camera clamping, and cyclic 6-DOF pick-and-place progression in headless Chrome.

## failure modes

- hand-coded derivative detected: audit fails if Python, JavaScript, or WGSL modules implement manual partial derivatives outside `.sel` code generation.
- oracle divergence or privileged-state leak: test suite fails immediately if kinematic/dynamic drift exceeds tolerance or if any pure-pixel observation dictionary exposes ground-truth target coordinates.
