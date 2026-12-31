# orobotics — Architecture & Symbolic Lowering Pipeline

`orobotics` writes articulated rigid-body kinematics, Hunt–Crossley + regularized Coulomb frictional contact, Itô stochastic disturbance equations, Milstein diffusion derivatives, nested 2nd-order Itô generator Hessians, and FPGA/ASIC motor-reflex loops once in Selection Calculus (`.sel`):

1. **`sel/dynamics.sel`** — Rodrigues axis-angle transforms, ZYX floating-base SE(3) transforms, differentiable normal compliance + smooth Coulomb friction (`contact_wrench`), passive joint barriers, and exact multi-body dynamics & spatial kinematics for the 5 benchmark embodiments.
2. **`sel/stochastic.sel`** — Signal-dependent actuator and slip diffusion $G(x, u)$, symbolic Milstein velocity step $0.5\,G\,\partial_v G\,(dW^2 - dt)$, nested 2nd-order Itô infinitesimal generator $\mathcal{L}^u V(x) = \nabla V^\top f + \frac{1}{2}\operatorname{Tr}(G^\top \nabla^2 V\,G)$, Fokker–Planck $2\sigma$ covariance ODE RHS $\dot{\Sigma} = A\Sigma + \Sigma A^\top + GG^\top$, and risk-sensitive HJB / chance-constraint tube barriers.
3. **`sel/reflex_rtl.sel`** — Fixed-point Q10.14 alpha-beta / Kalman state observer, load-disturbance observer, gravity compensation, and rail-clamped PD torque saturation lowered via `sel2rtl` into IEEE 1364-2005 Verilog (`examples/reflex_rtl.v`).

Run `python3 src/live.py` to regenerate `src/_dynamics_gen.py`, `viewer/dynamics.sel.mjs`, `viewer/mppi.wgsl.mjs`, and `examples/reflex_rtl.v`. `python3 src/live.py --check` verifies the checked-in source hash (and byte-compares a fresh lowering when `sel2metal` is installed).
