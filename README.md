# orobotics

Zero-backend differentiable robotics, pure-pixel embodied VLA, and Itô stochastic optimal control workbench powered by Selection Calculus (`.sel`).

Articulated rigid-body kinematics, frictional contact, actuator dynamics, and Itô stochastic disturbance equations are written once in `.sel` and lowered AST-to-AST via `sel2metal` and `sel2rtl` into analytical Jacobians, WebGPU domain-randomized rollouts, path-integral stochastic MPC controllers, and bit-exact fixed-point Verilog motor-reflex loops—paired with `hair-trigger`-style pure-pixel wrist/head RGB cameras, real-time inference-latency embodiment, and WebXR hand-tracking teleoperation.

## Specification

The canonical declarative specification lives in [`owl/product.md`](owl/product.md):

- [`owl/product.md`](owl/product.md) — system overview
- [`owl/components/articulated-dynamics.md`](owl/components/articulated-dynamics.md) — URDF/MJCF kinematics,Featherstone ABA/CRBA dynamics, and frictional contact in `.sel`
- [`owl/components/ito-stochastic-control.md`](owl/components/ito-stochastic-control.md) — Itô SDE noise models, Fokker–Planck / HJB tube covariance, path-integral MPPI, and differentiable adjoint policy gradients
- [`owl/components/embodied-pixel-vla.md`](owl/components/embodied-pixel-vla.md) — pure-pixel binocular/wrist RGB cameras, wall-clock inference-latency coupling, and in-browser WebGPU VLM/VLA execution via `hf2sel`
- [`owl/components/teleop-and-hardware-rtl.md`](owl/components/teleop-and-hardware-rtl.md) — WebXR hand-tracking teleoperation, demonstration capture, and `sel2rtl` fixed-point Verilog reflex synthesis
- [`owl/components/robotics-workbench.md`](owl/components/robotics-workbench.md) — zero-backend 3D WebGL2/WebGPU arena, phase-space & covariance scope, and ARIA kinematic tree
- [`owl/behaviors/embodied-rollout-and-control.md`](owl/behaviors/embodied-rollout-and-control.md) — end-to-end pure-pixel perception, stochastic tube planning, and real-time torque actuation
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — holding kinematics, contact impulses, stochastic moments, and RTL reflexes against MuJoCo and Pinocchio
- [`owl/constraints.md`](owl/constraints.md) — stack, physical accuracy, pure-pixel honesty, and hardware determinism rules

## License

[MIT](LICENSE)
