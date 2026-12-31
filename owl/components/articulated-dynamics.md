# articulated-dynamics

articulated robot description loader and rigid-body forward/inverse dynamics solver with differentiable frictional contact and exact symbolic derivatives.

## state

- kinematic tree: ordered links, inertial tensors (mass, center of mass, symmetric `3x3` inertia), joint axes (`revolute`, `prismatic`, `spherical`, `free`, `fixed`), joint limits, rotor armature inertia, and viscous plus Coulomb joint damping
- generalized coordinates: configuration `q`, generalized velocity `v`, actuator command `u`, and active contact manifold pairs
- collision geometry: link-attached primitives (`sphere`, `capsule`, `box`, `plane`, `heightfield`) and dynamic rigid payload props for signed-distance contact queries

## capabilities

- parse standalone `.urdf` and `.mjcf` XML robot definitions into a flat kinematic representation without external native dependencies
- evaluate forward kinematics (link `SE(3)` poses, spatial Jacobians, and end-effector frames) and damped Levenberg-Marquardt inverse kinematics from symbolic Jacobians
- evaluate recursive Newton-Euler inverse dynamics (`RNEA`), composite-rigid-body mass matrices (`CRBA`), and forward accelerations (`ABA` / `M(q)^-1`) using symbolic `.sel` spatial algebra
- resolve compliant Hunt-Crossley normal contact and regularized Coulomb friction-pyramid impulses with exact analytical sensitivities with respect to configuration, velocity, and control
- step symplectic Euler, velocity Verlet, iterated implicit midpoint, and RK4 integrators across float64 reference precision, plus first-order Milstein / symplectic Euler rollouts in the `4,096`-path WebGPU float32 worlds
- ship five built-in benchmark embodiments: cart-pole swing-up, 2-link acrobot, 6-DOF desktop manipulator arm with parallel-jaw gripper and cyclic pick-and-place state machine (approach, descend, grasp, lift, transport, place, release, return), 4-rotor `SE(3)` aerial manipulator, and 12-DOF quadruped
- simulate multi-contact tendon-routed hands and coordinated bimanual manipulation interacting with deformable finite-element / XPBD cloth-and-soft-body objects and multi-joint articulated scene fixtures (drawers, latches, hinged doors) [not-implemented: today's manipulation preset models a single 6-DOF parallel-jaw arm grasping rigid dynamic blocks; tendon routing, coordinated bimanual contact graphs, and deformable or articulated scene objects are not yet built]

## interfaces

exposes:
- robot loader parsing `.urdf` and `.mjcf` descriptions into validated kinematic trees or raising a named refusal error
- single-step and batched dynamics stepping returning updated `(q, v)`, contact wrenches, mechanical energy, and optional state-control Jacobians

depends on:
- symbolic differentiation of `sel/dynamics.sel` into python, javascript, and webgpu wgsl kernels

## invariants

- joint-space mass matrix `M(q)` is symmetric positive-definite (`M(q) = M(q)^T > 0`) for every valid configuration `q`
- symbolic Jacobians of forward acceleration with respect to `(q, v, u)` match central finite differences (`eps = 1e-6`) within `1e-7` in float64 across both free-flight and active-contact regimes
- passive frictionless closed-energy rollouts (`u = 0`, zero damping) conserve total mechanical energy within `1e-4` relative drift over `10,000` iterated implicit-midpoint steps
- unsupported joint types, non-positive link masses, or inertia tensors violating triangle inequalities raise a named refusal error identifying the offending link or joint
