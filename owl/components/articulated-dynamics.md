# articulated-dynamics

parses articulated robot descriptions and evaluates exact forward kinematics, rigid-body dynamics, and smoothed frictional contact forces with symbolic `.sel` derivatives.

## state

- kinematic tree: ordered links, inertial tensors (mass, center of mass, symmetric 3x3 inertia), joint axes (`revolute`, `prismatic`, `spherical`, `free`, `fixed`), joint limits, rotor armature inertia, and viscous/coulomb joint damping [not-implemented: greenfield spec]
- generalized coordinates: configuration $q \in \mathbb{R}^{n_q}$, generalized velocity $v \in \mathbb{R}^{n_v}$, actuator command $u \in \mathbb{R}^{n_u}$, and active contact manifold pairs [not-implemented: greenfield spec]
- collision geometry: link-attached primitives (`sphere`, `capsule`, `box`, `plane`, `heightfield`) and convex hulls for signed-distance queries [not-implemented: greenfield spec]

## capabilities

- parse standalone `.urdf` and minimal `.mjcf` XML robot definitions into a canonical flat kinematic array without external C++ dependencies [not-implemented: greenfield spec]
- evaluate forward kinematics (link SE(3) poses, spatial Jacobians $J(q)$, and end-effector frames) and analytical inverse kinematics via damped Gauss-Newton / Levenberg-Marquardt using `.sel` Jacobians [not-implemented: greenfield spec]
- evaluate inverse dynamics $\tau = \text{RNEA}(q, v, \dot{v})$ and forward dynamics $\dot{v} = M(q)^{-1}(\tau - C(q, v) + J_c(q)^\top f_c)$ using symbolic `.sel` spatial algebra lowered through `sel2metal` [not-implemented: greenfield spec]
- resolve normal compliance and Hunt-Crossley / regularized Coulomb friction pyramid impulses with exact analytical sensitivities $\partial \dot{v} / \partial q$, $\partial \dot{v} / \partial v$, and $\partial \dot{v} / \partial u$ for gradient-based trajectory optimization [not-implemented: greenfield spec]
- step deterministic symplectic Euler and semi-implicit Runge-Kutta integrators across single CPU float64 precision and 4,096-parallel WebGPU float32 worlds [not-implemented: greenfield spec]
- ship built-in benchmark embodiments: cart-pole swing-up, 2-link acrobot, 6-DOF desktop manipulator arm with parallel-jaw gripper, 4-rotor SE(3) aerial manipulator, and 12-DOF quadruped [not-implemented: greenfield spec]

## interfaces

exposes:
- `sel/dynamics.sel` - single-source spatial kinematics, mass-matrix factorization, and regularized frictional contact kernels [not-implemented: greenfield spec]
- `loadRobot(source, format)` - parses URDF or MJCF text into a validated kinematic tree or raises a named `RobotRefusalError` [not-implemented: greenfield spec]
- `stepDynamics(model, state, control, dt)` - advances $(q, v)$ and returns contact wrenches, mechanical energy, and optional state-control Jacobians [not-implemented: greenfield spec]

depends on:
- `sel2metal` symbolic SSA differentiation for exact $\partial f / \partial q$, $\partial f / \partial v$, and $\partial f / \partial u$ emission into Python, ES modules, and WebGPU WGSL

## invariants

- mass matrix $M(q)$ is symmetric positive-definite ($M(q) = M(q)^\top \succ 0$) for every valid configuration $q$
- analytical Jacobians $\partial \dot{v} / \partial (q, v, u)$ emitted from `sel/dynamics.sel` match central finite differences ($\epsilon = 10^{-6}$) to within `1e-7` in float64 across all contact and free-flight regimes
- passive frictionless closed-energy rollouts (`u = 0`, zero damping, elastic or contact-free) conserve total mechanical energy $H(q, v) = \frac{1}{2} v^\top M(q) v + V_{\text{grav}}(q)$ to within `1e-4` relative drift over `10,000` symplectic steps
- unsupported joint types, non-positive link masses, or non-physical inertia tensors violating triangle inequalities raise `RobotRefusalError` naming the offending link or joint
