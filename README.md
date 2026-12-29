# orobotics

Zero-backend differentiable robotics, pure-pixel embodied VLA, Itô stochastic `2σ` belief-tube MPPI optimal control, WebXR bilateral hand-plane teleoperation, and `sel2rtl` Verilog motor-reflex workbench powered by Selection Calculus (`.sel`).

Live Workbench: **[https://tjamescouch.github.io/orobotics/](https://tjamescouch.github.io/orobotics/)**

[![orobotics Zero-Backend WebGPU 6-DOF Pick-and-Place & Itô 2σ Belief-Tube Workbench](viewer/hero.png)](https://tjamescouch.github.io/orobotics/)

Articulated rigid-body kinematics, regularized Hunt–Crossley + Coulomb frictional contact, actuator dynamics, and Itô stochastic disturbance equations are written once in `.sel` (`sel/dynamics.sel`, `sel/stochastic.sel`, `sel/reflex_rtl.sel`) and lowered AST-to-AST via `sel2metal` and `sel2rtl` into analytical Jacobians, nested Itô Hessian traces, 4,096-parallel WebGPU WGSL stochastic rollouts, Joseph-form `2σ` Fokker–Planck belief tubes, risk-sensitive tube-iLQR `1 kHz` reflex gains, and cycle-accurate IEEE 1364-2005 Verilog (`examples/reflex_rtl.v`).

## Quickstart

```bash
pip install -r requirements.txt
python3 src/live.py --check          # verify zero drift between .sel sources and lowered kernels/RTL
pytest -n auto -ra                   # run differential dynamics, Ito SDE, iverilog RTL, Gym & Chrome WebGPU tests
python3 src/run.py --port 8765       # launch zero-backend 3D browser workbench locally
```

## Pure-Pixel Embodied Gymnasium Benchmark

```python
from gym_env import PurePixelRoboticsEnv
import numpy as np

env = PurePixelRoboticsEnv("arm6", image_size=(128, 128), honest_pixels=True, go_ham=True)
obs, info = env.reset(seed=42)
# Strictly pure-pixel wrist_rgb (128x128x3 uint8), head_rgb (128x128x3 uint8), and noisy proprio (float32)
obs, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
```

## Specification

The canonical declarative specification lives in [`owl/product.md`](owl/product.md):

- [`owl/product.md`](owl/product.md) — system overview
- [`owl/components/articulated-dynamics.md`](owl/components/articulated-dynamics.md) — URDF/MJCF kinematics, Featherstone RNEA/CRBA/ABA dynamics, and frictional contact in `.sel`
- [`owl/components/ito-stochastic-control.md`](owl/components/ito-stochastic-control.md) — Itô SDE noise models, Fokker–Planck `2σ` tube covariance, 4,096-path WebGPU MPPI, and risk-sensitive tube-iLQR
- [`owl/components/embodied-pixel-vla.md`](owl/components/embodied-pixel-vla.md) — pure-pixel wrist/head RGB cameras, wall-clock `goHam` inference-latency coupling, and off-thread VLA policy worker
- [`owl/components/teleop-and-hardware-rtl.md`](owl/components/teleop-and-hardware-rtl.md) — bilateral WebXR hand-plane teleoperation, episode recording, and `sel2rtl` fixed-point Verilog reflex synthesis
- [`owl/components/robotics-workbench.md`](owl/components/robotics-workbench.md) — zero-backend 3D arena, `2σ` belief-tube overlay, phosphor telemetry scope, and ARIA kinematic tree
- [`owl/behaviors/embodied-rollout-and-control.md`](owl/behaviors/embodied-rollout-and-control.md) — end-to-end pure-pixel perception, stochastic tube planning, and real-time torque actuation
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — holding kinematics, contact impulses, stochastic moments, and RTL reflexes against analytical ground truths
- [`owl/constraints.md`](owl/constraints.md) — stack, physical accuracy, pure-pixel honesty, and hardware determinism rules

## License

[MIT](LICENSE)
