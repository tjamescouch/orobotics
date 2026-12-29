# robotics-workbench

zero-backend interactive 3D robotics arena, live robot-eye pixel inset, stochastic belief-tube visualizer, ARIA kinematic tree, and real-time phase/energy phosphor scope running entirely in the browser.

## state

- 3d scene: articulated robot meshes, dynamic manipulation objects, uneven/icy stochastic terrain heightfield, contact force arrows, and translucent 3D `2σ` Fokker–Planck ellipsoid belief tubes showing predicted trajectory spread under Itô noise
- camera rig: smooth damped orbit camera clamped strictly above terrain and floor planes (`0.65 m` near-frustum guard ring, `0.90` precision land viscosity) plus picture-in-picture live feeds of the exact `128x128` pure-pixel wrist and head RGB cameras seen by the policy
- ui panels: robot/task preset selector, policy attribution banner (`VLA PIXEL POLICY` / `ITÔ MPPI 4096` / `TUBE-iLQR REFLEX` / `HUMAN TELEOP`), Itô noise sliders (motor noise $\sigma_u$, surface friction volatility $\sigma_\mu$, wind shear), compute toggle (`WebGPU` default vs `CPU`), 2D ARIA kinematic tree (`[data-link]`, `[data-joint]`, `[data-actuator]`), and multi-trace phosphor scope (total energy, tracking cost, collision risk, and inference latency ms)

## capabilities

- switch instantaneously among built-in tasks (noisy cart-pole swing-up, 2-link acrobot, visual pick-and-place under wind/slip gusts, 4-rotor SE(3) aerial manipulator, icy-slope quadruped traversal, dual-arm VLA head-to-head race) with shareable URL hash state
- drag links directly in 3D to apply external impulse perturbations ("kick test") and watch the Itô MPPI / LQG tube controller flare its `2σ` uncertainty envelope and recover balance in real time
- inspect every joint's angle $q_i$, velocity $v_i$, torque $\tau_i$, variance $\Sigma_{ii}$, and limit margin via both 3D hover and keyboard-navigable ARIA DOM attributes (`[data-joint]`)
- toggle `3D Belief Tubes`, `Contact Force Vectors`, `Pure-Pixel Robot Eyes`, and `CPU vs WebGPU` compute live in Settings without reloading the page

## interfaces

exposes:
- `viewer/index.html` - zero-backend ES-module workbench deployable directly on static GitHub Pages
- `src/run.py` - convenience local static HTTP launcher for offline use

depends on:
- [articulated-dynamics](articulated-dynamics.md), [ito-stochastic-control](ito-stochastic-control.md), [embodied-pixel-vla](embodied-pixel-vla.md), and [teleop-and-hardware-rtl](teleop-and-hardware-rtl.md)

## invariants

- opens and simulates all core rigid-body + Itô stochastic control presets immediately at static `https://` URLs with zero backend server and zero console errors
- the main 3D spectator camera and orbit target never clip underground or below terrain heightfields
- every joint, link, and active control mode is exposed in semantic ARIA attributes so automated tests and screen readers can inspect exact physical state without scraping WebGL pixels
