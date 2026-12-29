# robotics-workbench

zero-backend interactive 3d robotics arena, live pure-pixel robot-eye camera feeds, `2σ` Fokker–Planck belief-tube visualizer, accessible kinematic tree, and real-time torque-energy phosphor scope.

## state

- 3d arena: articulated robot geometry, dynamic manipulation blocks and target pads, uneven/low-friction stochastic terrain, contact force vectors, and translucent 3d `2σ` Fokker–Planck ellipsoid belief tubes
- camera rig: damped orbit spectator camera clamped strictly above terrain and floor planes (`0.65 m` near-frustum guard ring) plus live picture-in-picture feeds of the exact `128x128` pure-pixel wrist and head RGB cameras fed to visual policies
- instrument controls: embodiment and task preset selector, active cyclic pick-and-place phase readout, honest solver attribution badge, Itô disturbance sliders (motor torque noise, surface friction volatility, wind shear), compute backend toggle (`WebGPU` vs `CPU`), accessible 2d kinematic tree, and multi-trace phosphor scope

## capabilities

- switch instantaneously among the five embodiments and stochastic task presets—including the autonomous cyclic 6-DOF jaw pick-and-place loop, cart-pole swing-up, acrobot balance, 4-rotor `SE(3)` aerial tracking, and icy-slope quadruped traversal—with shareable URL hash state
- apply external 3d impulse perturbations by dragging robot links directly ("kick test") while watching the `4,096`-path Itô MPPI and tube-`iLQR` controller flare its `2σ` belief envelope and recover stability in real time
- inspect every joint's angle, angular velocity, actuator torque, variance, and limit margin via both 3d hover and keyboard-focusable ARIA DOM elements
- toggle `3D Belief Tubes`, `Contact Force Vectors`, `Pure-Pixel Robot Eyes`, and `WebGPU vs CPU` execution live without reloading the page

## interfaces

exposes:
- static zero-backend browser workbench at `viewer/index.html`
- local loopback static preview server (`src/run.py`)

depends on:
- [articulated-dynamics](articulated-dynamics.md), [ito-stochastic-control](ito-stochastic-control.md), [embodied-pixel-vla](embodied-pixel-vla.md), and [teleop-and-hardware-rtl](teleop-and-hardware-rtl.md)

## invariants

- opens and simulates all built-in rigid-body and Itô stochastic control presets immediately from static files with zero backend server and zero console errors
- spectator camera position and orbit target remain synchronously clamped above terrain and floor surfaces on every camera query and frame update
- every link, joint, actuator, and active control mode is exposed through semantic ARIA attributes so screen readers and automated tests inspect physical state directly without scraping canvas pixels
