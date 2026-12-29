# teleop-and-hardware-rtl

captures intuitive human demonstrations via desktop or WebXR hand-plane tracking and compiles inner motor-reflex controllers from `.sel` directly into cycle-accurate synthesizable Verilog via `sel2rtl`.

## state

- teleoperation pose mapping: bilateral WebXR hand-skeleton frames (`XRHand` wrist, thumb-tip, index-tip, and palm normal plane) or 6-DOF desktop mouse/keyboard gizmo mapped smoothly to end-effector SE(3) pose + gripper aperture, or aerial-vehicle attitude plane
- demonstration buffer: timestamped ring and episode recorder storing `(wrist_rgb, head_rgb, proprio, target_pose, u_cmd, dt)` in portable `.npz` / JSONL episodes for VLA behavior cloning and `.sel` differentiable system identification
- hardware reflex target: fixed-point Q10.14 / Q16.16 `.sel` inner control law (PD + gravity/Coriolis compensation, stochastic Kalman/alpha-beta state estimator + disturbance observer, and current/torque safety saturation) lowered to synthesizable IEEE 1364-2005 Verilog

## capabilities

- control robot end-effectors and aerial/quadruped body planes intuitively in WebXR by holding out both hands: palm orientation and inter-hand vector define the 6-DOF target plane while thumb-index pinch modulates gripper closure force
- enforce automatic geometry LOD and polygon budget discipline (`<= 60k` triangles in WebXR mode) so Meta Quest standalone headsets sustain smooth 72/90 Hz stereo rendering alongside physics stepping
- record, replay, and export human teleoperation episodes directly in the browser for behavior cloning or on-device fine-tuning
- lower the inner `.sel` joint-space impedance / risk-sensitive LQG reflex loop through `sel2rtl` into standalone Verilog-2005 (`examples/reflex_rtl.v`) + testbench (`examples/reflex_rtl_tb.v`), proving bit-exact hardware torque response at `10 kHz – 100 kHz` FPGA/ASIC loop rates

## interfaces

exposes:
- `sel/reflex_rtl.sel` - fixed-point motor impedance, stochastic disturbance observer, and torque-limit reflex kernel compilable by both `sel2metal` and `sel2rtl`
- `mapXRHandPlaneToSE3(leftHand, rightHand, calibration)` - converts WebXR joint poses into smooth SE(3) end-effector / body-plane commands and pinch aperture
- `exportVerilogReflex(reflexConfig)` - emits synthesizable Verilog module and self-checking testbench

depends on:
- `sel2rtl` for cycle-accurate fixed-point Verilog lowering
- [articulated-dynamics](articulated-dynamics.md) for inverse-kinematics target tracking and simulated plant closure

## invariants

- fixed-point hardware reflex outputs simulated from emitted Verilog match the reference `.sel` fixed-point specification bit-for-bit on every clock cycle
- hardware torque saturation clamps every joint command strictly inside `[-tau_max, +tau_max]` even under sensor spikes or NaN-equivalent saturate-on-overflow inputs
- entering WebXR or losing hand-tracking confidence gracefully holds the last safe damped impedance pose (`zero velocity target`) rather than snapping joints discontinuously
