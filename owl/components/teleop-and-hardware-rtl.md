# teleop-and-hardware-rtl

human demonstration capture via desktop controls or bilateral WebXR hand-plane tracking, paired with cycle-accurate fixed-point Verilog motor-reflex synthesis via `sel2rtl`.

## state

- teleoperation pose mapping: bilateral WebXR hand-skeleton frames (wrist, thumb-tip, index-tip, and palm normal plane) or 6-DOF desktop target gizmo mapped smoothly to end-effector `SE(3)` pose and gripper aperture or aerial body attitude
- demonstration episode buffer storing timestamped `(wrist_rgb, head_rgb, proprio, target_pose, u_cmd, dt)` trajectories in portable JSONL or `.npz` format
- fixed-point (`Q10.14` / `Q16.16`) `.sel` inner motor-reflex specification (PD impedance, gravity/Coriolis compensation, stochastic disturbance observer, and torque saturation) lowered to IEEE 1364-2005 Verilog

## capabilities

- drive robot end-effectors and aerial/quadruped body planes in WebXR using two-hand palm orientation and inter-hand vectors while thumb-index pinch controls parallel-jaw grasp force
- enforce a `<= 60,000`-triangle scene geometry ceiling in WebXR mode so standalone headsets sustain `72/90 Hz` stereo rendering alongside live physics
- record, replay, and export human teleoperation demonstration episodes in the browser
- lower the inner `.sel` motor-reflex loop through `sel2rtl` into standalone synthesizable Verilog-2005 (`examples/reflex_rtl.v`) and self-checking testbench (`examples/reflex_rtl_tb.v`) operating at `10 kHz – 100 kHz` hardware loop rates
- synthesize, program, and close a live hardware-in-the-loop (`HIL`) reflex loop over WebHID / WebUSB USB-C directly onto Lattice ECP5 FPGA targets (`iCESugar-Pro` CMSIS-DAP/`iCELink` and Great Scott Gadgets `Cynthion`), streaming real-time joint encoder stimuli out and capturing cycle-exact silicon reflex torques back into the 3d arena [not-implemented: `sel2rtl` Verilog reflex emission and `iverilog` bit-exact verification are implemented; live in-browser ECP5 bitstream synthesis and WebHID/USB-C `iCESugar-Pro` / `Cynthion` hardware-in-the-loop streaming are not yet wired]

## interfaces

exposes:
- bilateral WebXR hand-plane to `SE(3)` and gripper-aperture mapper
- demonstration episode recorder and serializer
- synthesizable fixed-point Verilog-2005 reflex emitter and self-checking testbench generator

depends on:
- [articulated-dynamics](articulated-dynamics.md) for inverse-kinematics target tracking and simulated plant closure

## invariants

- fixed-point hardware reflex outputs simulated from emitted Verilog match the reference `.sel` fixed-point specification bit-for-bit on every clock cycle
- hardware torque saturation clamps every joint command strictly inside `[-tau_max, +tau_max]` even under sensor spikes or saturate-on-overflow inputs
- entering WebXR or losing hand-tracking confidence holds the last safe damped zero-velocity impedance pose rather than snapping joints discontinuously
