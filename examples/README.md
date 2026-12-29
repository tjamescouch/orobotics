# Hardware Motor-Reflex Verilog Artifacts (`sel2rtl`)

Generated directly from [`../sel/reflex_rtl.sel`](../sel/reflex_rtl.sel) and [`../sel/reflex_rtl.json`](../sel/reflex_rtl.json) via `sel2rtl` (`python3 src/live.py`):

- `reflex_rtl.v` — Synthesizable IEEE 1364-2005 fixed-point Q10.14 (24-bit signed) motor-reflex module with 1024-entry `sin` LUT gravity compensation, alpha-beta / Kalman state estimator, disturbance torque observer, and strict `[-6.0, +6.0]` N·m rail saturation.
- `reflex_rtl_tb.v` — Self-checking cycle-by-cycle testbench verifying bit-exact parity across all 257 steps under Icarus Verilog (`iverilog -o reflex.vvp examples/reflex_rtl.v examples/reflex_rtl_tb.v && vvp reflex.vvp`).
- `reflex_rtl_ref.json` — Stimulus streams and exact integer Q10.14 register traces.

## Live Browser Workbench Visuals

- [`arm6_pick_and_place.png`](arm6_pick_and_place.png) — 6-DOF visual pick-and-place (`APPROACH BALL -> PINCH GRASP -> LIFT & CARRY ACROSS WIND/SLIP -> PLACE ON GOAL PAD -> NEW BALL`) under pure-pixel `128×128` wrist/head RGB perception and `2σ` Fokker–Planck belief-tube planning:

![6-DOF Visual Pick-and-Place under Pure-Pixel VLA & Itô Belief Tube](arm6_pick_and_place.png)

- [`quadrotor_belief_tube.png`](quadrotor_belief_tube.png) — 4-rotor SE(3) aerial manipulator recovering from an external kick impulse under wind shear (`σ_w = 0.65`) with live 4,096-path WebGPU MPPI belief-tube flaring:

![4-Rotor SE(3) Aerial Manipulator 2σ Belief-Tube Flare & Recovery](quadrotor_belief_tube.png)
