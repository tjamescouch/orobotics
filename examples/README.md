# Hardware Motor-Reflex Verilog Artifacts (`sel2rtl`)

Generated directly from [`../sel/reflex_rtl.sel`](../sel/reflex_rtl.sel) and [`../sel/reflex_rtl.json`](../sel/reflex_rtl.json) via `sel2rtl` (`python3 src/live.py`):

- `reflex_rtl.v` — Synthesizable IEEE 1364-2005 fixed-point Q10.14 (24-bit signed) motor-reflex module with 1024-entry `sin` LUT gravity compensation, alpha-beta / Kalman state estimator, disturbance torque observer, and strict `[-6.0, +6.0]` N·m rail saturation.
- `reflex_rtl_tb.v` — Self-checking cycle-by-cycle testbench verifying bit-exact parity across all 257 steps under Icarus Verilog (`iverilog -o reflex.vvp examples/reflex_rtl.v examples/reflex_rtl_tb.v && vvp reflex.vvp`).
- `reflex_rtl_ref.json` — Stimulus streams and exact integer Q10.14 register traces.
