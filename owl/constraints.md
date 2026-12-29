# constraints

## single-source `.sel` physics and stochastic calculus

- all rigid-body spatial kinematics, contact potentials, Itô drift/diffusion laws, and inner hardware reflex controllers live in `.sel` (`sel/dynamics.sel`, `sel/stochastic.sel`, `sel/reflex_rtl.sel`) and lower AST-to-AST via `sel2metal` and `sel2rtl`.
- never hand-code analytical Jacobians, adjoint sensitivities, or Itô Hessian corrections in Python, JavaScript, WGSL, or Verilog.

## pure-pixel honesty and wall-clock embodiment

- visual policies in pure-pixel mode receive only rendered robot-camera RGB pixels and noisy proprioceptive encoders—never privileged scene coordinates, object poses, or HUD text overlays.
- real-time embodied mode (`goHam = true` default) couples wall-clock inference latency directly to physical simulation time: faster models act sooner, slower models pay the real physical delay.
- compute defaults to `WebGPU` with a manual Settings override for `CPU`, and the HUD always attributes active control honestly (`VLA PIXEL POLICY`, `ITÔ MPPI 4096`, `TUBE-iLQR REFLEX`, or `HUMAN TELEOP`).

## zero-backend browser workbench & quest vr discipline

- `viewer/` runs as pure static ES modules (`WebGL2` / `WebGPU` + Web Workers) on GitHub Pages with zero backend server and zero build-step lock-in.
- chunked `safetensors` loading runs strictly inside a Web Worker so the 3D viewport renders immediately on frame 1 without gray-screen stalls.
- WebXR hand-tracking mode keeps active scene geometry under `60,000` triangles and clamps spectator cameras strictly above terrain/floor surfaces.

## stack & layout

- top-level repository stays lean: `owl/`, `sel/`, `src/`, `viewer/`, `tests/`, `examples/`, `docs/`, `README.md`, `LICENSE`, `pyproject.toml`.
- MIT licensed across all code and procedural robot assets.
