# constraints

## single-source `.sel` physics and stochastic calculus

> write all rigid-body spatial kinematics, contact potentials, itô drift and diffusion laws, and inner hardware reflex controllers once in `sel/` (`sel/dynamics.sel`, `sel/stochastic.sel`, `sel/reflex_rtl.sel`); never hand-code analytical jacobians, adjoint sensitivities, or itô hessian corrections in python, javascript, wgsl, or verilog.

- compile `.sel` specifications via `sel2metal` and `sel2rtl` into committed python, browser es-module, webgpu wgsl, and verilog-2005 artifacts, failing ci if checked-in generated files drift from `sel/*.sel`

## pure-pixel honesty and wall-clock embodiment

- pass only rendered robot-camera rgb pixels and noisy proprioceptive encoder readings to visual policies in pure-pixel mode—never privileged scene coordinates, target object poses, signed distances, or hud text overlays
- couple wall-clock inference duration directly to physical simulation time in real-time embodied mode (enabled by default) so faster policies act sooner and slower policies pay their physical latency
- default compute to `WebGPU` with a manual override for `CPU`, and attribute active control honestly in the workbench status banner (`VLA PIXEL POLICY`, `ITÔ MPPI 4096`, `TUBE-iLQR REFLEX`, or `HUMAN TELEOP`)

## zero-backend browser workbench & webxr discipline

- run `viewer/` as pure static es modules (`WebGL2` / `WebGPU` + web workers) on static hosting with zero backend server and zero bundler lock-in
- stream `safetensors` policy weights inside a background web worker so the 3d viewport renders immediately on frame 1 without stalling
- keep active scene geometry at or below `60,000` triangles in WebXR hand-tracking mode and clamp spectator cameras strictly above terrain and floor surfaces

## stack & layout

- keep top-level repository minimal: `owl/`, `sel/`, `src/`, `viewer/`, `tests/`, `examples/`, `docs/`, `README.md`, `LICENSE`, `pyproject.toml`, `requirements.txt`
- license all original code, `.sel` specifications, and procedural robot assets under mit (`LICENSE`)
