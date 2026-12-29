# embodied-pixel-vla

pure-pixel robot-mounted RGB camera pipeline and in-browser WebGPU vision-language-action (`VLA`) execution engine coupled directly to wall-clock physical time.

## state

- mounted camera rigs: first-person wrist RGB camera, stereo head/mast RGB cameras, and noisy proprioceptive joint encoders rendered strictly offscreen at `96x96` or `128x128` RGB (`32x32` up to `512x512` configurable in headless benchmark mode)
- wall-clock inference accumulator: continuous physics clock advancing robot state while a policy worker computes its forward pass over real wall-clock latency
- dual-policy arena slots comparing WebGPU visuomotor policies head-to-head against stochastic MPPI reflex baselines on identically seeded tasks

## capabilities

- stream pure offscreen robot-camera RGB frames and noisy joint encoder vectors into the browser policy worker and Python Gymnasium environment with zero HUD text, zero target-object coordinate leaks, and zero privileged scene-graph state
- load `safetensors` vision-language-action models lowered via `hf2sel` into WebGPU compute shaders inside a background web worker, streaming chunked weights without blocking `60 FPS` rendering or physics
- bridge `20–80 ms` visual reasoning ticks and `1 kHz` physical stability by emitting target `SE(3)` waypoints, gripper commands, or impedance targets into [ito-stochastic-control](ito-stochastic-control.md)
- distill `4,096`-path WebGPU Itô MPPI expert trajectories and recorded pure-pixel wrist/head camera demonstrations directly in the browser via `.sel` reverse-mode gradients into a downloadable Pure-Pixel VLA `.safetensors` weight checkpoint [not-implemented: inference-time WebGPU policy execution and demonstration recording are implemented; in-browser `.sel` behavior-cloning / DAGGER policy distillation from MPPI rollouts into saved VLA weights is not yet built]
- expose a zero-privileged-state Python `Gymnasium`-compatible pure-pixel environment (`wrist_rgb`, `head_rgb`, `proprio`) for external reinforcement learning and evaluation

## interfaces

exposes:
- offscreen pure-pixel camera and noisy proprioception observer
- asynchronous policy worker protocol stamping every returned action chunk with its measured wall-clock inference latency
- Python pure-pixel embodied benchmark environment

depends on:
- [articulated-dynamics](articulated-dynamics.md) for continuous physical stepping during inference windows
- [ito-stochastic-control](ito-stochastic-control.md) for stabilizing action chunks between visual ticks

## invariants

- in pure-pixel mode (enabled by default), the observation dictionary passed to any visual or RL policy contains only rendered RGB camera bytes and noisy joint encoder readings—never ground-truth target 3d coordinates, signed distances, or contact normals
- in real-time embodied mode (enabled by default), physics never pauses to wait for policy inference: slow CPU inference incurs its full wall-clock physical delay while WebGPU inference acts as soon as its forward pass completes
