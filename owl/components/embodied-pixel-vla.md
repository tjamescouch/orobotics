# embodied-pixel-vla

couples pure-pixel robot-mounted RGB cameras and in-browser WebGPU vision-language-action (VLA) models directly to a live wall-clock physics clock so inference latency has real physical cost.

## state

- mounted sensor rigs: first-person wrist camera, stereo head/mast RGB cameras, and optional depth/proprioception vector (joint encoders $q_{\text{meas}}, v_{\text{meas}}$ with configurable Itô sensor noise), rendered strictly offscreen at `96x96` or `128x128` RGB (`32x32` up to `512x512` configurable in Gym mode) [not-implemented: greenfield spec]
- inference-cost clock: continuous physics accumulator advancing $(q_t, v_t)$ while a VLA or VLM Web Worker thinks; actions arrive only after actual wall-clock compute duration $\Delta t_{\text{infer}}$ (or simulated deterministic compute budget in headless benchmarks) [not-implemented: greenfield spec]
- dual-policy arena: concurrent slots (`Policy A` vs `Policy B`, e.g., WebGPU `SmolVLM` via `hf2sel`, compact `.sel` visuomotor policy, or stochastic MPPI Reflex baseline) evaluated head-to-head on identical seeded tasks or competitive manipulation/locomotion arenas [not-implemented: greenfield spec]

## capabilities

- stream raw WebGL2/WebGPU offscreen camera pixels into the policy worker and Python Gymnasium bridge with zero DOM HUD text, zero ground-truth object coordinate leaks, and zero privileged scene-graph state [not-implemented: greenfield spec]
- load Hugging Face `safetensors` vision-language models (such as `SmolVLM-256M` or custom visuomotor policies) lowered AST-to-AST via `hf2sel` into WebGPU shaders inside a dedicated Web Worker, streaming chunked weights without blocking the 60 FPS physics/render thread [not-implemented: greenfield spec]
- bridge the speed gap between ~20–80 ms VLA visual reasoning ticks and 1,000 Hz physical stability by having the VLA emit target SE(3) waypoints, impedance stiffnesses, or cost weights into the local [ito-stochastic-control](ito-stochastic-control.md) tube controller (or raw torques when testing end-to-end visuomotor reflex policies) [not-implemented: greenfield spec]
- display unmistakable HUD attribution badges distinguishing active `VLA PIXEL POLICY` control from `STOCHASTIC MPPI REFLEX` fallback or `HUMAN TELEOP`, mirroring Hair Trigger's honest solver attribution [not-implemented: greenfield spec]
- expose a zero-dependency Python `Gymnasium`-compatible pure-pixel environment (`observations = {"wrist_rgb": uint8[H,W,3], "head_rgb": uint8[H,W,3], "proprio": float32[d]}`) for external RL and fine-tuning [not-implemented: greenfield spec]

## interfaces

exposes:
- `captureEmbodiedObservation(world, robotId)` - renders offscreen robot camera frames and noisy proprioception only [not-implemented: greenfield spec]
- `PolicyWorkerBridge` - asynchronous Web Worker protocol (`OBSERVE` -> WebGPU forward/VJP step -> `ACTION_CHUNK` stamped with wall-clock `latencyMs`) [not-implemented: greenfield spec]
- `src/gym_env.py` - Python pure-pixel embodied RL & VLA benchmark interface [not-implemented: greenfield spec]

depends on:
- [articulated-dynamics](articulated-dynamics.md) for physical stepping during inference windows
- [ito-stochastic-control](ito-stochastic-control.md) for stabilizing action chunks between visual inference ticks
- `hf2sel` / `sel2metal` for zero-PyTorch WebGPU transformer and conv/SigLIP execution

## invariants

- in pure-pixel mode (`honestPixels = true`, the default), the observation buffer passed to any VLA/RL policy contains only rendered RGB camera bytes and noisy joint encoder readings—never target 3D coordinates, signed distances, or contact normals
- in real-time embodied mode (`goHam = true`, the default), physics never pauses to wait for model inference: a slow CPU policy experiences its full 30-second physical lag and drops/misses dynamic targets, whereas a fast WebGPU policy reacts within tens of milliseconds
- compute backend defaults to `WebGPU` when available, with an explicit Settings override to force `CPU` execution for side-by-side latency-cost demonstrations
