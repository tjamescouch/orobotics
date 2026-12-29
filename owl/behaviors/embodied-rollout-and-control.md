# embodied-rollout-and-control

how pure-pixel perception, itô stochastic tube planning, and high-rate reflex torques cooperate against a live wall-clock physics loop.

## flow

1. the user selects a robot embodiment and stochastic task preset (for example, 6-DOF visual pick-and-place under slip noise or quadruped traversal across gusty, low-friction terrain) in [robotics-workbench](../components/robotics-workbench.md).
2. [articulated-dynamics](../components/articulated-dynamics.md) advances the true physical state $(q_t, v_t)$ continuously at `500–1,000 Hz` on the wall clock, injecting physical Itô Wiener increments $G(x_t, u_t)\,dW_t$ when environmental stochasticity is enabled.
3. at each visual perception tick, [embodied-pixel-vla](../components/embodied-pixel-vla.md) renders offscreen pure-pixel wrist and head RGB frames (`128x128`, zero HUD text) and sends them with noisy joint encoder readings to the WebGPU policy worker.
4. while the VLA worker computes its forward pass over actual wall-clock duration $\Delta t_{\text{infer}}$, physics keeps running; the fast inner feedback law $u_t = \bar{u}_t + K_t(\hat{x}_t - \bar{x}_t)$ from [ito-stochastic-control](../components/ito-stochastic-control.md) (or the cycle-accurate fixed-point law from [teleop-and-hardware-rtl](../components/teleop-and-hardware-rtl.md)) maintains balance and rejects disturbances.
5. when the VLA target or task cost update arrives, [ito-stochastic-control](../components/ito-stochastic-control.md) dispatches `4,096` parallel Itô SDE rollouts on WebGPU (or propagates the symbolic `.sel` Fokker–Planck / tube-iLQR Riccati recursion), updates the `2σ` belief tube $(\bar{x}_{0:H}, \Sigma_{0:H})$ and risk-sensitive feedback gains $K_{0:H}$, and renders the translucent uncertainty tube live in 3D.
6. if the user grabs a link in 3D ("kick test") or puts on a WebXR headset and raises both hands, [teleop-and-hardware-rtl](../components/teleop-and-hardware-rtl.md) smoothly injects the external wrench or hand-plane SE(3) command and updates the HUD attribution badge immediately.

## failure modes

- **webgpu unavailable in browser**: workbench falls back automatically to the Web Worker float64/float32 CPU solver with a reduced rollout batch (`128` MPPI paths + analytical `.sel` Fokker–Planck tube-iLQR) and displays `CPU FALLBACK` clearly in the HUD.
- **vla weights still streaming or lowering**: workbench runs immediately using the `STOCHASTIC MPPI REFLEX` or `HUMAN TELEOP` controller while chunked `safetensors` stream off-thread, showing an unmistakable progress pill and never freezing or graying out the 3D scene.
- **numerical blowup from extreme user kick or stiff contact**: symplectic/semi-implicit step clamps joint velocities and contact impulses to physical safety ceilings, logs a transient `SATURATED` badge on the phosphor scope, and never emits `NaN` into the scene graph.
