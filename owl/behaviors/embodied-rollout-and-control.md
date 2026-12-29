# embodied-rollout-and-control

cooperative real-time loop linking pure-pixel camera perception, `4,096`-path WebGPU Itô stochastic tube planning, cyclic manipulation state machines, and `1 kHz` local reflex torques against a live wall-clock physics engine.

## flow

1. user selects an embodiment and stochastic task preset (such as cyclic 6-DOF parallel-jaw pick-and-place under slip gusts or quadruped traversal over noisy terrain) in [robotics-workbench](../components/robotics-workbench.md).
2. [articulated-dynamics](../components/articulated-dynamics.md) steps true physical state `(q_t, v_t)` continuously at `500–1,000 Hz` on the wall clock, injecting Itô Wiener disturbance increments when environmental noise is active.
3. at each visual perception tick, [embodied-pixel-vla](../components/embodied-pixel-vla.md) renders offscreen pure-pixel wrist and head RGB frames (`128x128`, zero HUD overlays) and dispatches them with noisy joint encoder readings to the policy worker.
4. while the visual policy computes over real wall-clock duration, physics continues advancing; the `1 kHz` local feedback law from [ito-stochastic-control](../components/ito-stochastic-control.md) (or the fixed-point hardware reflex law from [teleop-and-hardware-rtl](../components/teleop-and-hardware-rtl.md)) tracks the active belief tube and rejects external kicks.
5. on each planning update, [ito-stochastic-control](../components/ito-stochastic-control.md) evaluates `4,096` parallel Itô SDE rollouts on WebGPU alongside Fokker–Planck covariance propagation, updates the nominal trajectory, `2σ` uncertainty ellipsoids, and risk-sensitive feedback gains, and renders the translucent belief tube in 3d.
6. if the user drags a link in 3d or raises both hands in WebXR, [teleop-and-hardware-rtl](../components/teleop-and-hardware-rtl.md) injects the external impulse or hand-plane `SE(3)` pose and updates the control attribution badge immediately.

## failure modes

- webgpu unavailable in browser: workbench falls back automatically to float64/float32 CPU worker execution (`128` MPPI rollouts paired with analytical `.sel` Fokker–Planck tube-`iLQR`) and badges the status bar `CPU FALLBACK`.
- policy weights still streaming: workbench runs immediately under stochastic MPPI reflex or human teleoperation while chunked `safetensors` load off-thread, never blocking or graying out the 3d viewport.
- extreme user impulse or stiff contact spike: integrator clamps joint velocities and contact impulses to physical safety ceilings, flags saturation on the phosphor scope, and prevents `NaN` propagation into the scene graph.
