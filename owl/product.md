# orobotics

browser-native differentiable robotics simulator, pure-pixel vision-language-action testbed, and itô stochastic optimal control workbench whose articulated dynamics, contact Jacobians, stochastic belief tubes, and hardware motor reflexes are derived symbolically from selection calculus.

## components

- [articulated-dynamics](components/articulated-dynamics.md) - urdf and mjcf kinematic tree loader, symbolic forward and inverse dynamics, and differentiable frictional contact in `.sel`
- [ito-stochastic-control](components/ito-stochastic-control.md) - itô sde actuator and terrain disturbance models, fokker-planck covariance propagation, path-integral mppi, and risk-sensitive hjb control
- [embodied-pixel-vla](components/embodied-pixel-vla.md) - pure-pixel wrist and stereo head rgb cameras, real-time inference-latency physics coupling, and in-browser webgpu vla policies lowered via `hf2sel`
- [teleop-and-hardware-rtl](components/teleop-and-hardware-rtl.md) - desktop and webxr hand-tracking teleoperation, trajectory demonstration recording, and `sel2rtl` fixed-point verilog motor-reflex synthesis
- [robotics-workbench](components/robotics-workbench.md) - zero-backend 3d viewport, stochastic belief-tube overlay, aria kinematic graph, and live torque-energy telemetry scope

## behaviors

- [embodied-rollout-and-control](behaviors/embodied-rollout-and-control.md) - perceiving pure camera pixels under wall-clock physics, planning across 4,096 stochastic itô rollouts on webgpu, and driving joint torques
- [differential-verification](behaviors/differential-verification.md) - holding kinematics, analytical Jacobians, contact impulses, itô covariance evolution, and rtl motor reflexes against mujoco and pinocchio

## constraints

see [constraints.md](constraints.md)
