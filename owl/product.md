# orobotics

browser-native differentiable robotics simulator, pure-pixel vision-language-action testbed, and itô stochastic optimal control workbench whose articulated dynamics, contact jacobians, stochastic belief tubes, and hardware motor reflexes are derived symbolically from selection calculus.

## components

- [articulated-dynamics](components/articulated-dynamics.md) - urdf and mjcf kinematic tree loader, symbolic forward and inverse dynamics, and differentiable frictional contact
- [ito-stochastic-control](components/ito-stochastic-control.md) - itô sde actuator and terrain disturbance models, fokker-planck covariance propagation, path-integral mppi, and risk-sensitive feedback
- [embodied-pixel-vla](components/embodied-pixel-vla.md) - pure-pixel wrist and head rgb cameras, wall-clock inference-latency physics coupling, and in-browser webgpu visuomotor policies
- [teleop-and-hardware-rtl](components/teleop-and-hardware-rtl.md) - desktop and webxr hand-tracking teleoperation, demonstration recording, and fixed-point verilog motor-reflex synthesis
- [robotics-workbench](components/robotics-workbench.md) - zero-backend 3d arena, stochastic belief-tube overlay, accessible kinematic tree, and torque-energy telemetry scope

## behaviors

- [embodied-rollout-and-control](behaviors/embodied-rollout-and-control.md) - perceiving pure camera pixels under wall-clock physics, planning across 4,096 stochastic itô rollouts on webgpu, and driving joint torques
- [differential-verification](behaviors/differential-verification.md) - holding kinematics, analytical jacobians, contact impulses, itô covariance evolution, and rtl motor reflexes against mujoco, pinocchio, and iverilog

## constraints

see [constraints.md](constraints.md)
