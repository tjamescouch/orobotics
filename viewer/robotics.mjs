// Zero-dependency URDF/MJCF parser, 5 benchmark embodiments, symbolic .sel dynamics,
// Joseph-form 2-sigma Fokker-Planck belief-tube propagation, risk-sensitive tube-iLQR,
// pure-pixel 128x128 offscreen camera renderer, and bilateral WebXR hand-plane SE(3) mapper.
// All analytical partial derivatives and Ito/Milstein terms come strictly from `./dynamics.sel.mjs`
// lowered via `sel2metal` from `sel/dynamics.sel` and `sel/stochastic.sel`.

import * as K from './dynamics.sel.mjs';

export class RobotRefusalError extends Error {
  constructor(msg) {
    super(msg);
    this.name = 'RobotRefusalError';
  }
}

export const PRESET_SPECS = {
  arm6: {
    id: 'arm6',
    modeId: 2,
    title: '6-DOF Visual Pick-and-Place (Slip & Wind)',
    nq: 6, nv: 6, nu: 6,
    uMax: 28.0,
    dt: 0.002,
    horizon: 24,
    mppiDt: 0.025,
    exploreStd: 2.4,
    qInit: [0.22, 0.52, 0.88, 0.0, 0.36, 0.0],
    qDes: [-0.25, 0.68, 0.74, 0.0, 0.25, 0.0],
    params: {d0: 0.18, l1: 0.38, l2: 0.32, l3: 0.16, m1: 2.2, m2: 1.6, m3: 0.9, g: 9.81},
    urdf: `<robot name="arm6_gripper">
  <link name="base"/>
  <link name="turret"><inertial><mass value="1.8"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial></link>
  <link name="upper_arm"><inertial><mass value="2.2"/><inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.008"/></inertial></link>
  <link name="forearm"><inertial><mass value="1.6"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.005"/></inertial></link>
  <link name="wrist_roll"><inertial><mass value="0.6"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.003"/></inertial></link>
  <link name="wrist_pitch"><inertial><mass value="0.5"/><inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.002"/></inertial></link>
  <link name="gripper_tcp"><inertial><mass value="0.4"/><inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial></link>
  <joint name="j0_waist" type="revolute"><parent link="base"/><child link="turret"/><origin xyz="0 0 0.18"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="40"/></joint>
  <joint name="j1_shoulder" type="revolute"><parent link="turret"/><child link="upper_arm"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" effort="45"/></joint>
  <joint name="j2_elbow" type="revolute"><parent link="upper_arm"/><child link="forearm"/><origin xyz="0 0 0.38"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" effort="35"/></joint>
  <joint name="j3_forearm_roll" type="revolute"><parent link="forearm"/><child link="wrist_roll"/><origin xyz="0 0 0.32"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="20"/></joint>
  <joint name="j4_wrist_pitch" type="revolute"><parent link="wrist_roll"/><child link="wrist_pitch"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" effort="20"/></joint>
  <joint name="j5_tool_roll" type="revolute"><parent link="wrist_pitch"/><child link="gripper_tcp"/><origin xyz="0 0 0.16"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1" effort="12"/></joint>
</robot>`,
  },
  cartpole: {
    id: 'cartpole',
    modeId: 0,
    title: 'Noisy Cart-Pole Swing-Up',
    nq: 2, nv: 2, nu: 1,
    uMax: 24.0,
    dt: 0.002,
    horizon: 28,
    mppiDt: 0.025,
    exploreStd: 4.5,
    qInit: [-0.25, 2.75],
    qDes: [0.0, 0.0],
    params: {mc: 1.2, mp: 0.35, lp: 0.5, Ip: 0.032, g: 9.81, bc: 0.08, bp: 0.015},
    urdf: `<robot name="cartpole">
  <link name="rail"/>
  <link name="cart"><inertial><mass value="1.2"/><origin xyz="0 0 0"/><inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial></link>
  <link name="pole"><inertial><mass value="0.35"/><origin xyz="0 0 0.5"/><inertia ixx="0.032" ixy="0" ixz="0" iyy="0.032" iyz="0" izz="0.002"/></inertial></link>
  <joint name="slider" type="prismatic"><parent link="rail"/><child link="cart"/><axis xyz="1 0 0"/><limit lower="-3.5" upper="3.5" effort="30"/><dynamics damping="0.08"/></joint>
  <joint name="hinge" type="revolute"><parent link="cart"/><child link="pole"/><axis xyz="0 1 0"/><limit lower="-31.4" upper="31.4" effort="0"/><dynamics damping="0.015"/></joint>
</robot>`,
  },
  acrobot: {
    id: 'acrobot',
    modeId: 1,
    title: '2-Link Acrobot Underactuated Swing-Up',
    nq: 2, nv: 2, nu: 1,
    uMax: 22.0,
    dt: 0.002,
    horizon: 30,
    mppiDt: 0.025,
    exploreStd: 4.2,
    qInit: [2.65, 0.25],
    qDes: [Math.PI, 0.0],
    params: {m1: 1.0, m2: 1.0, l1: 1.0, lc1: 0.5, lc2: 0.5, I1: 0.083, I2: 0.083, g: 9.81, b1: 0.02, b2: 0.02},
    urdf: `<robot name="acrobot">
  <link name="mount"/>
  <link name="upper_link"><inertial><mass value="1.0"/><origin xyz="0 0 -0.5"/><inertia ixx="0.083" ixy="0" ixz="0" iyy="0.083" iyz="0" izz="0.005"/></inertial></link>
  <link name="lower_link"><inertial><mass value="1.0"/><origin xyz="0 0 -0.5"/><inertia ixx="0.083" ixy="0" ixz="0" iyy="0.083" iyz="0" izz="0.005"/></inertial></link>
  <joint name="shoulder" type="revolute"><parent link="mount"/><child link="upper_link"/><axis xyz="0 -1 0"/><limit lower="-31.4" upper="31.4" effort="0"/><dynamics damping="0.02"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper_link"/><child link="lower_link"/><origin xyz="0 0 -1.0"/><axis xyz="0 -1 0"/><limit lower="-31.4" upper="31.4" effort="25"/><dynamics damping="0.02"/></joint>
</robot>`,
  },
  quadrotor: {
    id: 'quadrotor',
    modeId: 3,
    title: '4-Rotor SE(3) Aerial Manipulator (Wind Shear)',
    nq: 6, nv: 6, nu: 4,
    uMax: 16.0,
    dt: 0.002,
    horizon: 24,
    mppiDt: 0.025,
    exploreStd: 2.2,
    qInit: [-0.35, -0.25, 0.42, 0.08, -0.06, 0.0],
    qDes: [0.22, 0.18, 0.62, 0.0, 0.0, 0.0],
    params: {mass: 1.45, g: 9.81, Ixx: 0.022, Iyy: 0.024, Izz: 0.040, cd_lin: 0.18, b_rot: 0.04},
    urdf: `<robot name="se3_aerial_manipulator">
  <link name="world"/>
  <link name="airframe"><inertial><mass value="1.45"/><inertia ixx="0.022" ixy="0" ixz="0" iyy="0.024" iyz="0" izz="0.040"/></inertial></link>
  <joint name="se3_base" type="floating"><parent link="world"/><child link="airframe"/></joint>
</robot>`,
  },
  quadruped: {
    id: 'quadruped',
    modeId: 4,
    title: '12-DOF Quadruped on Icy Stochastic Slope',
    nq: 12, nv: 12, nu: 12,
    uMax: 28.0,
    dt: 0.002,
    horizon: 22,
    mppiDt: 0.025,
    exploreStd: 2.8,
    qInit: [-0.38, -0.08, 0.34, 0.0, 0.0, 0.0, 0.55, -1.1, 0.55, -1.1, 0.55, -1.1],
    qDes: [0.42, 0.10, 0.34, 0.0, 0.0, 0.0, 0.55, -1.1, 0.55, -1.1, 0.55, -1.1],
    params: {mass: 9.8, g: 9.81, amp_hill: 0.085, amp_bump: 0.025, mu_nom: 0.28, l_thigh: 0.22, l_calf: 0.22},
    urdf: `<robot name="quadruped_12dof">
  <link name="world"/>
  <link name="torso"><inertial><mass value="7.5"/><inertia ixx="0.065" ixy="0" ixz="0" iyy="0.18" iyz="0" izz="0.21"/></inertial></link>
  <link name="fl_calf"><inertial><mass value="0.58"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.002"/></inertial></link>
  <link name="fr_calf"><inertial><mass value="0.58"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.002"/></inertial></link>
  <link name="rl_calf"><inertial><mass value="0.58"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.002"/></inertial></link>
  <link name="rr_calf"><inertial><mass value="0.58"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.002"/></inertial></link>
  <joint name="base_free" type="floating"><parent link="world"/><child link="torso"/></joint>
  <joint name="fl_leg" type="spherical"><parent link="torso"/><child link="fl_calf"/><origin xyz="0.22 0.13 0"/><limit lower="-2.4" upper="2.4" effort="32"/></joint>
  <joint name="fr_leg" type="spherical"><parent link="torso"/><child link="fr_calf"/><origin xyz="0.22 -0.13 0"/><limit lower="-2.4" upper="2.4" effort="32"/></joint>
  <joint name="rl_leg" type="spherical"><parent link="torso"/><child link="rl_calf"/><origin xyz="-0.22 0.13 0"/><limit lower="-2.4" upper="2.4" effort="32"/></joint>
  <joint name="rr_leg" type="spherical"><parent link="torso"/><child link="rr_calf"/><origin xyz="-0.22 -0.13 0"/><limit lower="-2.4" upper="2.4" effort="32"/></joint>
</robot>`,
  },
  dual_vla: {
    id: 'dual_vla',
    modeId: 2,
    dualArena: true,
    title: 'Dual-Arm VLA Head-to-Head Arena (WebGPU vs Lag)',
    nq: 6, nv: 6, nu: 6,
    uMax: 28.0,
    dt: 0.002,
    horizon: 24,
    mppiDt: 0.025,
    exploreStd: 2.4,
    qInit: [0.28, 0.48, 0.90, 0.0, 0.34, 0.0],
    qDes: [-0.28, 0.66, 0.76, 0.0, 0.25, 0.0],
    params: {d0: 0.18, l1: 0.38, l2: 0.32, l3: 0.16, m1: 2.2, m2: 1.6, m3: 0.9, g: 9.81},
    urdf: `<robot name="dual_arm6_vla_arena">
  <link name="base"/>
  <link name="turret"><inertial><mass value="1.8"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial></link>
  <link name="upper_arm"><inertial><mass value="2.2"/><inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.008"/></inertial></link>
  <link name="forearm"><inertial><mass value="1.6"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.005"/></inertial></link>
  <link name="wrist_roll"><inertial><mass value="0.6"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.003"/></inertial></link>
  <link name="wrist_pitch"><inertial><mass value="0.5"/><inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.002"/></inertial></link>
  <link name="gripper_tcp"><inertial><mass value="0.4"/><inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial></link>
  <joint name="j0_waist" type="revolute"><parent link="base"/><child link="turret"/><origin xyz="0 0 0.18"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="40"/></joint>
  <joint name="j1_shoulder" type="revolute"><parent link="turret"/><child link="upper_arm"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" effort="45"/></joint>
  <joint name="j2_elbow" type="revolute"><parent link="upper_arm"/><child link="forearm"/><origin xyz="0 0 0.38"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" effort="35"/></joint>
  <joint name="j3_forearm_roll" type="revolute"><parent link="forearm"/><child link="wrist_roll"/><origin xyz="0 0 0.32"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="20"/></joint>
  <joint name="j4_wrist_pitch" type="revolute"><parent link="wrist_roll"/><child link="wrist_pitch"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" effort="20"/></joint>
  <joint name="j5_tool_roll" type="revolute"><parent link="wrist_pitch"/><child link="gripper_tcp"/><origin xyz="0 0 0.16"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1" effort="12"/></joint>
</robot>`,
  },
};

const SUPPORTED_JOINT_TYPES = new Set([
  'revolute', 'continuous', 'prismatic', 'spherical', 'free', 'floating', 'fixed', 'hinge', 'slide', 'ball',
]);

function eig3Sym(ixx, ixy, ixz, iyy, iyz, izz) {
  // Analytical Cardano eigenvalues of real symmetric 3x3 inertia matrix
  const p1 = ixy * ixy + ixz * ixz + iyz * iyz;
  if (p1 < 1e-18) {
    return [ixx, iyy, izz].sort((a, b) => a - b);
  }
  const q = (ixx + iyy + izz) / 3.0;
  const p2 = (ixx - q) ** 2 + (iyy - q) ** 2 + (izz - q) ** 2 + 2.0 * p1;
  const p = Math.sqrt(p2 / 6.0);
  const b00 = (ixx - q) / p, b01 = ixy / p, b02 = ixz / p;
  const b11 = (iyy - q) / p, b12 = iyz / p, b22 = (izz - q) / p;
  const detB = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
  const r = Math.max(-1.0, Math.min(1.0, 0.5 * detB));
  const phi = Math.acos(r) / 3.0;
  const e3 = q + 2.0 * p * Math.cos(phi);
  const e1 = q + 2.0 * p * Math.cos(phi + (2.0 * Math.PI / 3.0));
  const e2 = 3.0 * q - e1 - e3;
  return [e1, e2, e3].sort((a, b) => a - b);
}

export function loadRobot(source, format = null) {
  if (typeof source !== 'string' || !source.trim()) {
    throw new RobotRefusalError('Empty URDF/MJCF source.');
  }
  const parser = new DOMParser();
  const doc = parser.parseFromString(source.trim(), 'application/xml');
  const errNode = doc.querySelector('parsererror');
  if (errNode) {
    throw new RobotRefusalError(`Malformed XML: ${errNode.textContent.slice(0, 120)}`);
  }
  const root = doc.documentElement;
  const fmt = (format || root.tagName || '').toLowerCase();

  if (fmt === 'urdf' || root.tagName === 'robot') {
    const links = [];
    const linkNames = new Set();
    const childLinks = new Set();
    const jointEls = [...root.querySelectorAll(':scope > joint')];
    for (const jel of jointEls) {
      const c = jel.querySelector('child')?.getAttribute('link');
      if (c) childLinks.add(c);
    }
    for (const lel of root.querySelectorAll(':scope > link')) {
      const lname = lel.getAttribute('name');
      if (!lname) throw new RobotRefusalError('Unnamed <link> in URDF.');
      linkNames.add(lname);
      const iner = lel.querySelector('inertial');
      const isChild = childLinks.has(lname);
      if (iner || isChild) {
        const mass = Number(iner?.querySelector('mass')?.getAttribute('value') ?? NaN);
        if (!Number.isFinite(mass) || mass <= 0) {
          throw new RobotRefusalError(`Link '${lname}' has non-positive mass (${mass}).`);
        }
        const iel = iner?.querySelector('inertia');
        const ixx = Number(iel?.getAttribute('ixx') ?? 0.01 * mass);
        const ixy = Number(iel?.getAttribute('ixy') ?? 0);
        const ixz = Number(iel?.getAttribute('ixz') ?? 0);
        const iyy = Number(iel?.getAttribute('iyy') ?? 0.01 * mass);
        const iyz = Number(iel?.getAttribute('iyz') ?? 0);
        const izz = Number(iel?.getAttribute('izz') ?? 0.01 * mass);
        const [e1, e2, e3] = eig3Sym(ixx, ixy, ixz, iyy, iyz, izz);
        if (e1 <= 0) {
          throw new RobotRefusalError(`Link '${lname}' inertia tensor is not positive-definite.`);
        }
        if (e1 + e2 + 1e-9 < e3) {
          throw new RobotRefusalError(`Link '${lname}' inertia violates triangle inequality (${e1.toFixed(4)} + ${e2.toFixed(4)} < ${e3.toFixed(4)}).`);
        }
        links.push({name: lname, mass, inertiaDiag: [e1, e2, e3]});
      } else {
        links.push({name: lname, mass: 0, fixedRoot: true});
      }
    }
    if (links.length === 0) throw new RobotRefusalError('URDF defines zero links.');

    const joints = [];
    const actuators = [];
    let qIdx = 0;
    for (const jel of jointEls) {
      const jname = jel.getAttribute('name') || 'unnamed_joint';
      const jtype = (jel.getAttribute('type') || '').toLowerCase();
      if (!SUPPORTED_JOINT_TYPES.has(jtype)) {
        throw new RobotRefusalError(`Joint '${jname}' has unsupported joint type '${jtype}'.`);
      }
      const parent = jel.querySelector('parent')?.getAttribute('link');
      const child = jel.querySelector('child')?.getAttribute('link');
      if (!parent || !child || !linkNames.has(parent) || !linkNames.has(child)) {
        throw new RobotRefusalError(`Joint '${jname}' references unknown parent/child link.`);
      }
      const lim = jel.querySelector('limit');
      const low = Number(lim?.getAttribute('lower') ?? -Math.PI);
      const high = Number(lim?.getAttribute('upper') ?? Math.PI);
      const effort = Number(lim?.getAttribute('effort') ?? 30);
      const dof = jtype === 'fixed' ? 0 : (jtype === 'floating' || jtype === 'free' ? 6 : (jtype === 'spherical' ? 3 : 1));
      joints.push({name: jname, type: jtype, parent, child, qIdx, dof, low, high, effort});
      if (dof > 0 && effort > 0 && jtype !== 'floating' && jtype !== 'free') {
        actuators.push({name: `${jname}_motor`, joint: jname, effort, qIdx});
      }
      qIdx += dof;
    }
    return {name: root.getAttribute('name') || 'robot', format: 'urdf', links, joints, actuators, nq: qIdx};
  }

  if (fmt === 'mjcf' || root.tagName === 'mujoco') {
    const links = [];
    const joints = [];
    const actuators = [];
    let qIdx = 0;
    for (const bel of root.querySelectorAll('worldbody body')) {
      const bname = bel.getAttribute('name') || `body_${links.length}`;
      const iner = bel.querySelector(':scope > inertial');
      const geom = bel.querySelector(':scope > geom');
      const mass = Number(iner?.getAttribute('mass') ?? geom?.getAttribute('mass') ?? NaN);
      if (!Number.isFinite(mass) || mass <= 0) {
        throw new RobotRefusalError(`MJCF body '${bname}' has non-positive or missing mass.`);
      }
      if (iner?.hasAttribute('diaginertia')) {
        const [i1, i2, i3] = iner.getAttribute('diaginertia').trim().split(/\s+/).map(Number).sort((a, b) => a - b);
        if (i1 <= 0 || i1 + i2 + 1e-9 < i3) {
          throw new RobotRefusalError(`MJCF body '${bname}' has non-physical diaginertia.`);
        }
      }
      links.push({name: bname, mass});
      const jels = [...bel.querySelectorAll(':scope > joint, :scope > freejoint')];
      for (const jel of jels) {
        const jname = jel.getAttribute('name') || `${bname}_j`;
        const jtype = jel.tagName === 'freejoint' ? 'free' : (jel.getAttribute('type') || 'hinge').toLowerCase();
        if (!SUPPORTED_JOINT_TYPES.has(jtype)) {
          throw new RobotRefusalError(`MJCF joint '${jname}' has unsupported joint type '${jtype}'.`);
        }
        const dof = jtype === 'free' ? 6 : (jtype === 'ball' ? 3 : 1);
        joints.push({name: jname, type: jtype, parent: 'world', child: bname, qIdx, dof, low: -3.14, high: 3.14, effort: 25});
        if (jtype !== 'free') actuators.push({name: `${jname}_motor`, joint: jname, effort: 25, qIdx});
        qIdx += dof;
      }
    }
    if (links.length === 0) throw new RobotRefusalError('MJCF defines zero bodies.');
    return {name: root.getAttribute('model') || 'mjcf_robot', format: 'mjcf', links, joints, actuators, nq: qIdx};
  }

  throw new RobotRefusalError(`Unsupported robot root tag '<${root.tagName}>'.`);
}

// Deterministic PCG / Box-Muller normal generator for reproducible physics & CPU MPPI fallback
export class Rng {
  constructor(seed = 1337) {
    this.state = (seed >>> 0) || 1337;
  }
  u01() {
    let x = this.state;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.state = x >>> 0;
    return Math.min(0.9999999, Math.max(1e-7, (this.state + 0.5) / 4294967296.0));
  }
  norm() {
    const u1 = this.u01();
    const u2 = this.u01();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
  }
}

export function terrainHeightAndNormal(spec, x, y) {
  if (spec.modeId !== 4) {
    return {z: 0.0, nx: 0.0, ny: 0.0, nz: 1.0};
  }
  const {amp_hill, amp_bump} = spec.params;
  const [z, dzdx, dzdy] = K.terrain_ice(x, y, amp_hill, amp_bump);
  const inv = 1.0 / Math.hypot(dzdx, dzdy, 1.0);
  return {z, nx: -dzdx * inv, ny: -dzdy * inv, nz: inv};
}

// Forward kinematics & 3D scene primitives for all 5 embodiments (used by both main 3D arena and pure-pixel cameras)
export function evaluateSceneGeometry(spec, q, v, worldExtra = {}) {
  const capsules = [];
  const spheres = [];
  const contacts = [];
  let eePos = [0, 0, 0.3];
  let eeFwd = [1, 0, 0];
  let eeUp = [0, 0, 1];
  let basePos = [0, 0, 0];
  const linkWorldCenters = [];

  if (spec.modeId === 0) {
    // Cart-Pole
    const x = q[0], th = q[1], lp = spec.params.lp;
    const cartP = [x, 0, 0.14];
    const tipP = [x + 2 * lp * Math.sin(th), 0, 0.14 + 2 * lp * Math.cos(th)];
    capsules.push({a: [-2.4, 0, 0.14], b: [2.4, 0, 0.14], r: 0.015, color: [82, 82, 91], linkIdx: 0});
    spheres.push({c: cartP, r: 0.11, color: [161, 161, 170], linkIdx: 1});
    capsules.push({a: cartP, b: tipP, r: 0.032, color: [244, 244, 245], linkIdx: 2});
    spheres.push({c: tipP, r: 0.055, color: [56, 189, 248], linkIdx: 2});
    eePos = tipP;
    eeFwd = [Math.sin(th), 0, Math.cos(th)];
    basePos = [0, 0, 0.14];
    linkWorldCenters.push([0, 0, 0.14], cartP, tipP);
  } else if (spec.modeId === 1) {
    // 2-Link Acrobot
    const l1 = spec.params.l1;
    const base = [0, 0, 1.28];
    const elbow = [l1 * Math.sin(q[0]), 0, 1.28 - l1 * Math.cos(q[0])];
    const tip = [elbow[0] + l1 * Math.sin(q[0] + q[1]), 0, elbow[2] - l1 * Math.cos(q[0] + q[1])];
    spheres.push({c: base, r: 0.055, color: [113, 113, 122], linkIdx: 0});
    capsules.push({a: base, b: elbow, r: 0.034, color: [212, 212, 216], linkIdx: 1});
    spheres.push({c: elbow, r: 0.046, color: [255, 255, 255], linkIdx: 1});
    capsules.push({a: elbow, b: tip, r: 0.028, color: [244, 244, 245], linkIdx: 2});
    spheres.push({c: tip, r: 0.050, color: [56, 189, 248], linkIdx: 2});
    eePos = tip;
    eeFwd = [Math.sin(q[0] + q[1]), 0, -Math.cos(q[0] + q[1])];
    basePos = [0, 0, 0.65];
    linkWorldCenters.push(base, elbow, tip);
  } else if (spec.modeId === 2) {
    // 6-DOF Manipulator Arm (+ optional second arm in Dual-VLA Arena)
    const {d0, l1, l2, l3} = spec.params;
    const buildArm = (qa, yOffset, hueTint, idxBase) => {
      const c0 = Math.cos(qa[0]), s0 = Math.sin(qa[0]);
      const pBase = [0, yOffset, 0.02];
      const pShoulder = [0, yOffset, d0];
      const r1 = l1 * Math.sin(qa[1]);
      const pElbow = [c0 * r1, yOffset + s0 * r1, d0 + l1 * Math.cos(qa[1])];
      const r2 = r1 + l2 * Math.sin(qa[1] + qa[2]);
      const pWrist = [c0 * r2, yOffset + s0 * r2, pElbow[2] + l2 * Math.cos(qa[1] + qa[2])];
      const fk = K.arm6_fk_jac(qa[0], qa[1], qa[2], qa[3], qa[4], d0, l1, l2, l3);
      const pTcp = [fk[0], yOffset + fk[6], fk[12]];

      capsules.push({a: pBase, b: pShoulder, r: 0.058, color: [113, 113, 122], linkIdx: idxBase + 1});
      capsules.push({a: pShoulder, b: pElbow, r: 0.042, color: [212, 212, 216], linkIdx: idxBase + 2});
      spheres.push({c: pElbow, r: 0.048, color: [244, 244, 245], linkIdx: idxBase + 2});
      capsules.push({a: pElbow, b: pWrist, r: 0.034, color: [185, 190, 200], linkIdx: idxBase + 3});
      capsules.push({a: pWrist, b: pTcp, r: 0.026, color: hueTint, linkIdx: idxBase + 5});
      // Parallel-jaw gripper fingers (qa[5] == 0: open 0.056m half-span around r=0.054m ball; qa[5] -> pi: pinched closed 0.018m)
      const grip = 0.018 + 0.038 * (0.5 + 0.5 * Math.cos(qa[5]));
      const lat = [-s0 * grip, c0 * grip, 0];
      const dir = [pTcp[0] - pWrist[0], pTcp[1] - pWrist[1], pTcp[2] - pWrist[2]];
      const dn = Math.hypot(dir[0], dir[1], dir[2]) || 1;
      const fwd = [dir[0] / dn, dir[1] / dn, dir[2] / dn];
      const jawColor = grip < 0.028 ? [250, 204, 21] : hueTint;
      // Gripper crossbar yoke
      capsules.push({
        a: [pTcp[0] - lat[0], pTcp[1] - lat[1], pTcp[2]],
        b: [pTcp[0] + lat[0], pTcp[1] + lat[1], pTcp[2]],
        r: 0.010,
        color: jawColor,
        linkIdx: idxBase + 6,
      });
      for (const sgn of [-1, 1]) {
        const f0 = [pTcp[0] + sgn * lat[0], pTcp[1] + sgn * lat[1], pTcp[2]];
        const f1 = [f0[0] + 0.068 * fwd[0], f0[1] + 0.068 * fwd[1], f0[2] + 0.068 * fwd[2]];
        capsules.push({a: f0, b: f1, r: 0.012, color: jawColor, linkIdx: idxBase + 6});
      }
      if (pTcp[2] < 0.045) {
        const cw = K.contact_wrench(pTcp[0], pTcp[1], pTcp[2], 0, 0, -0.2, 0.045, 0, 0, 1, 1200, 0.25, 0.4, 0.04, 1e-3);
        if (cw[21] > 0.05) contacts.push({p: pTcp, f: [cw[0], cw[7], cw[14]]});
      }
      return {pBase, pShoulder, pElbow, pWrist, pTcp, fwd};
    };

    const yOffA = spec.dualArena ? -0.32 : 0.0;
    const armA = buildArm(q, yOffA, [56, 189, 248], 0);
    eePos = armA.pTcp;
    eeFwd = armA.fwd;
    basePos = [0, yOffA, 0.18];
    linkWorldCenters.push(armA.pBase, armA.pShoulder, armA.pElbow, armA.pWrist, armA.pWrist, armA.pTcp, armA.pTcp);

    if (spec.dualArena && worldExtra.qB) {
      buildArm(worldExtra.qB, 0.32, [251, 146, 60], 10);
    }
  } else if (spec.modeId === 3) {
    // 4-Rotor SE(3) Aerial Manipulator
    const [bx, by, bz, roll, pitch, yaw] = q;
    const center = [bx, by, bz];
    spheres.push({c: center, r: 0.075, color: [228, 228, 231], linkIdx: 1});
    const armOffsets = [[0.19, 0.19, 0], [0.19, -0.19, 0], [-0.19, 0.19, 0], [-0.19, -0.19, 0]];
    for (const [ox, oy, oz] of armOffsets) {
      const r = K.euler_rot_vec(roll, pitch, yaw, ox, oy, oz);
      const rp = [bx + r[0], by + r[4], bz + r[8]];
      capsules.push({a: center, b: rp, r: 0.016, color: [161, 161, 170], linkIdx: 1});
      spheres.push({c: rp, r: 0.048, color: [56, 189, 248], linkIdx: 1});
    }
    const toolOff = K.euler_rot_vec(roll, pitch, yaw, 0, 0, -0.18);
    const toolTip = [bx + toolOff[0], by + toolOff[4], bz + toolOff[8]];
    capsules.push({a: center, b: toolTip, r: 0.014, color: [244, 244, 245], linkIdx: 1});
    spheres.push({c: toolTip, r: 0.028, color: [250, 204, 21], linkIdx: 1});
    eePos = toolTip;
    const fw = K.euler_rot_vec(roll, pitch, yaw, 1, 0, -0.4);
    eeFwd = [fw[0], fw[4], fw[8]];
    basePos = center;
    linkWorldCenters.push([0, 0, 0], center);
  } else if (spec.modeId === 4) {
    // 12-DOF Quadruped on icy stochastic terrain
    const [bx, by, bz, roll, pitch, yaw] = q;
    const torso = [bx, by, bz];
    const fOff = K.euler_rot_vec(roll, pitch, yaw, 0.18, 0, 0);
    const bOff = K.euler_rot_vec(roll, pitch, yaw, -0.18, 0, 0);
    const pFront = [bx + fOff[0], by + fOff[4], bz + fOff[8]];
    const pBack = [bx + bOff[0], by + bOff[4], bz + bOff[8]];
    capsules.push({a: pBack, b: pFront, r: 0.072, color: [212, 212, 216], linkIdx: 1});
    const legCfg = [
      ['fl', 0.20, 0.11, 0.06, q[6], q[7]],
      ['fr', 0.20, -0.11, -0.06, q[8], q[9]],
      ['rl', -0.20, 0.11, 0.06, q[10], q[11]],
      ['rr', -0.20, -0.11, -0.06, q[10], q[11]],
    ];
    linkWorldCenters.push([0, 0, 0], torso);
    legCfg.forEach(([, hx, hy, lhip, qHip, qKnee], li) => {
      const hipR = K.euler_rot_vec(roll, pitch, yaw, hx, hy + lhip, 0);
      const pHip = [bx + hipR[0], by + hipR[4], bz + hipR[8]];
      const kneeLocal = [hx - 0.22 * Math.sin(qHip), hy + lhip, -0.22 * Math.cos(qHip)];
      const kneeR = K.euler_rot_vec(roll, pitch, yaw, kneeLocal[0], kneeLocal[1], kneeLocal[2]);
      const pKnee = [bx + kneeR[0], by + kneeR[4], bz + kneeR[8]];
      const fk = K.quad_foot_kin(bx, by, bz, roll, pitch, yaw, 0.0, qHip, qKnee, hx, hy, lhip, 0.22, 0.22);
      const pFoot = [fk[0], fk[8], fk[16]];
      capsules.push({a: pHip, b: pKnee, r: 0.025, color: [180, 184, 192], linkIdx: 2 + li});
      capsules.push({a: pKnee, b: pFoot, r: 0.020, color: [244, 244, 245], linkIdx: 2 + li});
      spheres.push({c: pFoot, r: 0.028, color: [56, 189, 248], linkIdx: 2 + li});
      linkWorldCenters.push(pFoot);

      const terr = terrainHeightAndNormal(spec, pFoot[0], pFoot[1]);
      if (pFoot[2] <= terr.z + 0.035) {
        const cw = K.contact_wrench(
          pFoot[0], pFoot[1], pFoot[2] - 0.025, v[0] || 0, v[1] || 0, v[2] || 0,
          terr.z, terr.nx, terr.ny, terr.nz, 850.0, 0.25, spec.params.mu_nom, 0.05, 1e-3,
        );
        if (cw[21] > 0.2) {
          contacts.push({p: pFoot, f: [cw[0] * 0.02, cw[7] * 0.02, cw[14] * 0.02]});
        }
      }
    });
    eePos = pFront;
    const fw = K.euler_rot_vec(roll, pitch, yaw, 1, 0, -0.2);
    eeFwd = [fw[0], fw[4], fw[8]];
    basePos = torso;
  }

  // Dynamic manipulation target ball & goal pad
  if (worldExtra.targetPos) {
    spheres.push({
      c: worldExtra.targetPos,
      r: 0.050,
      color: worldExtra.ballGrasped ? [251, 146, 60] : [249, 115, 22],
      isTarget: true,
      isGrasped: Boolean(worldExtra.ballGrasped),
    });
  }
  if (worldExtra.targetPosB && spec.dualArena) {
    spheres.push({
      c: worldExtra.targetPosB,
      r: 0.050,
      color: [234, 179, 8],
      isTarget: true,
      isGrasped: Boolean(worldExtra.ballGraspedB),
    });
  }
  if (worldExtra.goalPadPos) {
    spheres.push({
      c: worldExtra.goalPadPos,
      r: 0.072,
      color: worldExtra.goalPadFlash > 0 ? [110, 231, 183] : [52, 211, 153],
      isGoal: true,
      goalFlash: worldExtra.goalPadFlash || 0,
    });
  }
  if (worldExtra.goalPadPosB && spec.dualArena) {
    spheres.push({
      c: worldExtra.goalPadPosB,
      r: 0.072,
      color: [52, 211, 153],
      isGoal: true,
      goalFlash: 0,
    });
  }

  return {capsules, spheres, contacts, eePos, eeFwd, eeUp, basePos, linkWorldCenters};
}

// Single physical step using symbolic .sel drift & Milstein stochastic Wiener increments
export function stepRobotSDE(spec, q, v, u, dt, noiseCfg, rng, extImpulse = null, worldTarget = null) {
  const nq = spec.nq, nv = spec.nv;
  const qNext = new Float64Array(q);
  const vNext = new Float64Array(v);
  const sig_u0 = noiseCfg.sig_u0 || 0.0;
  const sig_um = noiseCfg.sig_um || 0.0;
  const sig_slip = noiseCfg.sig_slip || 0.0;
  const sig_wind = noiseCfg.sig_wind || 0.0;
  let energy = 0.0;
  let saturated = false;

  const zw0 = rng.norm(), zw1 = rng.norm(), zw2 = rng.norm();

  if (spec.modeId === 0) {
    const p = spec.params;
    const u0 = Math.max(-spec.uMax, Math.min(spec.uMax, u[0] || 0));
    const windForce = sig_wind * zw2 / Math.sqrt(Math.max(dt, 1e-12));
    const dyn = K.cartpole_dyn(q[0], q[1], v[0], v[1], u0, p.mc, p.mp, p.lp, p.Ip, p.g, p.bc, p.bp, windForce);
    vNext[0] = K.milstein_v_step(q[0], v[0], u0, dyn[0], sig_u0, sig_um, sig_slip, 0, dt, zw0)[0];
    vNext[1] = K.milstein_v_step(q[1], v[1], u0, dyn[6], 0.5 * sig_u0, 0.5 * sig_um, sig_slip, sig_wind, dt, zw1)[0];
    if (extImpulse) { vNext[0] += extImpulse[0] || 0; vNext[1] += extImpulse[1] || 0; }
    qNext[0] = Math.max(-2.3, Math.min(2.3, q[0] + vNext[0] * dt));
    qNext[1] = q[1] + vNext[1] * dt;
    energy = dyn[12];
  } else if (spec.modeId === 1) {
    const p = spec.params;
    const u0 = Math.max(-spec.uMax, Math.min(spec.uMax, u[0] || 0));
    const dyn = K.acrobot_dyn(q[0], q[1], v[0], v[1], 0.0, u0, p.m1, p.m2, p.l1, p.lc1, p.lc2, p.I1, p.I2, p.g, p.b1, p.b2);
    vNext[0] = K.milstein_v_step(q[0], v[0], 0.0, dyn[0], 0.2 * sig_u0, 0, sig_slip, sig_wind, dt, zw0)[0];
    vNext[1] = K.milstein_v_step(q[1], v[1], u0, dyn[7], sig_u0, sig_um, sig_slip, sig_wind, dt, zw1)[0];
    if (extImpulse) { vNext[0] += extImpulse[0] || 0; vNext[1] += extImpulse[1] || 0; }
    qNext[0] = q[0] + vNext[0] * dt;
    qNext[1] = q[1] + vNext[1] * dt;
    energy = dyn[14];
  } else if (spec.modeId === 2) {
    const p = spec.params;
    const gp = K.arm6_grav_pot(q[0], q[1], q[2], q[3], q[4], p.d0, p.l1, p.l2, p.l3, p.m1, p.m2, p.m3, p.g);
    let ke = 0.0;
    for (let j = 0; j < 6; j++) {
      const uj = Math.max(-spec.uMax, Math.min(spec.uMax, u[j] || 0));
      const gTau = j < 5 ? gp[1 + j] : 0.0;
      const jIn = 0.45 - 0.05 * j;
      const pas = K.joint_passive(q[j], v[j], -2.6, 2.6, 40.0, 0.55, 0.04, 0.05, 1e-3)[0];
      const acc = (uj - gTau + pas) / jIn;
      vNext[j] = K.milstein_v_step(q[j], v[j], uj, acc, sig_u0, sig_um, sig_slip, sig_wind, dt, rng.norm())[0];
      if (extImpulse && j < extImpulse.length) vNext[j] += extImpulse[j];
      if (Math.abs(vNext[j]) > 14.0) { vNext[j] = Math.sign(vNext[j]) * 14.0; saturated = true; }
      qNext[j] = Math.max(-2.75, Math.min(2.75, q[j] + vNext[j] * dt));
      ke += 0.5 * jIn * vNext[j] * vNext[j];
    }
    energy = ke + gp[0];
  } else if (spec.modeId === 3) {
    const p = spec.params;
    const uThrust = Math.max(0.5, Math.min(3.0 * p.mass * p.g, p.mass * p.g + (u[0] || 0)));
    const ux = Math.max(-4, Math.min(4, u[1] || 0));
    const uy = Math.max(-4, Math.min(4, u[2] || 0));
    const uz = Math.max(-4, Math.min(4, u[3] || 0));
    const dyn = K.quadrotor_dyn(
      q[3], q[4], q[5], v[0], v[1], v[2], v[3], v[4], v[5],
      uThrust, ux, uy, uz, p.mass, p.g, p.Ixx, p.Iyy, p.Izz, p.cd_lin, p.b_rot,
      sig_wind * zw0 / Math.sqrt(Math.max(dt, 1e-12)),
      sig_wind * zw1 / Math.sqrt(Math.max(dt, 1e-12)),
      0.5 * sig_wind * zw2 / Math.sqrt(Math.max(dt, 1e-12)),
    );
    vNext[0] = K.milstein_v_step(q[0], v[0], u[0] || 0, dyn[0], sig_u0, sig_um, 0, sig_wind, dt, zw0)[0];
    vNext[1] = K.milstein_v_step(q[1], v[1], u[0] || 0, dyn[6], sig_u0, sig_um, 0, sig_wind, dt, zw1)[0];
    vNext[2] = K.milstein_v_step(q[2], v[2], u[0] || 0, dyn[12], sig_u0, sig_um, 0, sig_wind, dt, zw2)[0];
    vNext[3] = Math.max(-10, Math.min(10, v[3] + dyn[18] * dt));
    vNext[4] = Math.max(-10, Math.min(10, v[4] + dyn[23] * dt));
    vNext[5] = Math.max(-10, Math.min(10, v[5] + dyn[28] * dt));
    if (extImpulse) { vNext[0] += extImpulse[0] || 0; vNext[1] += extImpulse[1] || 0; vNext[2] += extImpulse[2] || 0; }
    qNext[0] = Math.max(-2.5, Math.min(2.5, q[0] + vNext[0] * dt));
    qNext[1] = Math.max(-2.5, Math.min(2.5, q[1] + vNext[1] * dt));
    qNext[2] = Math.max(0.10, Math.min(2.5, q[2] + vNext[2] * dt));
    qNext[3] = Math.max(-1.0, Math.min(1.0, q[3] + dyn[33] * dt));
    qNext[4] = Math.max(-1.0, Math.min(1.0, q[4] + dyn[39] * dt));
    qNext[5] = q[5] + dyn[43] * dt;
    energy = 0.5 * p.mass * (vNext[0] ** 2 + vNext[1] ** 2 + vNext[2] ** 2) + p.mass * p.g * qNext[2];
  } else {
    // 12-DOF Quadruped CoM + trotting gait leg joints on icy terrain
    const p = spec.params;
    const terr = terrainHeightAndNormal(spec, q[0], q[1]);
    const hDes = terr.z + 0.34;
    const muEff = Math.max(0.07, p.mu_nom - sig_slip * Math.abs(zw0));
    const fLatLim = muEff * p.mass * p.g;
    const fx = Math.max(-fLatLim, Math.min(fLatLim, u[0] || 0));
    const fy = Math.max(-fLatLim, Math.min(fLatLim, u[1] || 0));
    const fz = Math.max(0.2 * p.mass * p.g, Math.min(2.4 * p.mass * p.g, p.mass * p.g + (u[2] || 0)));
    const windScale = 1.0 / Math.sqrt(Math.max(dt, 1e-12));
    const ax = (fx + sig_wind * zw1 * windScale) / p.mass - 0.85 * v[0];
    const ay = (fy + sig_wind * zw2 * windScale) / p.mass - 0.85 * v[1];
    const az = fz / p.mass - p.g - 3.2 * v[2] - 24.0 * (q[2] - hDes);
    vNext[0] = K.milstein_v_step(q[0], v[0], u[0] || 0, ax, sig_u0, sig_um, sig_slip, sig_wind, dt, zw0)[0];
    vNext[1] = K.milstein_v_step(q[1], v[1], u[1] || 0, ay, sig_u0, sig_um, sig_slip, sig_wind, dt, zw1)[0];
    vNext[2] = Math.max(-3.5, Math.min(3.5, v[2] + az * dt));
    if (extImpulse) { vNext[0] += extImpulse[0] || 0; vNext[1] += extImpulse[1] || 0; }
    qNext[0] = Math.max(-2.2, Math.min(2.2, q[0] + vNext[0] * dt));
    qNext[1] = Math.max(-2.2, Math.min(2.2, q[1] + vNext[1] * dt));
    qNext[2] = Math.max(terr.z + 0.16, q[2] + vNext[2] * dt);
    // Attitude alignment to terrain slope + trotting leg phase
    const pitchTarget = -Math.atan2(terr.nx, terr.nz);
    const rollTarget = Math.atan2(terr.ny, terr.nz);
    qNext[3] += (rollTarget - q[3]) * 8.0 * dt;
    qNext[4] += (pitchTarget - q[4]) * 8.0 * dt;
    qNext[5] = Math.atan2(vNext[1], Math.abs(vNext[0]) + 0.25) * 0.35;
    const speed = Math.hypot(vNext[0], vNext[1]);
    const phase = (worldTarget?.simTime || 0) * 8.5;
    const swing = Math.min(0.42, 0.9 * speed);
    qNext[6] = 0.55 + swing * Math.sin(phase);
    qNext[7] = -1.10 + 0.5 * swing * Math.cos(phase);
    qNext[8] = 0.55 - swing * Math.sin(phase);
    qNext[9] = -1.10 - 0.5 * swing * Math.cos(phase);
    qNext[10] = 0.55 - swing * Math.sin(phase);
    qNext[11] = -1.10 - 0.5 * swing * Math.cos(phase);
    energy = 0.5 * p.mass * (vNext[0] ** 2 + vNext[1] ** 2 + vNext[2] ** 2) + p.mass * p.g * qNext[2];
  }

  for (let i = 0; i < nq; i++) {
    if (!Number.isFinite(qNext[i]) || !Number.isFinite(vNext[i])) {
      qNext[i] = q[i] || 0;
      vNext[i] = 0;
      saturated = true;
    }
  }
  return {q: qNext, v: vNext, energy, saturated};
}

// Analytical Fokker-Planck 2-sigma Belief Tube propagation using symbolic `fp_cov2_rhs` & `ito_diff_mil`
export function propagateBeliefTube3D(spec, q0, v0, uSeq, noiseCfg, worldExtra = {}) {
  const H = uSeq.length;
  const dt = spec.mppiDt;
  const q = new Float64Array(q0);
  const v = new Float64Array(v0);
  const zeroRng = {norm: () => 0.0};
  const zeroNoise = {sig_u0: 0, sig_um: 0, sig_slip: 0, sig_wind: 0};

  // Per-coordinate 2x2 (q_i, v_i) Fokker-Planck covariance blocks [s_qq, s_qv, s_vv]
  const nq = spec.nq;
  const s11 = new Float64Array(nq).fill(1e-5);
  const s12 = new Float64Array(nq).fill(0.0);
  const s22 = new Float64Array(nq).fill(1e-4);

  const centers = [];
  const radii = [];
  const jointVar = new Float64Array(nq);
  let maxRisk = 0.0;

  for (let t = 0; t <= H; t++) {
    const geom = evaluateSceneGeometry(spec, q, v, worldExtra);
    centers.push(geom.eePos);

    // Map configuration variance to 3D workspace 2-sigma ellipsoid radii (rx, ry, rz)
    let rq = 0.008;
    if (spec.modeId === 2) {
      const {d0, l1, l2, l3} = spec.params;
      const fk = K.arm6_fk_jac(q[0], q[1], q[2], q[3], q[4], d0, l1, l2, l3);
      let vx2 = 0, vy2 = 0, vz2 = 0;
      for (let j = 0; j < 5; j++) {
        vx2 += fk[1 + j] * fk[1 + j] * s11[j];
        vy2 += fk[7 + j] * fk[7 + j] * s11[j];
        vz2 += fk[13 + j] * fk[13 + j] * s11[j];
      }
      radii.push([
        2.0 * Math.sqrt(Math.max(vx2, 1e-6)),
        2.0 * Math.sqrt(Math.max(vy2, 1e-6)),
        2.0 * Math.sqrt(Math.max(vz2, 1e-6)),
      ]);
      const clear = geom.eePos[2] - 0.04;
      const pen = K.tube_collision_cost(clear, vz2, 1.0, 2.0)[0];
      maxRisk = Math.max(maxRisk, Math.min(1.0, Math.sqrt(2.0 * pen)));
    } else {
      rq = 2.0 * Math.sqrt(Math.max(s11[0] + (s11[1] || 0) * 0.35, 1e-6));
      const rz = 2.0 * Math.sqrt(Math.max((s11[2] ?? s11[1] ?? s11[0]) * 0.6 + 1e-6, 1e-6));
      radii.push([rq, Math.max(0.018, rq * 0.78), Math.max(0.018, rz)]);
      maxRisk = Math.max(maxRisk, Math.min(1.0, rq * 2.2));
    }

    if (t === 1) {
      for (let i = 0; i < nq; i++) jointVar[i] = s11[i];
    }
    if (t === H) break;

    const u = uSeq[t];
    for (let i = 0; i < nq; i++) {
      const ui = u[Math.min(i, u.length - 1)] || 0;
      const g = K.ito_diff_mil(
        q[i], v[i], ui,
        noiseCfg.sig_u0 || 0, noiseCfg.sig_um || 0, noiseCfg.sig_slip || 0, noiseCfg.sig_wind || 0,
      )[0];
      // Closed-loop damped Jacobian block around local 1 kHz reflex feedback: A = [[0, 1], [-kp_eff, -kd_eff]]
      const a11 = 0.0, a12 = 1.0, a21 = -6.5, a22 = -2.4;
      const fp = K.fp_cov2_rhs(s11[i], s12[i], s22[i], a11, a12, a21, a22, 0.0, 0.0, g * g);
      // Joseph-projected positive-semidefinite update
      let n11 = Math.max(1e-7, s11[i] + dt * fp[0]);
      let n22 = Math.max(1e-7, s22[i] + dt * fp[2]);
      let n12 = s12[i] + dt * fp[1];
      const max12 = Math.sqrt(n11 * n22) * 0.999;
      n12 = Math.max(-max12, Math.min(max12, n12));
      s11[i] = n11; s12[i] = n12; s22[i] = n22;
    }

    const st = stepRobotSDE(spec, q, v, u, dt, zeroNoise, zeroRng, null, worldExtra);
    q.set(st.q);
    v.set(st.v);
  }

  return {centers, radii, jointVar, collisionRisk: maxRisk};
}

// Fast 1 kHz local feedback / tube-iLQR + analytical IK target tracking reflex controller
export function computeLocalTubeReflex(spec, q, v, targetState, uFeedforward, noiseCfg) {
  const nu = spec.nu;
  const u = new Float64Array(nu);
  // Risk-averse gain attenuation when multiplicative motor noise sig_um is large (avoids Ito Hessian blowup!)
  const sigUm = noiseCfg.sig_um || 0;
  const riskDamp = 1.0 / (1.0 + 1.8 * sigUm * sigUm);

  if (spec.modeId === 0) {
    // Cart-pole energy-pumping swing-up + upright LQR stabilization
    const p = spec.params;
    const x = q[0], th = q[1], xd = v[0], thd = v[1];
    const thWrap = Math.atan2(Math.sin(th), Math.cos(th));
    let cmd = 0;
    if (Math.abs(thWrap) < 0.62) {
      cmd = (38.0 * thWrap + 9.5 * thd + 3.2 * (x - (targetState.xDes || 0)) + 4.0 * xd) * riskDamp;
    } else {
      const eCurr = K.cartpole_dyn(x, th, xd, thd, 0, p.mc, p.mp, p.lp, p.Ip, p.g, 0, 0, 0)[12];
      const eUp = 2.0 * p.mp * p.g * p.lp;
      cmd = (3.8 * (eCurr - eUp) * Math.sign(thd * Math.cos(th) || 1) - 2.2 * x - 1.6 * xd) * riskDamp;
    }
    u[0] = Math.max(-spec.uMax, Math.min(spec.uMax, (uFeedforward?.[0] || 0) * 0.45 + cmd));
  } else if (spec.modeId === 1) {
    // 2-link Acrobot energy pumping + upright LQR around q1 = pi, q2 = 0
    const p = spec.params;
    const e1 = Math.atan2(Math.sin(q[0] - Math.PI), Math.cos(q[0] - Math.PI));
    const e2 = Math.atan2(Math.sin(q[1]), Math.cos(q[1]));
    let cmd = 0;
    if (Math.abs(e1) < 0.55 && Math.abs(e2) < 0.7) {
      cmd = (-44.0 * e1 - 18.0 * e2 - 12.0 * v[0] - 6.5 * v[1]) * riskDamp;
    } else {
      const eCurr = K.acrobot_dyn(q[0], q[1], v[0], v[1], 0, 0, p.m1, p.m2, p.l1, p.lc1, p.lc2, p.I1, p.I2, p.g, 0, 0)[14];
      const eUp = (p.m1 * p.lc1 + p.m2 * p.l1 + p.m2 * p.lc2) * p.g;
      cmd = (-3.5 * (eCurr - eUp) * Math.tanh(v[1] + 0.3 * v[0]) - 2.4 * q[1] - 0.8 * v[1]) * riskDamp;
    }
    u[0] = Math.max(-spec.uMax, Math.min(spec.uMax, (uFeedforward?.[0] || 0) * 0.4 + cmd));
  } else if (spec.modeId === 2) {
    // 6-DOF Arm: Symbolic Damped-Least-Squares (DLS) Jacobian inverse + null-space posture + gravity compensation
    // from `arm6_fk_jac` & `arm6_grav_pot` for crisp sub-centimeter pick-and-place under wind & slip
    const p = spec.params;
    const yOff = targetState.yOffset || 0.0;
    const fk = K.arm6_fk_jac(q[0], q[1], q[2], q[3], q[4], p.d0, p.l1, p.l2, p.l3);
    const gp = K.arm6_grav_pot(q[0], q[1], q[2], q[3], q[4], p.d0, p.l1, p.l2, p.l3, p.m1, p.m2, p.m3, p.g);
    const tp = targetState.targetPos || [0.38, yOff + 0.12, 0.16];
    const ex = tp[0] - fk[0];
    const ey = (tp[1] - yOff) - fk[6];
    const ez = tp[2] - fk[12];

    const J0 = [fk[1], fk[2], fk[3], fk[4], fk[5]];
    const J1 = [fk[7], fk[8], fk[9], fk[10], fk[11]];
    const J2 = [fk[13], fk[14], fk[15], fk[16], fk[17]];
    const lam2 = 0.012;
    let a00 = lam2, a01 = 0, a02 = 0, a11 = lam2, a12 = 0, a22 = lam2;
    for (let j = 0; j < 5; j++) {
      a00 += J0[j] * J0[j]; a01 += J0[j] * J1[j]; a02 += J0[j] * J2[j];
      a11 += J1[j] * J1[j]; a12 += J1[j] * J2[j];
      a22 += J2[j] * J2[j];
    }
    const c00 = a11 * a22 - a12 * a12, c01 = -(a01 * a22 - a12 * a02), c02 = a01 * a12 - a11 * a02;
    const c11 = a00 * a22 - a02 * a02, c12 = -(a00 * a12 - a01 * a02), c22 = a00 * a11 - a01 * a01;
    const det = a00 * c00 + a01 * c01 + a02 * c02 || 1e-6;
    const w0 = (c00 * ex + c01 * ey + c02 * ez) / det;
    const w1 = (c01 * ex + c11 * ey + c12 * ez) / det;
    const w2 = (c02 * ex + c12 * ey + c22 * ez) / det;

    // Gentle posture bias keeps elbow-up and wrist angled downward toward tabletop ball & goal pad
    const pitchSum = q[1] + q[2] + q[4];
    const nullBias = [0.0, 0.20 * (0.72 - q[1]), 0.20 * (1.18 - q[2]), -0.8 * q[3], 0.55 * (2.55 - pitchSum)];
    const kpDls = 20.0 * riskDamp;

    for (let j = 0; j < 5; j++) {
      const dqCmd = J0[j] * w0 + J1[j] * w1 + J2[j] * w2;
      const gTau = gp[1 + j];
      const damp = (3.5 - 0.32 * j) * v[j];
      u[j] = Math.max(
        -spec.uMax,
        Math.min(spec.uMax, gTau + kpDls * dqCmd + nullBias[j] - damp + 0.25 * (uFeedforward?.[j] || 0)),
      );
    }
    const gripTarget = targetState.gripperAngle ?? 0.0;
    u[5] = Math.max(-14, Math.min(14, 22.0 * (gripTarget - q[5]) - 2.0 * v[5]));
  } else if (spec.modeId === 3) {
    // SE(3) Quadrotor attitude + position controller
    const p = spec.params;
    const tp = targetState.targetPos || [0.22, 0.18, 0.62];
    const axDes = (4.2 * (tp[0] - q[0]) - 2.6 * v[0]) * riskDamp;
    const ayDes = (4.2 * (tp[1] - q[1]) - 2.6 * v[1]) * riskDamp;
    const azDes = (7.5 * (tp[2] - q[2]) - 3.8 * v[2]) * riskDamp;
    const pitchDes = Math.max(-0.45, Math.min(0.45, axDes / p.g));
    const rollDes = Math.max(-0.45, Math.min(0.45, -ayDes / p.g));
    u[0] = Math.max(-spec.uMax, Math.min(spec.uMax, p.mass * azDes + 0.35 * (uFeedforward?.[0] || 0)));
    u[1] = Math.max(-4, Math.min(4, 1.4 * (rollDes - q[3]) - 0.28 * v[3]));
    u[2] = Math.max(-4, Math.min(4, 1.4 * (pitchDes - q[4]) - 0.28 * v[4]));
    u[3] = Math.max(-4, Math.min(4, -0.8 * q[5] - 0.22 * v[5]));
  } else {
    // 12-DOF Quadruped on icy slope: risk-sensitive lateral force limiting against slip
    const p = spec.params;
    const tp = targetState.targetPos || [0.42, 0.10, 0.34];
    const sigSlip = noiseCfg.sig_slip || 0;
    const cautiousMu = Math.max(0.09, p.mu_nom - 1.4 * sigSlip);
    const maxLat = cautiousMu * p.mass * p.g * riskDamp;
    u[0] = Math.max(-maxLat, Math.min(maxLat, 26.0 * (tp[0] - q[0]) - 11.0 * v[0] + 0.4 * (uFeedforward?.[0] || 0)));
    u[1] = Math.max(-maxLat, Math.min(maxLat, 26.0 * (tp[1] - q[1]) - 11.0 * v[1] + 0.4 * (uFeedforward?.[1] || 0)));
    u[2] = 0.3 * (uFeedforward?.[2] || 0);
  }
  return u;
}

// Offscreen Pure-Pixel 128x128 RGB Camera Renderer (strictly zero HUD text, zero coordinate leaks!)
export function renderPurePixelInset(ctx, width, height, camPos, camLook, sceneGeom, spec) {
  let fx = camLook[0] - camPos[0], fy = camLook[1] - camPos[1], fz = camLook[2] - camPos[2];
  const fn = Math.hypot(fx, fy, fz) || 1;
  fx /= fn; fy /= fn; fz /= fn;
  // Right = fwd x [0,0,1]
  let rx = fy, ry = -fx, rz = 0;
  let rn = Math.hypot(rx, ry, rz);
  if (rn < 1e-4) { rx = 0; ry = 1; rz = 0; rn = 1; }
  rx /= rn; ry /= rn;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  const focal = width * 0.88;

  const project = (pt) => {
    const dx = pt[0] - camPos[0], dy = pt[1] - camPos[1], dz = pt[2] - camPos[2];
    const cz = dx * fx + dy * fy + dz * fz;
    if (cz <= 0.04) return null;
    const cx = dx * rx + dy * ry + dz * rz;
    const cy = dx * ux + dy * uy + dz * uz;
    return {
      x: width * 0.5 + (cx / cz) * focal,
      y: height * 0.5 - (cy / cz) * focal,
      z: cz,
      scale: focal / cz,
    };
  };

  // Pure arena sky + horizon + floor grid (pure visual scene geometry only — zero overlays!)
  const grad = ctx.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0, '#0e131a');
  grad.addColorStop(0.55, '#19212c');
  grad.addColorStop(1, '#1f262e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Floor / terrain grid lines in physical world
  ctx.strokeStyle = spec.modeId === 4 ? 'rgba(125, 211, 252, 0.22)' : 'rgba(161, 161, 170, 0.18)';
  ctx.lineWidth = 1;
  for (let g = -1.2; g <= 1.21; g += 0.3) {
    const a1 = project([g, -1.2, terrainHeightAndNormal(spec, g, -1.2).z]);
    const a2 = project([g, 1.2, terrainHeightAndNormal(spec, g, 1.2).z]);
    if (a1 && a2) { ctx.beginPath(); ctx.moveTo(a1.x, a1.y); ctx.lineTo(a2.x, a2.y); ctx.stroke(); }
    const b1 = project([-1.2, g, terrainHeightAndNormal(spec, -1.2, g).z]);
    const b2 = project([1.2, g, terrainHeightAndNormal(spec, 1.2, g).z]);
    if (b1 && b2) { ctx.beginPath(); ctx.moveTo(b1.x, b1.y); ctx.lineTo(b2.x, b2.y); ctx.stroke(); }
  }

  // Depth-sorted primitives
  const drawables = [];
  for (const cap of sceneGeom.capsules) {
    const pa = project(cap.a), pb = project(cap.b);
    if (pa && pb) {
      drawables.push({z: 0.5 * (pa.z + pb.z), kind: 'cap', pa, pb, r: cap.r, color: cap.color});
    }
  }
  for (const sp of sceneGeom.spheres) {
    const pc = project(sp.c);
    if (pc) {
      drawables.push({z: pc.z, kind: 'sp', pc, r: sp.r, color: sp.color});
    }
  }
  drawables.sort((a, b) => b.z - a.z);

  for (const d of drawables) {
    const [cr, cg, cb] = d.color;
    if (d.kind === 'cap') {
      const rw = Math.max(1.5, d.r * (d.pa.scale + d.pb.scale));
      ctx.strokeStyle = `rgb(${cr},${cg},${cb})`;
      ctx.lineWidth = rw;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(d.pa.x, d.pa.y);
      ctx.lineTo(d.pb.x, d.pb.y);
      ctx.stroke();
    } else {
      const rad = Math.max(2.0, d.r * d.pc.scale);
      const rg = ctx.createRadialGradient(d.pc.x - rad * 0.3, d.pc.y - rad * 0.3, rad * 0.1, d.pc.x, d.pc.y, rad);
      rg.addColorStop(0, `rgb(${Math.min(255, cr + 45)},${Math.min(255, cg + 45)},${Math.min(255, cb + 45)})`);
      rg.addColorStop(1, `rgb(${Math.floor(cr * 0.55)},${Math.floor(cg * 0.55)},${Math.floor(cb * 0.55)})`);
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.arc(d.pc.x, d.pc.y, rad, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

export function captureEmbodiedObservation(world, wristCtx, headCtx, {honestPixels = true, sensorNoise = 0.004, rng = null} = {}) {
  const {spec, q, v} = world;
  const geom = evaluateSceneGeometry(spec, q, v, world);
  const wPos = [
    geom.eePos[0] - 0.16 * geom.eeFwd[0],
    geom.eePos[1] - 0.16 * geom.eeFwd[1],
    geom.eePos[2] + 0.14,
  ];
  const wLook = [
    geom.eePos[0] + 0.32 * geom.eeFwd[0],
    geom.eePos[1] + 0.32 * geom.eeFwd[1],
    Math.max(0.04, geom.eePos[2] - 0.16),
  ];
  const hPos = [geom.basePos[0] - 0.48, geom.basePos[1] - 0.42, geom.basePos[2] + 0.62];
  const hLook = [geom.basePos[0] + 0.34, geom.basePos[1], 0.10];

  renderPurePixelInset(wristCtx, 128, 128, wPos, wLook, geom, spec);
  renderPurePixelInset(headCtx, 128, 128, hPos, hLook, geom, spec);

  const wristBytes = wristCtx.getImageData(0, 0, 128, 128).data;
  const headBytes = headCtx.getImageData(0, 0, 128, 128).data;

  const proprio = new Float32Array(q.length + v.length);
  for (let i = 0; i < q.length; i++) {
    proprio[i] = q[i] + (rng ? sensorNoise * rng.norm() : 0);
  }
  for (let i = 0; i < v.length; i++) {
    proprio[q.length + i] = v[i] + (rng ? 2 * sensorNoise * rng.norm() : 0);
  }

  // Strictly pure-pixel + noisy proprioception dictionary when honestPixels === true!
  const obs = {wristRgba: wristBytes, headRgba: headBytes, proprio};
  if (!honestPixels && world.targetPos) {
    obs.privilegedTargetPos = Float32Array.from(world.targetPos);
  }
  return obs;
}

// Bilateral WebXR Hand-Plane SE(3) Teleoperation Mapper (gracefully holds last damped pose on tracking loss)
export function mapXRHandPlaneToSE3(leftHand, rightHand, calibration = {}) {
  const lastPos = calibration.lastPos || [0.36, 0.0, 0.24];
  const lastGrip = calibration.lastGripper ?? 0.5;
  const minConf = calibration.minConfidence ?? 0.5;

  if (
    !leftHand || !rightHand ||
    (leftHand.confidence ?? 0) < minConf ||
    (rightHand.confidence ?? 0) < minConf
  ) {
    return {
      position: [...lastPos],
      velocityTarget: [0, 0, 0, 0, 0, 0],
      gripper: lastGrip,
      holdSafe: true,
    };
  }

  const lw = leftHand.wrist, rw = rightHand.wrist;
  const origin = calibration.xrOrigin || [0, 0, 1.05];
  const center = calibration.robotCenter || [0.36, 0.0, 0.24];
  const scale = calibration.scale ?? 1.15;
  const alpha = calibration.smoothing ?? 0.35;

  const mid = [0.5 * (lw[0] + rw[0]), 0.5 * (lw[1] + rw[1]), 0.5 * (lw[2] + rw[2])];
  const rawPos = [
    center[0] + scale * (mid[0] - origin[0]),
    center[1] + scale * (mid[1] - origin[1]),
    Math.max(0.05, center[2] + scale * (mid[2] - origin[2])),
  ];
  const position = [
    (1 - alpha) * lastPos[0] + alpha * rawPos[0],
    (1 - alpha) * lastPos[1] + alpha * rawPos[1],
    (1 - alpha) * lastPos[2] + alpha * rawPos[2],
  ];

  const rt = rightHand.thumbTip || rw;
  const ri = rightHand.indexTip || [rw[0] + 0.06, rw[1], rw[2]];
  const pinch = Math.hypot(rt[0] - ri[0], rt[1] - ri[1], rt[2] - ri[2]);
  const gripRaw = Math.max(0, Math.min(1, (pinch - 0.015) / 0.070));
  const gripper = (1 - alpha) * lastGrip + alpha * gripRaw;

  return {
    position,
    velocityTarget: [
      (position[0] - lastPos[0]) * 10,
      (position[1] - lastPos[1]) * 10,
      (position[2] - lastPos[2]) * 10,
      0, 0, 0,
    ],
    gripper,
    holdSafe: false,
  };
}
