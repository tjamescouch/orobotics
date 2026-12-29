// Main browser workbench controller coupling:
//   - Live wall-clock `goHam` physics loop (500 Hz physical SDE integration, never pauses for VLA inference!)
//   - Pure-pixel `128x128` Wrist & Head RGB PiP cameras (`honestPixels = true` default)
//   - Asynchronous WebGPU `PolicyWorkerBridge` (`VLA PIXEL POLICY` / `ITÔ MPPI 4096` / `TUBE-iLQR REFLEX` / `HUMAN TELEOP`)
//   - 2D semantic ARIA kinematic tree (`[data-link]`, `[data-joint]`, `[data-actuator]`)
//   - Multi-trace phosphor telemetry scope (Energy H, Cost J, Collision Risk, Inference Latency ms)
//   - Demonstration episode recorder / exporter + WebXR bilateral hand-plane teleop session support

import {SEL_SOURCE_SHA} from './dynamics.sel.mjs';
import {
  PRESET_SPECS,
  RobotRefusalError,
  Rng,
  loadRobot,
  evaluateSceneGeometry,
  stepRobotSDE,
  propagateBeliefTube3D,
  computeLocalTubeReflex,
  captureEmbodiedObservation,
  mapXRHandPlaneToSE3,
} from './robotics.mjs';
import {RoboticsViewport3D} from './viewport3d.mjs';

const $ = (id) => document.getElementById(id);

const state = {
  presetId: 'arm6',
  spec: PRESET_SPECS.arm6,
  parsedRobot: null,
  q: new Float64Array(PRESET_SPECS.arm6.qInit),
  v: new Float64Array(PRESET_SPECS.arm6.nv),
  qB: new Float64Array(PRESET_SPECS.arm6.qInit), // Policy B in Dual-VLA head-to-head race
  vB: new Float64Array(PRESET_SPECS.arm6.nv),
  uHold: new Float64Array(PRESET_SPECS.arm6.nu),
  uFeedforward: new Float64Array(PRESET_SPECS.arm6.nu),
  targetPos: [0.40, 0.12, 0.06],
  targetVel: [0.0, -0.14, 0.0],
  targetPosB: [0.40, 0.36, 0.06],
  vlaEstTarget: null,
  goalPadPos: [0.26, -0.22, 0.02],

  // Policy & Embodiment Controls
  controlMode: 'mppi',     // 'vla' | 'mppi' | 'ilqr' | 'teleop'
  computeMode: 'webgpu',   // 'webgpu' (default) | 'cpu'
  honestPixels: true,      // pure-pixel default
  goHam: true,             // real-time wall-clock latency coupling default
  paused: false,

  noiseCfg: {
    sig_u0: 0.04,
    sig_um: 0.12,
    sig_slip: 0.10,
    sig_wind: 0.15,
  },

  // Worker & Telemetry
  hasWebGPU: false,
  gpuAdapter: 'probing…',
  activeBackendLabel: 'ITÔ MPPI 4096',
  vlaLoaded: false,
  vlaProgress: 0,
  workerBusy: false,
  reqCounter: 0,
  lastLatencyMs: 2.4,
  lastMppiPaths: 4096,
  gpuCloud: null,
  simTime: 0,
  totalEnergy: 0,
  trackingCost: 0,
  collisionRisk: 0,
  saturatedTicks: 0,

  // Teleop & Recording
  xrCalibration: {lastPos: [0.38, 0.0, 0.22], lastGripper: 0.5},
  recording: false,
  demoBuffer: [],
  selectedJointIdx: 0,

  // Multi-trace phosphor scope ring buffer
  scopeHistory: [],
};

const rng = new Rng(20261229);
const wristCanvas = $('wristCam');
const headCanvas = $('headCam');
const wristCtx = wristCanvas.getContext('2d', {willReadFrequently: true});
const headCtx = headCanvas.getContext('2d', {willReadFrequently: true});

const viewport = new RoboticsViewport3D($('viewport3d'), {
  onLinkHover: (linkIdx) => {
    document.querySelectorAll('[data-link]').forEach((el, idx) => {
      el.classList.toggle('hovered', idx === linkIdx);
    });
  },
  onKickImpulse: ({linkIdx, dx, dy, continuous}) => {
    const imp = new Float64Array(state.spec.nv);
    const jTarget = Math.min(state.spec.nv - 1, Math.max(0, linkIdx - 1));
    imp[jTarget] = dx * (continuous ? 0.35 : 1.6);
    if (jTarget + 1 < state.spec.nv) imp[jTarget + 1] = dy * (continuous ? 0.35 : 1.6);
    for (let i = 0; i < state.spec.nv; i++) state.v[i] += imp[i];
    $('kickToast').textContent = `KICK IMPULSE → link[${linkIdx}] (Δv=${imp[jTarget].toFixed(2)})`;
    $('kickToast').style.opacity = '1';
    clearTimeout(state._kickTimer);
    state._kickTimer = setTimeout(() => { $('kickToast').style.opacity = '0'; }, 1400);
  },
  onTeleopTarget: ({dx, dy, dz}) => {
    state.controlMode = 'teleop';
    $('policyModeSel').value = 'teleop';
    state.targetPos = [
      Math.max(0.14, Math.min(0.65, state.targetPos[0] + dx)),
      Math.max(-0.45, Math.min(0.45, state.targetPos[1] + dy)),
      Math.max(0.05, Math.min(0.65, state.targetPos[2] + dz)),
    ];
    updateAttributionBanner();
  },
});

// Expose debug/verification hook on window for automated headless Chrome ARIA & camera checks
window.__OROBOTICS__ = {
  state,
  viewport,
  loadRobot,
  RobotRefusalError,
  mapXRHandPlaneToSE3,
  capturePureObservation: () => captureEmbodiedObservation(
    {spec: state.spec, q: state.q, v: state.v, targetPos: state.targetPos, goalPadPos: state.goalPadPos},
    wristCtx, headCtx, {honestPixels: state.honestPixels, rng},
  ),
};

// Launch Policy & WebGPU MPPI Worker
const worker = new Worker(new URL('./worker.mjs', import.meta.url), {type: 'module'});
worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'INIT_DONE') {
    state.hasWebGPU = msg.hasWebGPU;
    state.gpuAdapter = msg.adapter;
    state.vlaLoaded = msg.vlaLoaded;
    updateAttributionBanner();
  } else if (msg.type === 'VLA_STREAM_PROGRESS') {
    state.vlaProgress = msg.progress;
    state.vlaLoaded = msg.ready;
    const pill = $('vlaStreamPill');
    if (msg.ready) {
      pill.textContent = 'hf2sel VLA READY';
      pill.classList.add('ready');
    } else {
      pill.textContent = `STREAMING VLA ${Math.round(msg.progress * 100)}%`;
    }
    updateAttributionBanner();
  } else if (msg.type === 'ACTION_CHUNK') {
    state.workerBusy = false;
    state.lastLatencyMs = msg.latencyMs;
    state.lastMppiPaths = msg.nPaths;
    state.gpuCloud = msg.cloud;
    for (let i = 0; i < Math.min(state.uFeedforward.length, msg.uOpt0.length); i++) {
      state.uFeedforward[i] = msg.uOpt0[i];
    }
    if (msg.vlaWaypoint && state.controlMode === 'vla') {
      state.vlaEstTarget = msg.vlaWaypoint;
    }
    updateAttributionBanner(msg.backend);
  }
};
worker.postMessage({type: 'INIT'});

function updateAttributionBanner(workerBackend = null) {
  const badge = $('solverBadge');
  const computeTag = $('computeTag');
  const effectiveCpu = state.computeMode === 'cpu' || (!state.hasWebGPU && workerBackend === 'CPU FALLBACK');

  let label = 'ITÔ MPPI 4096';
  let cls = 'badge-mppi';
  if (state.controlMode === 'teleop') {
    label = 'HUMAN TELEOP';
    cls = 'badge-teleop';
  } else if (state.controlMode === 'vla') {
    if (state.vlaLoaded) {
      label = 'VLA PIXEL POLICY';
      cls = 'badge-vla';
    } else {
      label = 'STOCHASTIC MPPI REFLEX (VLA STREAMING)';
      cls = 'badge-mppi';
    }
  } else if (state.controlMode === 'ilqr') {
    label = 'TUBE-iLQR REFLEX';
    cls = 'badge-ilqr';
  } else {
    label = effectiveCpu ? 'ITÔ MPPI 128 (CPU FALLBACK)' : 'ITÔ MPPI 4096';
    cls = 'badge-mppi';
  }

  badge.textContent = label;
  badge.className = `solver-badge ${cls}`;
  badge.setAttribute('data-active-policy', label);

  computeTag.textContent = state.computeMode === 'cpu'
    ? 'CPU OVERRIDE'
    : (state.hasWebGPU ? `WebGPU (${state.lastMppiPaths} paths)` : 'CPU FALLBACK (128 paths)');
}

function buildAriaKinematicTree() {
  const container = $('ariaTree');
  container.innerHTML = '';
  if (!state.parsedRobot) return;

  const linksDiv = document.createElement('div');
  linksDiv.className = 'tree-group';
  state.parsedRobot.links.forEach((lnk, idx) => {
    const row = document.createElement('div');
    row.className = 'tree-node link-node';
    row.setAttribute('role', 'treeitem');
    row.setAttribute('data-link', lnk.name);
    row.setAttribute('aria-label', `Link ${lnk.name}, mass ${lnk.mass.toFixed(2)} kg`);
    row.innerHTML = `<span class="tag-kind">LINK</span> <b>${lnk.name}</b> <span class="muted">${lnk.mass > 0 ? lnk.mass.toFixed(2) + ' kg' : 'world'}</span>`;
    row.addEventListener('mouseenter', () => { viewport.hoveredLink = idx; });
    row.addEventListener('mouseleave', () => { viewport.hoveredLink = -1; });
    linksDiv.appendChild(row);
  });
  container.appendChild(linksDiv);

  const jointsDiv = document.createElement('div');
  jointsDiv.className = 'tree-group';
  state.parsedRobot.joints.forEach((j, idx) => {
    const row = document.createElement('div');
    row.className = 'tree-node joint-node';
    row.tabIndex = 0;
    row.setAttribute('role', 'slider');
    row.setAttribute('data-joint', j.name);
    row.setAttribute('data-q-idx', String(j.qIdx));
    row.setAttribute('aria-valuemin', j.low.toFixed(2));
    row.setAttribute('aria-valuemax', j.high.toFixed(2));
    row.setAttribute('aria-valuenow', '0.00');
    row.setAttribute('aria-label', `Joint ${j.name} (${j.type})`);
    row.innerHTML = `
      <div class="j-top">
        <span><span class="tag-kind j">JOINT</span> <b>${j.name}</b> <span class="muted">${j.type}</span></span>
        <span class="j-readout" id="jread-${idx}">q=0.00 v=0.00</span>
      </div>
      <div class="j-sub" id="jsub-${idx}">τ=0.0 N·m · 2σ=0.000 · lim=100%</div>
    `;
    row.addEventListener('keydown', (e) => {
      if (j.dof <= 0 || j.qIdx >= state.q.length) return;
      if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
        state.q[j.qIdx] = Math.min(j.high, state.q[j.qIdx] + 0.08);
        e.preventDefault();
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
        state.q[j.qIdx] = Math.max(j.low, state.q[j.qIdx] - 0.08);
        e.preventDefault();
      }
    });
    jointsDiv.appendChild(row);
  });
  container.appendChild(jointsDiv);

  const actDiv = document.createElement('div');
  actDiv.className = 'tree-group';
  state.parsedRobot.actuators.forEach((act, idx) => {
    const row = document.createElement('div');
    row.className = 'tree-node act-node';
    row.setAttribute('role', 'listitem');
    row.setAttribute('data-actuator', act.name);
    row.innerHTML = `<span class="tag-kind a">ACT</span> <b>${act.name}</b> <span class="muted" id="aread-${idx}">±${act.effort} N·m</span>`;
    actDiv.appendChild(row);
  });
  container.appendChild(actDiv);
}

function updateAriaTelemetry(beliefTube) {
  if (!state.parsedRobot) return;
  state.parsedRobot.joints.forEach((j, idx) => {
    const qi = j.qIdx < state.q.length ? state.q[j.qIdx] : 0;
    const vi = j.qIdx < state.v.length ? state.v[j.qIdx] : 0;
    const ui = j.qIdx < state.uHold.length ? state.uHold[j.qIdx] : 0;
    const varI = beliefTube && j.qIdx < beliefTube.jointVar.length ? beliefTube.jointVar[j.qIdx] : 0;
    const span = Math.max(0.1, j.high - j.low);
    const marginPct = Math.max(0, Math.min(100, (Math.min(qi - j.low, j.high - qi) / (0.5 * span)) * 100));

    const el = document.querySelector(`[data-joint="${j.name}"]`);
    if (el) {
      el.setAttribute('aria-valuenow', qi.toFixed(3));
      el.setAttribute('data-angle', qi.toFixed(4));
      el.setAttribute('data-velocity', vi.toFixed(4));
      el.setAttribute('data-torque', ui.toFixed(4));
      el.setAttribute('data-variance', varI.toFixed(6));
    }
    const r1 = $(`jread-${idx}`);
    const r2 = $(`jsub-${idx}`);
    if (r1) r1.textContent = `q=${qi.toFixed(2)}  v=${vi.toFixed(2)}`;
    if (r2) r2.textContent = `τ=${ui.toFixed(1)} · σ²=${varI.toExponential(1)} · margin=${marginPct.toFixed(0)}%`;
  });

  state.parsedRobot.actuators.forEach((act, idx) => {
    const ui = act.qIdx < state.uHold.length ? state.uHold[act.qIdx] : 0;
    const ar = $(`aread-${idx}`);
    if (ar) ar.textContent = `u=${ui.toFixed(2)} / ±${act.effort} N·m`;
  });
}

function selectPreset(presetId, {pushHash = true} = {}) {
  const spec = PRESET_SPECS[presetId] || PRESET_SPECS.arm6;
  state.presetId = spec.id;
  state.spec = spec;
  state.q = Float64Array.from(spec.qInit);
  state.v = new Float64Array(spec.nv);
  state.qB = Float64Array.from(spec.qInit);
  state.vB = new Float64Array(spec.nv);
  state.uHold = new Float64Array(spec.nu);
  state.uFeedforward = new Float64Array(spec.nu);
  state.vlaEstTarget = null;
  state.simTime = 0;
  state.scopeHistory = [];

  if (spec.modeId === 2) {
    state.targetPos = [0.40, spec.dualArena ? -0.24 : 0.14, 0.06];
    state.targetVel = [0.0, spec.dualArena ? 0.09 : -0.14, 0.0];
    state.targetPosB = [0.40, 0.34, 0.06];
    state.goalPadPos = [0.28, -0.22, 0.02];
  } else if (spec.modeId === 3) {
    state.targetPos = [0.22, 0.18, 0.62];
    state.targetVel = [0, 0, 0];
    state.goalPadPos = null;
  } else if (spec.modeId === 4) {
    state.targetPos = [0.46, 0.10, 0.34];
    state.targetVel = [0, 0, 0];
    state.goalPadPos = [0.46, 0.10, 0.08];
  } else {
    state.targetPos = null;
    state.goalPadPos = null;
  }

  $('presetSel').value = spec.id;
  $('urdfEditor').value = spec.urdf;
  parseEditorUrdf(spec.urdf);
  viewport.fitToPreset(spec);
  updateAttributionBanner();
  if (pushHash) syncUrlHash();
}

function parseEditorUrdf(xmlText) {
  const banner = $('refusalBanner');
  try {
    state.parsedRobot = loadRobot(xmlText);
    banner.style.display = 'none';
    banner.textContent = '';
    buildAriaKinematicTree();
    return true;
  } catch (err) {
    banner.style.display = 'block';
    banner.textContent = `${err.name}: ${err.message}`;
    return false;
  }
}

function syncUrlHash() {
  const params = new URLSearchParams({
    task: state.presetId,
    mode: state.controlMode,
    sigu: state.noiseCfg.sig_um.toFixed(2),
    slip: state.noiseCfg.sig_slip.toFixed(2),
    wind: state.noiseCfg.sig_wind.toFixed(2),
    compute: state.computeMode,
  });
  history.replaceState(null, '', `#${params.toString()}`);
}

function loadFromUrlHash() {
  if (!location.hash || location.hash.length < 2) {
    selectPreset('arm6', {pushHash: false});
    return;
  }
  const p = new URLSearchParams(location.hash.slice(1));
  const task = p.get('task') || 'arm6';
  if (p.has('mode')) {
    state.controlMode = p.get('mode');
    $('policyModeSel').value = state.controlMode;
  }
  if (p.has('compute')) {
    state.computeMode = p.get('compute');
    $('computeSel').value = state.computeMode;
  }
  if (p.has('sigu')) {
    state.noiseCfg.sig_um = Number(p.get('sigu'));
    $('sliderMotorNoise').value = String(state.noiseCfg.sig_um);
  }
  if (p.has('slip')) {
    state.noiseCfg.sig_slip = Number(p.get('slip'));
    $('sliderSlipNoise').value = String(state.noiseCfg.sig_slip);
  }
  if (p.has('wind')) {
    state.noiseCfg.sig_wind = Number(p.get('wind'));
    $('sliderWindNoise').value = String(state.noiseCfg.sig_wind);
  }
  selectPreset(task, {pushHash: false});
}

// Multi-trace Phosphor Telemetry Scope (Energy H, Cost J, Collision Risk, Inference Latency ms)
function drawPhosphorScope() {
  const canvas = $('scopeCanvas');
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(260, Math.floor(rect.width * dpr));
  const h = Math.max(120, Math.floor(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#030407';
  ctx.fillRect(0, 0, w, h);

  // Graticule grid
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (h * i) / 4;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  for (let i = 1; i < 8; i++) {
    const x = (w * i) / 8;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }

  const hist = state.scopeHistory;
  if (hist.length < 2) return;

  const plotTrace = (getter, color, scaleMax) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i++) {
      const x = (i / Math.max(1, 239)) * w;
      const val = Math.max(0, Math.min(1, getter(hist[i]) / scaleMax));
      const y = h - 10 * dpr - val * (h - 22 * dpr);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  let maxE = 10;
  for (const pt of hist) if (Math.abs(pt.energy) * 1.3 > maxE) maxE = Math.abs(pt.energy) * 1.3;
  plotTrace(p => Math.abs(p.energy), '#e4e4e7', maxE);          // Energy H (white)
  plotTrace(p => p.cost, '#38bdf8', 2.5);                       // Tracking cost (cyan)
  plotTrace(p => p.risk, '#fb923c', 1.0);                       // 2-sigma collision risk (amber)
  plotTrace(p => p.latency, '#a78bfa', 180.0);                  // Inference latency ms (violet)

  $('scopeReadout').textContent =
    `H = ${state.totalEnergy.toFixed(2)} J   cost = ${state.trackingCost.toFixed(3)}\n` +
    `2σ risk = ${(state.collisionRisk * 100).toFixed(0)}%   infer = ${state.lastLatencyMs.toFixed(1)} ms` +
    (state.saturatedTicks > 0 ? '\n[SATURATED]' : '');
}

// Main 60 FPS Render & 500 Hz Real-Time Embodied Physics Loop (`goHam` coupled)
let lastFrameTs = performance.now();
let lastPerceptionTs = 0;

function tick(now) {
  const wallDt = Math.min(0.05, Math.max(0.001, (now - lastFrameTs) / 1000.0));
  lastFrameTs = now;

  const spec = state.spec;
  const activeTarget = (state.controlMode === 'vla' && state.vlaEstTarget && spec.modeId === 2)
    ? state.vlaEstTarget
    : state.targetPos;

  if (!state.paused) {
    // Advance physical simulation continuously on wall-clock time (`goHam = true` never waits for worker!)
    const substeps = Math.max(1, Math.min(20, Math.round(wallDt / spec.dt)));
    const dt = spec.dt;
    for (let s = 0; s < substeps; s++) {
      // Dynamic target motion on visual manipulation tasks
      if (state.targetPos && spec.modeId === 2 && state.controlMode !== 'teleop') {
        state.targetPos[1] += state.targetVel[1] * dt;
        const limY = spec.dualArena ? 0.14 : 0.28;
        const centerY = spec.dualArena ? -0.24 : 0.0;
        if (Math.abs(state.targetPos[1] - centerY) > limY) state.targetVel[1] *= -1;
        if (spec.dualArena && state.targetPosB) {
          state.targetPosB[1] = 0.32 + (state.targetPos[1] - centerY);
        }
      }

      // Fast 1 kHz local feedback law u_t = u_bar + K_t (x - x_bar)
      const uCmd = computeLocalTubeReflex(
        spec, state.q, state.v,
        {targetPos: activeTarget, xDes: spec.qDes[0]},
        state.uFeedforward, state.noiseCfg,
      );
      state.uHold.set(uCmd);

      const stepped = stepRobotSDE(
        spec, state.q, state.v, uCmd, dt, state.noiseCfg, rng, null,
        {targetPos: activeTarget, simTime: state.simTime},
      );
      state.q.set(stepped.q);
      state.v.set(stepped.v);
      state.totalEnergy = stepped.energy;
      if (stepped.saturated) state.saturatedTicks = 30;
      state.simTime += dt;

      // In Dual-VLA Arena: Policy B runs sluggish lagged targets to visualize latency cost head-to-head
      if (spec.dualArena && state.targetPosB) {
        const laggedY = 0.32 + 0.14 * Math.sin(Math.max(0, state.simTime - 0.55) * 1.4);
        const uB = computeLocalTubeReflex(
          spec, state.qB, state.vB,
          {targetPos: [0.40, laggedY, 0.12]},
          null, state.noiseCfg,
        );
        const stB = stepRobotSDE(spec, state.qB, state.vB, uB, dt, state.noiseCfg, rng);
        state.qB.set(stB.q);
        state.vB.set(stB.v);
      }
    }
    if (state.saturatedTicks > 0) state.saturatedTicks--;
  }

  // Render pure-pixel 128x128 Wrist & Head RGB PiP cameras (exact policy input!)
  const worldSnap = {
    spec,
    q: state.q,
    v: state.v,
    qB: state.qB,
    targetPos: state.targetPos,
    targetPosB: state.targetPosB,
    goalPadPos: state.goalPadPos,
    simTime: state.simTime,
  };
  const obs = captureEmbodiedObservation(worldSnap, wristCtx, headCtx, {
    honestPixels: state.honestPixels,
    rng,
  });

  // Dispatch pure-pixel perception + 4,096-path WebGPU MPPI planning to Worker at ~18 Hz (or whenever free)
  if (!state.workerBusy && (now - lastPerceptionTs > 55) && state.controlMode !== 'teleop') {
    lastPerceptionTs = now;
    state.workerBusy = true;
    const H = spec.horizon;
    const uNomFlat = new Float32Array(H * spec.nu);
    for (let t = 0; t < H; t++) {
      for (let j = 0; j < spec.nu; j++) uNomFlat[t * spec.nu + j] = state.uHold[j] * Math.exp(-0.08 * t);
    }
    worker.postMessage({
      type: 'OBSERVE',
      reqId: ++state.reqCounter,
      presetId: state.presetId,
      computeMode: state.computeMode,
      useVla: state.controlMode === 'vla',
      obs: state.controlMode === 'vla' ? obs : null,
      q: Array.from(state.q),
      v: Array.from(state.v),
      qDes: spec.qDes,
      uNomFlat,
      noiseCfg: state.noiseCfg,
      targetPos: activeTarget || [0.38, 0, 0.2],
      seed: (2026 + state.reqCounter * 7919) >>> 0,
    });
  }

  // Propagate 2-sigma Fokker-Planck belief tube & render 3D arena
  const uSeq = Array.from({length: spec.horizon}, () => state.uHold);
  const beliefTube = propagateBeliefTube3D(spec, state.q, state.v, uSeq, state.noiseCfg, worldSnap);
  const sceneGeom = evaluateSceneGeometry(spec, state.q, state.v, worldSnap);
  viewport.render(spec, sceneGeom, beliefTube, state.gpuCloud);

  // Tracking error & telemetry
  if (activeTarget && sceneGeom.eePos) {
    state.trackingCost = Math.hypot(
      sceneGeom.eePos[0] - activeTarget[0],
      sceneGeom.eePos[1] - activeTarget[1],
      sceneGeom.eePos[2] - activeTarget[2],
    );
  } else {
    state.trackingCost = Math.abs(Math.atan2(Math.sin(state.q[1] - (spec.qDes[1] || 0)), Math.cos(state.q[1] - (spec.qDes[1] || 0))));
  }
  state.collisionRisk = beliefTube.collisionRisk;

  state.scopeHistory.push({
    t: state.simTime,
    energy: state.totalEnergy,
    cost: state.trackingCost,
    risk: state.collisionRisk,
    latency: state.lastLatencyMs,
  });
  if (state.scopeHistory.length > 240) state.scopeHistory.shift();

  if (state.recording && !state.paused && (state.reqCounter % 2 === 0) && state.demoBuffer.length < 600) {
    state.demoBuffer.push({
      t: Number(state.simTime.toFixed(4)),
      proprio: Array.from(obs.proprio).map(x => Number(x.toFixed(4))),
      target_pose: activeTarget ? activeTarget.map(x => Number(x.toFixed(4))) : null,
      u_cmd: Array.from(state.uHold).map(x => Number(x.toFixed(4))),
    });
    $('recBtn').textContent = `REC (${state.demoBuffer.length})`;
  }

  updateAriaTelemetry(beliefTube);
  drawPhosphorScope();

  const cam = viewport.getCameraState();
  $('ledger').innerHTML =
    `sel:${SEL_SOURCE_SHA.slice(0, 8)} · t=<b>${state.simTime.toFixed(1)}s</b> · ` +
    `tris=<b>${cam.activeTriangles.toLocaleString()}</b>/60k · cam≥<b>+${cam.eyeClearanceM.toFixed(2)}m</b>`;

  requestAnimationFrame(tick);
}

// Bind Workbench UI Controls
function bindControls() {
  const ps = $('presetSel');
  for (const spec of Object.values(PRESET_SPECS)) {
    const opt = document.createElement('option');
    opt.value = spec.id;
    opt.textContent = spec.title;
    ps.appendChild(opt);
  }
  ps.addEventListener('change', () => selectPreset(ps.value));

  $('policyModeSel').addEventListener('change', (e) => {
    state.controlMode = e.target.value;
    viewport.teleopGizmoMode = state.controlMode === 'teleop';
    updateAttributionBanner();
    syncUrlHash();
  });

  $('computeSel').addEventListener('change', (e) => {
    state.computeMode = e.target.value;
    updateAttributionBanner();
    syncUrlHash();
  });

  const bindNoise = (id, key, labelId) => {
    const el = $(id);
    el.addEventListener('input', () => {
      state.noiseCfg[key] = Number(el.value);
      $(labelId).textContent = Number(el.value).toFixed(2);
      syncUrlHash();
    });
  };
  bindNoise('sliderMotorNoise', 'sig_um', 'valMotorNoise');
  bindNoise('sliderSlipNoise', 'sig_slip', 'valSlipNoise');
  bindNoise('sliderWindNoise', 'sig_wind', 'valWindNoise');

  $('toggleTubesBtn').addEventListener('click', (e) => {
    viewport.showBeliefTube = !viewport.showBeliefTube;
    e.currentTarget.classList.toggle('active', viewport.showBeliefTube);
  });
  $('toggleContactsBtn').addEventListener('click', (e) => {
    viewport.showContacts = !viewport.showContacts;
    e.currentTarget.classList.toggle('active', viewport.showContacts);
  });
  $('toggleEyesBtn').addEventListener('click', (e) => {
    const box = $('pipBox');
    const vis = box.style.display !== 'none';
    box.style.display = vis ? 'none' : 'flex';
    e.currentTarget.classList.toggle('active', !vis);
  });
  $('toggleHonestBtn').addEventListener('click', (e) => {
    state.honestPixels = !state.honestPixels;
    e.currentTarget.classList.toggle('active', state.honestPixels);
    e.currentTarget.textContent = state.honestPixels ? 'PURE PIXELS: ON' : 'PURE PIXELS: OFF';
  });

  $('kickBtn').addEventListener('click', () => {
    for (let i = 0; i < state.v.length; i++) {
      state.v[i] += (i % 2 === 0 ? 1 : -1) * 2.4;
    }
    $('kickToast').textContent = 'EXTERNAL KICK WRENCH INJECTED → WATCH 2σ BELIEF TUBE FLARE & RECOVER';
    $('kickToast').style.opacity = '1';
    clearTimeout(state._kickTimer);
    state._kickTimer = setTimeout(() => { $('kickToast').style.opacity = '0'; }, 1800);
  });

  $('resetBtn').addEventListener('click', () => selectPreset(state.presetId));
  $('fitBtn').addEventListener('click', () => viewport.fitToPreset(state.spec));

  $('parseUrdfBtn').addEventListener('click', () => {
    parseEditorUrdf($('urdfEditor').value);
  });

  $('shareBtn').addEventListener('click', () => {
    syncUrlHash();
    navigator.clipboard?.writeText(location.href).catch(() => {});
  });

  // Episode Demonstration Recorder & JSONL Export
  $('recBtn').addEventListener('click', (e) => {
    if (!state.recording) {
      state.recording = true;
      state.demoBuffer = [];
      e.currentTarget.classList.add('active');
      e.currentTarget.textContent = 'REC (0)';
    } else {
      state.recording = false;
      e.currentTarget.classList.remove('active');
      e.currentTarget.textContent = 'REC DEMO';
      if (state.demoBuffer.length > 0) {
        const jsonl = state.demoBuffer.map(r => JSON.stringify(r)).join('\n') + '\n';
        const blob = new Blob([jsonl], {type: 'application/x-ndjson'});
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `orobotics_${state.presetId}_demo.jsonl`;
        a.click();
      }
    }
  });

  // Verilog Motor-Reflex Synthesis Download (`sel/reflex_rtl.sel` -> `examples/reflex_rtl.v`)
  $('rtlBtn').addEventListener('click', async () => {
    try {
      const res = await fetch('../examples/reflex_rtl.v');
      const vText = res.ok
        ? await res.text()
        : '// Run `python3 src/live.py` or fetch examples/reflex_rtl.v from repository root.\n';
      const blob = new Blob([vText], {type: 'text/plain'});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'reflex_rtl.v';
      a.click();
    } catch (_) {
      // Static Pages root deploys viewer/ directly; link to embedded summary dialog
    }
  });

  // WebXR Bilateral Hand-Plane Teleop Launcher
  $('xrBtn').addEventListener('click', async () => {
    if (!navigator.xr) {
      state.controlMode = 'teleop';
      $('policyModeSel').value = 'teleop';
      viewport.teleopGizmoMode = true;
      viewport.xrLowPolyMode = true;
      updateAttributionBanner();
      $('kickToast').textContent = 'DESKTOP 6-DOF TELEOP GIZMO ACTIVE (WebXR headset not connected; <=60k tri LOD engaged)';
      $('kickToast').style.opacity = '1';
      setTimeout(() => { $('kickToast').style.opacity = '0'; }, 2400);
      return;
    }
    try {
      const ok = await navigator.xr.isSessionSupported('immersive-vr');
      if (!ok) throw new Error('immersive-vr unsupported');
      viewport.xrLowPolyMode = true;
      state.controlMode = 'teleop';
      $('policyModeSel').value = 'teleop';
      updateAttributionBanner();
    } catch (_) {
      viewport.xrLowPolyMode = true;
      state.controlMode = 'teleop';
      $('policyModeSel').value = 'teleop';
      viewport.teleopGizmoMode = true;
      updateAttributionBanner();
    }
  });

  // Left-panel tab switcher (ARIA Kinematic Tree vs URDF/MJCF Editor)
  $('tabTreeBtn').addEventListener('click', () => {
    $('tabTreeBtn').classList.add('active');
    $('tabUrdfBtn').classList.remove('active');
    $('ariaTreePane').style.display = 'block';
    $('urdfPane').style.display = 'none';
  });
  $('tabUrdfBtn').addEventListener('click', () => {
    $('tabUrdfBtn').classList.add('active');
    $('tabTreeBtn').classList.remove('active');
    $('urdfPane').style.display = 'grid';
    $('ariaTreePane').style.display = 'none';
  });
}

bindControls();
loadFromUrlHash();
requestAnimationFrame(tick);
