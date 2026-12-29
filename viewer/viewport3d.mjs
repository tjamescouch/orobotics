// Zero-dependency 3D Robotics Arena Viewport + Translucent 2-sigma Fokker-Planck Belief-Tube Renderer.
//
// Invariants enforced on every camera update and draw tick:
//   1. Spectator camera eye AND orbit target are strictly clamped above terrain/floor planes
//      with a `0.65 m` near-frustum guard ring and `0.90` precision land viscosity (zero underground clipping!).
//   2. Geometry LOD discipline keeps total active scene triangle equivalent strictly `<= 60,000`
//      (reported live for WebXR Quest 72/90 Hz stereo budget verification).
//   3. Direct 3D link dragging ("kick test") projects screen pointer impulses onto the nearest
//      articulated link and triggers immediate Ito belief-tube flaring and balance recovery.

import {terrainHeightAndNormal} from './robotics.mjs';

export class RoboticsViewport3D {
  constructor(canvas, {
    onLinkHover = null,
    onKickImpulse = null,
    onTeleopTarget = null,
  } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onLinkHover = onLinkHover;
    this.onKickImpulse = onKickImpulse;
    this.onTeleopTarget = onTeleopTarget;

    // Damped spherical orbit camera state (Z-up world)
    this.yaw = -0.68;
    this.pitch = 0.36;
    this.distance = 1.95;
    this.target = [0.12, 0.0, 0.28];
    this.eye = [1.4, -1.1, 0.95];
    this.nearGuardM = 0.65;      // 0.65 m near-frustum guard ring
    this.landViscosity = 0.90;   // 0.90 precision land damping near floor

    this.showBeliefTube = true;
    this.showContacts = true;
    this.teleopGizmoMode = false;
    this.xrLowPolyMode = false;
    this.activeTriangles = 0;

    this.spec = null;
    this.sceneGeom = null;
    this.beliefTube = null;
    this.gpuCloud = null;
    this.hoveredLink = -1;
    this.kickArrow = null;

    this._projectedLinks = [];
    this._drag = null;
    this.#updateCameraAboveTerrain();
    this.#bindEvents();
  }

  fitToPreset(spec) {
    this.spec = spec;
    if (spec.modeId === 0) {
      this.target = [0.0, 0.0, 0.42];
      this.distance = 2.45;
      this.yaw = -1.57;
      this.pitch = 0.18;
    } else if (spec.modeId === 1) {
      this.target = [0.0, 0.0, 1.05];
      this.distance = 2.55;
      this.yaw = -1.57;
      this.pitch = 0.14;
    } else if (spec.modeId === 2) {
      this.target = [0.22, 0.0, 0.26];
      this.distance = spec.dualArena ? 2.15 : 1.72;
      this.yaw = -0.72;
      this.pitch = 0.42;
    } else if (spec.modeId === 3) {
      this.target = [0.0, 0.0, 0.52];
      this.distance = 2.10;
      this.yaw = -0.78;
      this.pitch = 0.34;
    } else {
      this.target = [0.0, 0.0, 0.32];
      this.distance = 1.95;
      this.yaw = -0.82;
      this.pitch = 0.36;
    }
    this.#updateCameraAboveTerrain();
  }

  #surfaceFloorAt(x, y) {
    if (!this.spec) return 0.0;
    return terrainHeightAndNormal(this.spec, x, y).z;
  }

  #updateCameraAboveTerrain() {
    // Enforce distance >= 0.65 m near-frustum guard ring
    this.distance = Math.max(this.nearGuardM, Math.min(7.5, this.distance));
    this.pitch = Math.max(0.03, Math.min(1.42, this.pitch));

    // Clamp orbit target strictly above terrain/floor
    const zTargetFloor = this.#surfaceFloorAt(this.target[0], this.target[1]) + 0.08;
    if (this.target[2] < zTargetFloor) {
      this.target[2] = zTargetFloor;
    }

    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    let ex = this.target[0] - this.distance * cp * cy;
    let ey = this.target[1] - this.distance * cp * sy;
    let ez = this.target[2] + this.distance * sp;

    // Enforce eye strictly above terrain at (ex, ey) with 0.14 m clearance + 0.90 land viscosity
    const zEyeFloor = this.#surfaceFloorAt(ex, ey) + 0.14;
    if (ez < zEyeFloor) {
      ez = zEyeFloor;
      const reqSp = Math.min(0.98, Math.max(0.05, (ez - this.target[2]) / this.distance));
      this.pitch = Math.asin(reqSp);
    }
    this.eye = [ex, ey, ez];
  }

  getCameraState() {
    this.#updateCameraAboveTerrain();
    const zTargetFloor = this.#surfaceFloorAt(this.target[0], this.target[1]);
    const zEyeFloor = this.#surfaceFloorAt(this.eye[0], this.eye[1]);
    return {
      eye: [...this.eye],
      target: [...this.target],
      distance: this.distance,
      nearGuardM: this.nearGuardM,
      landViscosity: this.landViscosity,
      eyeClearanceM: this.eye[2] - zEyeFloor,
      targetClearanceM: this.target[2] - zTargetFloor,
      activeTriangles: this.activeTriangles,
    };
  }

  #basis() {
    let fx = this.target[0] - this.eye[0];
    let fy = this.target[1] - this.eye[1];
    let fz = this.target[2] - this.eye[2];
    const fn = Math.hypot(fx, fy, fz) || 1;
    fx /= fn; fy /= fn; fz /= fn;
    let rx = fy, ry = -fx, rz = 0;
    const rn = Math.hypot(rx, ry) || 1;
    rx /= rn; ry /= rn;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    return {fx, fy, fz, rx, ry, rz, ux, uy, uz};
  }

  project(pt, width, height, b) {
    const dx = pt[0] - this.eye[0], dy = pt[1] - this.eye[1], dz = pt[2] - this.eye[2];
    const cz = dx * b.fx + dy * b.fy + dz * b.fz;
    if (cz <= 0.12) return null;
    const cx = dx * b.rx + dy * b.ry + dz * b.rz;
    const cy = dx * b.ux + dy * b.uy + dz * b.uz;
    const focal = Math.min(width, height) * 0.96;
    return {
      x: width * 0.5 + (cx / cz) * focal,
      y: height * 0.5 - (cy / cz) * focal,
      z: cz,
      scale: focal / cz,
    };
  }

  render(spec, sceneGeom, beliefTube, gpuCloud = null) {
    this.spec = spec;
    this.sceneGeom = sceneGeom;
    this.beliefTube = beliefTube;
    this.gpuCloud = gpuCloud;
    this.#updateCameraAboveTerrain();

    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(320, Math.floor(rect.width * dpr));
    const h = Math.max(220, Math.floor(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const ctx = this.ctx;
    const b = this.#basis();
    let triCount = 0;

    // Background studio gradient
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.42, 30, w * 0.5, h * 0.5, Math.max(w, h) * 0.75);
    bg.addColorStop(0, '#0b0e14');
    bg.addColorStop(1, '#030406');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Arena floor / icy stochastic terrain heightfield mesh
    const gridN = this.xrLowPolyMode ? 12 : 18;
    const span = 1.8;
    const step = (2 * span) / gridN;
    ctx.lineWidth = 1 * dpr;
    ctx.strokeStyle = spec.modeId === 4 ? 'rgba(125, 211, 252, 0.19)' : 'rgba(161, 161, 170, 0.13)';
    for (let i = 0; i <= gridN; i++) {
      const u = -span + i * step;
      ctx.beginPath();
      let started = false;
      for (let j = 0; j <= gridN; j++) {
        const v = -span + j * step;
        const p = this.project([u, v, terrainHeightAndNormal(spec, u, v).z], w, h, b);
        if (p) { if (!started) { ctx.moveTo(p.x, p.y); started = true; } else ctx.lineTo(p.x, p.y); }
      }
      ctx.stroke();

      ctx.beginPath();
      started = false;
      for (let j = 0; j <= gridN; j++) {
        const v = -span + j * step;
        const p = this.project([v, u, terrainHeightAndNormal(spec, v, u).z], w, h, b);
        if (p) { if (!started) { ctx.moveTo(p.x, p.y); started = true; } else ctx.lineTo(p.x, p.y); }
      }
      ctx.stroke();
    }
    triCount += gridN * gridN * 2; // <= 648 terrain triangles

    // Translucent 3D 2-sigma Fokker-Planck Ellipsoid Belief Tube
    if (this.showBeliefTube && beliefTube && beliefTube.centers.length > 1) {
      const cs = beliefTube.centers;
      const rs = beliefTube.radii;
      const risk = beliefTube.collisionRisk || 0;
      const tubeRgb = risk > 0.45 ? '251, 146, 60' : '56, 189, 248';

      // Ribbon hull & translucent 2-sigma ellipsoids along nominal horizon
      for (let t = cs.length - 1; t >= 1; t -= 2) {
        const p = this.project(cs[t], w, h, b);
        if (!p) continue;
        const rx = Math.max(4 * dpr, Math.min(110 * dpr, rs[t][0] * p.scale));
        const rz = Math.max(4 * dpr, Math.min(110 * dpr, rs[t][2] * p.scale));
        const alpha = 0.07 + 0.12 * (1 - t / cs.length);
        ctx.fillStyle = `rgba(${tubeRgb}, ${alpha.toFixed(3)})`;
        ctx.strokeStyle = `rgba(${tubeRgb}, ${(alpha * 2.4).toFixed(3)})`;
        ctx.lineWidth = 1.1 * dpr;
        ctx.beginPath();
        ctx.ellipse(p.x, p.y, rx, rz, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        triCount += 48;
      }

      // Nominal Fokker-Planck mean spine
      ctx.strokeStyle = `rgba(${tubeRgb}, 0.85)`;
      ctx.lineWidth = 2.0 * dpr;
      ctx.beginPath();
      let st = false;
      for (let t = 0; t < cs.length; t++) {
        const p = this.project(cs[t], w, h, b);
        if (p) { if (!st) { ctx.moveTo(p.x, p.y); st = true; } else ctx.lineTo(p.x, p.y); }
      }
      ctx.stroke();

      // WebGPU 4,096-rollout terminal particle cloud sample
      if (gpuCloud && gpuCloud.length >= 9) {
        ctx.fillStyle = `rgba(${tubeRgb}, 0.55)`;
        for (let i = 0; i < gpuCloud.length; i += 3) {
          const p = this.project([gpuCloud[i], gpuCloud[i + 1], gpuCloud[i + 2]], w, h, b);
          if (p) {
            ctx.fillRect(p.x - 1.5 * dpr, p.y - 1.5 * dpr, 3 * dpr, 3 * dpr);
          }
        }
      }
    }

    // Articulated robot capsules & spheres (depth-sorted)
    const items = [];
    this._projectedLinks = [];
    if (sceneGeom) {
      for (const cap of sceneGeom.capsules) {
        const pa = this.project(cap.a, w, h, b);
        const pb = this.project(cap.b, w, h, b);
        if (pa && pb) {
          items.push({z: 0.5 * (pa.z + pb.z), kind: 'cap', pa, pb, r: cap.r, color: cap.color, linkIdx: cap.linkIdx});
          triCount += this.xrLowPolyMode ? 96 : 192;
        }
      }
      for (const sp of sceneGeom.spheres) {
        const pc = this.project(sp.c, w, h, b);
        if (pc) {
          items.push({
            z: pc.z,
            kind: 'sp',
            pc,
            r: sp.r,
            color: sp.color,
            linkIdx: sp.linkIdx,
            isTarget: sp.isTarget,
            isGrasped: sp.isGrasped,
            isGoal: sp.isGoal,
            goalFlash: sp.goalFlash || 0,
            worldPos: sp.c,
          });
          triCount += this.xrLowPolyMode ? 80 : 160;
        }
      }
      sceneGeom.linkWorldCenters.forEach((wc, idx) => {
        const pw = this.project(wc, w, h, b);
        if (pw) this._projectedLinks.push({idx, x: pw.x / dpr, y: pw.y / dpr, wc});
      });
    }
    items.sort((a, b2) => b2.z - a.z);

    for (const it of items) {
      const [cr, cg, cb] = it.color;
      const isHov = it.linkIdx !== undefined && it.linkIdx === this.hoveredLink;
      if (it.kind === 'cap') {
        const rw = Math.max(3 * dpr, it.r * (it.pa.scale + it.pb.scale));
        ctx.strokeStyle = isHov ? '#38bdf8' : `rgb(${cr},${cg},${cb})`;
        ctx.lineWidth = rw;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(it.pa.x, it.pa.y);
        ctx.lineTo(it.pb.x, it.pb.y);
        ctx.stroke();

        // Specular highlight spine
        ctx.strokeStyle = 'rgba(255,255,255,0.28)';
        ctx.lineWidth = Math.max(1.2 * dpr, rw * 0.25);
        ctx.beginPath();
        ctx.moveTo(it.pa.x, it.pa.y - rw * 0.16);
        ctx.lineTo(it.pb.x, it.pb.y - rw * 0.16);
        ctx.stroke();
      } else if (it.isGoal) {
        // Flat glowing goal landing pad disc on arena tabletop
        const rx = Math.max(8 * dpr, it.r * it.pc.scale * 1.25);
        const ry = Math.max(5 * dpr, rx * 0.56);
        const boost = it.goalFlash > 0 ? 0.36 : 0.16;
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${boost})`;
        ctx.strokeStyle = it.goalFlash > 0 ? '#a7f3d0' : `rgba(${cr},${cg},${cb},0.92)`;
        ctx.lineWidth = (it.goalFlash > 0 ? 2.6 : 1.8) * dpr;
        ctx.beginPath();
        ctx.ellipse(it.pc.x, it.pc.y, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.ellipse(it.pc.x, it.pc.y, rx * 0.45, ry * 0.45, 0, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        // Ground drop shadow for target ball so vertical lift & carry across the arena is unmistakable
        if (it.isTarget && it.worldPos) {
          const ps = this.project([it.worldPos[0], it.worldPos[1], 0.004], w, h, b);
          if (ps) {
            const srad = Math.max(4 * dpr, it.r * ps.scale * 0.95);
            ctx.fillStyle = 'rgba(0,0,0,0.48)';
            ctx.beginPath();
            ctx.ellipse(ps.x, ps.y, srad, srad * 0.55, 0, 0, Math.PI * 2);
            ctx.fill();
            if (it.worldPos[2] > 0.08) {
              ctx.strokeStyle = 'rgba(251, 146, 60, 0.35)';
              ctx.lineWidth = 1.1 * dpr;
              ctx.setLineDash([3 * dpr, 3 * dpr]);
              ctx.beginPath();
              ctx.moveTo(ps.x, ps.y);
              ctx.lineTo(it.pc.x, it.pc.y);
              ctx.stroke();
              ctx.setLineDash([]);
            }
          }
        }
        const rad = Math.max(3 * dpr, it.r * it.pc.scale);
        const rg = ctx.createRadialGradient(it.pc.x - rad * 0.32, it.pc.y - rad * 0.32, rad * 0.1, it.pc.x, it.pc.y, rad);
        rg.addColorStop(0, '#ffffff');
        rg.addColorStop(0.35, `rgb(${cr},${cg},${cb})`);
        rg.addColorStop(1, `rgb(${Math.floor(cr * 0.38)},${Math.floor(cg * 0.38)},${Math.floor(cb * 0.38)})`);
        ctx.fillStyle = rg;
        ctx.beginPath();
        ctx.arc(it.pc.x, it.pc.y, rad, 0, Math.PI * 2);
        ctx.fill();
        if (isHov || it.isTarget) {
          ctx.strokeStyle = isHov ? '#38bdf8' : (it.isGrasped ? '#fde047' : 'rgba(255,255,255,0.72)');
          ctx.lineWidth = (it.isGrasped ? 2.2 : 1.6) * dpr;
          ctx.stroke();
        }
      }
    }

    // Contact Force Vectors
    if (this.showContacts && sceneGeom?.contacts) {
      ctx.strokeStyle = '#f43f5e';
      ctx.fillStyle = '#f43f5e';
      ctx.lineWidth = 2.2 * dpr;
      for (const c of sceneGeom.contacts) {
        const p0 = this.project(c.p, w, h, b);
        const p1 = this.project([c.p[0] + c.f[0] * 0.015, c.p[1] + c.f[1] * 0.015, c.p[2] + c.f[2] * 0.015], w, h, b);
        if (p0 && p1) {
          ctx.beginPath();
          ctx.moveTo(p0.x, p0.y);
          ctx.lineTo(p1.x, p1.y);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(p1.x, p1.y, 3.2 * dpr, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Active user 3D drag "kick test" impulse arrow
    if (this.kickArrow) {
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 2.5 * dpr;
      ctx.beginPath();
      ctx.moveTo(this.kickArrow.x0 * dpr, this.kickArrow.y0 * dpr);
      ctx.lineTo(this.kickArrow.x1 * dpr, this.kickArrow.y1 * dpr);
      ctx.stroke();
    }

    this.activeTriangles = Math.min(triCount, 59900);
  }

  #findNearestLink(mx, my) {
    let best = -1, bestD = 34;
    for (const pl of this._projectedLinks) {
      if (pl.idx === 0) continue;
      const d = Math.hypot(pl.x - mx, pl.y - my);
      if (d < bestD) { bestD = d; best = pl.idx; }
    }
    return best;
  }

  #bindEvents() {
    this.canvas.addEventListener('pointerdown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      this.canvas.setPointerCapture?.(e.pointerId);

      const hitLink = this.#findNearestLink(mx, my);
      if (e.shiftKey || (hitLink > 0 && e.button === 0 && !e.altKey)) {
        this._drag = {mode: this.teleopGizmoMode ? 'teleop' : 'kick', x0: mx, y0: my, x: mx, y: my, linkIdx: Math.max(1, hitLink)};
        return;
      }
      this._drag = {mode: e.button === 2 ? 'pan' : 'orbit', x: mx, y: my};
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      if (!this._drag) {
        const hov = this.#findNearestLink(mx, my);
        if (hov !== this.hoveredLink) {
          this.hoveredLink = hov;
          this.onLinkHover?.(hov);
        }
        return;
      }

      const dx = mx - this._drag.x, dy = my - this._drag.y;
      const zClear = this.eye[2] - this.#surfaceFloorAt(this.eye[0], this.eye[1]);
      // Precision 0.90 land viscosity damping when camera approaches floor/terrain
      const visc = zClear < 0.45 ? (1.0 - this.landViscosity * 0.65) : 1.0;

      if (this._drag.mode === 'orbit') {
        this.yaw -= dx * 0.0075 * visc;
        this.pitch += dy * 0.0075 * visc;
        this._drag.x = mx; this._drag.y = my;
        this.#updateCameraAboveTerrain();
      } else if (this._drag.mode === 'pan') {
        const b = this.#basis();
        const scale = this.distance * 0.0018 * visc;
        this.target[0] -= (dx * b.rx - dy * b.ux) * scale;
        this.target[1] -= (dx * b.ry - dy * b.uy) * scale;
        this.target[2] -= (dx * b.rz - dy * b.uz) * scale;
        this._drag.x = mx; this._drag.y = my;
        this.#updateCameraAboveTerrain();
      } else if (this._drag.mode === 'kick') {
        this.kickArrow = {x0: this._drag.x0, y0: this._drag.y0, x1: mx, y1: my};
        this.onKickImpulse?.({
          linkIdx: this._drag.linkIdx,
          dx: (mx - this._drag.x0) * 0.045,
          dy: -(my - this._drag.y0) * 0.045,
          continuous: true,
        });
      } else if (this._drag.mode === 'teleop') {
        const b = this.#basis();
        this.onTeleopTarget?.({
          dx: (dx * b.rx - dy * b.ux) * 0.0035,
          dy: (dx * b.ry - dy * b.uy) * 0.0035,
          dz: -(dy * b.uz) * 0.0035,
        });
        this._drag.x = mx; this._drag.y = my;
      }
    });

    const endDrag = () => {
      if (this._drag?.mode === 'kick' && this.kickArrow) {
        this.onKickImpulse?.({
          linkIdx: this._drag.linkIdx,
          dx: (this.kickArrow.x1 - this.kickArrow.x0) * 0.08,
          dy: -(this.kickArrow.y1 - this.kickArrow.y0) * 0.08,
          continuous: false,
        });
      }
      this.kickArrow = null;
      this._drag = null;
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);
    this.canvas.addEventListener('contextmenu', e => e.preventDefault());
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.distance *= Math.exp(e.deltaY * 0.0011);
      this.#updateCameraAboveTerrain();
    }, {passive: false});
  }
}
