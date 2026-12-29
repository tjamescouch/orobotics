"""Pure-pixel Gymnasium-compatible embodied robotics RL & VLA benchmark interface.

Exposes ONLY:
  observations = {
      "wrist_rgb": uint8[H, W, 3],
      "head_rgb":  uint8[H, W, 3],
      "proprio":   float32[d],      # noisy joint encoder angles & velocities only
  }

In pure-pixel mode (`honest_pixels=True`, the default), `captureEmbodiedObservation` and
`PurePixelRoboticsEnv` NEVER expose target 3D coordinates, signed distances, object poses,
or contact normals in `obs` or `info`—and in real-time embodied mode (`go_ham=True`, the default),
wall-clock or configured inference latency advances physics continuously while the policy thinks!
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

try:
    from . import _dynamics_gen as K
    from . import orobotics as R
except ImportError:
    import _dynamics_gen as K  # type: ignore
    import orobotics as R  # type: ignore


def _look_at_basis(cam_pos: np.ndarray, look_target: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = look_target - cam_pos
    fn = float(np.linalg.norm(fwd))
    fwd = (fwd / fn) if fn > 1e-8 else np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up_hint)
    rn = float(np.linalg.norm(right))
    right = (right / rn) if rn > 1e-8 else np.array([0.0, 1.0, 0.0])
    up = np.cross(right, fwd)
    return right, up, fwd


def _render_pure_pixel_camera(
    cam_pos: np.ndarray,
    look_target: np.ndarray,
    up_hint: np.ndarray,
    spheres: list[tuple[np.ndarray, float, tuple[int, int, int]]],
    capsules: list[tuple[np.ndarray, np.ndarray, float, tuple[int, int, int]]],
    width: int,
    height: int,
    *,
    fov_deg: float = 62.0,
    terrain_amps: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Fast vectorized analytical 3D raycast software renderer producing crisp offscreen `uint8[H, W, 3]`
    RGB camera frames with zero HUD text, zero wireframes, and zero privileged metadata."""
    right, up, fwd = _look_at_basis(cam_pos, look_target, up_hint)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    aspect = width / max(height, 1)

    ys = np.linspace(1.0, -1.0, height, dtype=np.float32) * tan_half
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32) * (tan_half * aspect)
    gx, gy = np.meshgrid(xs, ys)

    # Ray directions Rd: [H, W, 3]
    rd = (
        fwd[None, None, :].astype(np.float32)
        + gx[:, :, None] * right[None, None, :].astype(np.float32)
        + gy[:, :, None] * up[None, None, :].astype(np.float32)
    )
    rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
    ro = cam_pos.astype(np.float32)

    # Sky / arena background gradient
    sky_t = np.clip(0.5 * (rd[:, :, 2] + 1.0), 0.0, 1.0)
    img = np.empty((height, width, 3), dtype=np.float32)
    img[:, :, 0] = 14.0 + 26.0 * sky_t
    img[:, :, 1] = 16.0 + 30.0 * sky_t
    img[:, :, 2] = 20.0 + 38.0 * sky_t

    t_best = np.full((height, width), 1e9, dtype=np.float32)
    light_dir = np.array([0.48, -0.36, 0.80], dtype=np.float32)
    light_dir /= float(np.linalg.norm(light_dir))

    # Floor / terrain intersection (z = z_floor)
    rz = rd[:, :, 2]
    hit_floor = rz < -1e-4
    t_floor = np.where(hit_floor, -ro[2] / np.where(hit_floor, rz, -1.0), 1e9)
    valid_floor = hit_floor & (t_floor > 0.02) & (t_floor < 18.0)
    if np.any(valid_floor):
        px = ro[0] + t_floor * rd[:, :, 0]
        py = ro[1] + t_floor * rd[:, :, 1]
        if terrain_amps[0] != 0.0 or terrain_amps[1] != 0.0:
            zt = K.terrain_ice(px, py, terrain_amps[0], terrain_amps[1])[0]
            t_floor = np.where(hit_floor, (zt - ro[2]) / np.where(hit_floor, rz, -1.0), 1e9)
            valid_floor = hit_floor & (t_floor > 0.02) & (t_floor < 18.0)
            px = ro[0] + t_floor * rd[:, :, 0]
            py = ro[1] + t_floor * rd[:, :, 1]
        px_safe = np.where(valid_floor, px, 0.0)
        py_safe = np.where(valid_floor, py, 0.0)
        tf_safe = np.where(valid_floor, t_floor, 0.0)
        checker = ((np.floor(px_safe * 2.5) + np.floor(py_safe * 2.5)).astype(np.int32) & 1).astype(np.float32)
        fade = np.exp(-0.14 * tf_safe)
        base = (34.0 + 18.0 * checker) * fade
        t_best = np.where(valid_floor, t_floor, t_best)
        for c, mul in enumerate((0.92, 0.96, 1.04) if terrain_amps[0] > 0 else (1.0, 1.0, 1.0)):
            img[:, :, c] = np.where(valid_floor, base * mul, img[:, :, c])

    # Analytical capsule intersections for robot links
    for p0, p1, rad, col in capsules:
        a = p0.astype(np.float32)
        b = p1.astype(np.float32)
        ba = b - a
        oa = ro - a
        baba = float(np.dot(ba, ba))
        if baba < 1e-8:
            spheres.append((p0, rad, col))
            continue
        bard = np.sum(rd * ba[None, None, :], axis=-1)
        baoa = float(np.dot(ba, oa))
        rdoa = np.sum(rd * oa[None, None, :], axis=-1)
        oaoa = float(np.dot(oa, oa))

        k2 = baba - bard * bard
        k1 = baba * rdoa - baoa * bard
        k0 = baba * oaoa - baoa * baoa - rad * rad * baba
        h = k1 * k1 - k2 * k0
        mask = (h > 0.0) & (np.abs(k2) > 1e-7)
        if not np.any(mask):
            continue
        sh = np.sqrt(np.maximum(h, 0.0))
        t_cand = (-k1 - sh) / np.where(mask, k2, 1.0)
        y_proj = baoa + t_cand * bard
        body_hit = mask & (t_cand > 0.015) & (y_proj > 0.0) & (y_proj < baba) & (t_cand < t_best)
        if np.any(body_hit):
            hit_p = ro[None, None, :] + t_cand[:, :, None] * rd
            proj = (y_proj / baba)[:, :, None] * ba[None, None, :] + a[None, None, :]
            nrm = (hit_p - proj) / max(rad, 1e-5)
            diff = np.clip(np.sum(nrm * light_dir[None, None, :], axis=-1), 0.0, 1.0)
            shade = 0.28 + 0.72 * diff
            t_best = np.where(body_hit, t_cand, t_best)
            for c in range(3):
                img[:, :, c] = np.where(body_hit, col[c] * shade, img[:, :, c])

    # Analytical sphere intersections for joints, end-effector, and manipulation target cube/sphere
    for center, rad, col in spheres:
        ce = center.astype(np.float32)
        oc = ro - ce
        b_term = np.sum(rd * oc[None, None, :], axis=-1)
        c_term = float(np.dot(oc, oc)) - rad * rad
        disc = b_term * b_term - c_term
        hit = disc > 0.0
        if not np.any(hit):
            continue
        t_s = -b_term - np.sqrt(np.maximum(disc, 0.0))
        closer = hit & (t_s > 0.015) & (t_s < t_best)
        if np.any(closer):
            hit_p = ro[None, None, :] + t_s[:, :, None] * rd
            nrm = (hit_p - ce[None, None, :]) / max(rad, 1e-5)
            diff = np.clip(np.sum(nrm * light_dir[None, None, :], axis=-1), 0.0, 1.0)
            shade = 0.25 + 0.75 * diff
            t_best = np.where(closer, t_s, t_best)
            for c in range(3):
                img[:, :, c] = np.where(closer, col[c] * shade, img[:, :, c])

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def captureEmbodiedObservation(
    world: dict[str, Any],
    robotId: str = "robot0",
    *,
    resolution: tuple[int, int] = (128, 128),
    sensor_noise_std: float = 0.005,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Render pure-pixel offscreen `wrist_rgb` and `head_rgb` camera buffers (`uint8[H, W, 3]`)
    and noisy proprioceptive joint encoder readings (`float32[nq + nv]`) ONLY.
    Zero target coordinates, zero signed distances, zero contact normals, zero HUD text."""
    _ = robotId
    model: R.RobotModel = world["model"]
    q = np.asarray(world["q"], dtype=np.float64)
    v = np.asarray(world["v"], dtype=np.float64)
    h, w = int(resolution[0]), int(resolution[1])
    gen = rng or world.get("rng") or np.random.default_rng(0)

    fk = R.forwardKinematics(model, q)
    poses = fk["poses"]

    capsules: list[tuple[np.ndarray, np.ndarray, float, tuple[int, int, int]]] = []
    spheres: list[tuple[np.ndarray, float, tuple[int, int, int]]] = []

    for j in model.joints:
        _, p_c = poses[model.links[j.child].name]
        spheres.append((p_c, 0.042, (215, 218, 224)))
        if j.parent >= 0:
            _, p_p = poses[model.links[j.parent].name]
            if float(np.linalg.norm(p_c - p_p)) > 1e-3:
                capsules.append((p_p, p_c, 0.032, (160, 165, 176)))

    # Visible target object in the physical 3D scene (seen ONLY through RGB pixels!)
    if "object_pos" in world:
        obj_p = np.asarray(world["object_pos"], dtype=np.float64)
        spheres.append((obj_p, float(world.get("object_radius", 0.055)), (245, 115, 66)))
    if "goal_pad_pos" in world:
        gp = np.asarray(world["goal_pad_pos"], dtype=np.float64)
        spheres.append((gp, 0.065, (80, 220, 145)))

    ee_pos = fk["ee_pos"]
    ee_rot = fk["ee_rot"]
    # First-person wrist camera mounted slightly behind & above end-effector looking along tool forward/down
    wrist_pos = ee_pos - 0.08 * ee_rot[:, 2] + 0.05 * ee_rot[:, 0]
    wrist_look = ee_pos + 0.28 * ee_rot[:, 2]
    wrist_up = ee_rot[:, 0]

    # Stereo head/mast RGB camera mounted above robot base overlooking workspace
    base_pos = poses[model.links[0].name][1]
    head_pos = base_pos + np.array([-0.42, -0.38, 0.68])
    head_look = base_pos + np.array([0.28, 0.0, 0.12])
    head_up = np.array([0.0, 0.0, 1.0])

    terr = (
        float(model.params.get("amp_hill", 0.0)),
        float(model.params.get("amp_bump", 0.0)),
    )

    wrist_rgb = _render_pure_pixel_camera(wrist_pos, wrist_look, wrist_up, list(spheres), capsules, w, h, terrain_amps=terr)
    head_rgb = _render_pure_pixel_camera(head_pos, head_look, head_up, list(spheres), capsules, w, h, terrain_amps=terr)

    q_meas = q + (gen.normal(0.0, sensor_noise_std, size=q.shape) if sensor_noise_std > 0 else 0.0)
    v_meas = v + (gen.normal(0.0, 2.0 * sensor_noise_std, size=v.shape) if sensor_noise_std > 0 else 0.0)
    proprio = np.concatenate([q_meas, v_meas]).astype(np.float32)

    return {
        "wrist_rgb": wrist_rgb,
        "head_rgb": head_rgb,
        "proprio": proprio,
    }


class _SimpleBoxSpace:
    """Zero-dependency Gymnasium-compatible Box space descriptor."""
    def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype: Any):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = np.dtype(dtype)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        g = rng or np.random.default_rng()
        if np.issubdtype(self.dtype, np.integer):
            return g.integers(int(self.low), int(self.high) + 1, size=self.shape, dtype=self.dtype)
        return g.uniform(self.low, self.high, size=self.shape).astype(self.dtype)


class PurePixelRoboticsEnv:
    """Zero-dependency Gymnasium-compatible (`reset`, `step`, `render`, `observation_space`, `action_space`)
    pure-pixel embodied robotics environment with wall-clock `go_ham` inference-latency physics coupling."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        task: str = "arm6",
        *,
        image_size: tuple[int, int] = (128, 128),
        dt: float = 0.005,
        control_substeps: int = 4,
        honest_pixels: bool = True,
        go_ham: bool = True,
        sensor_noise_std: float = 0.004,
        noise_cfg: dict[str, float] | None = None,
        max_steps: int = 200,
    ):
        h, w = int(image_size[0]), int(image_size[1])
        if not (32 <= h <= 512 and 32 <= w <= 512):
            raise ValueError(f"image_size must be in [32, 512], got {image_size}")
        self.task = task
        self.model = R.makeBenchmarkRobot(task)
        self.image_size = (h, w)
        self.dt = float(dt)
        self.control_substeps = int(control_substeps)
        self.honest_pixels = bool(honest_pixels)
        self.go_ham = bool(go_ham)
        self.sensor_noise_std = float(sensor_noise_std)
        self.noise_cfg = dict(noise_cfg or {"sig_u0": 0.02, "sig_um": 0.04, "sig_slip": 0.03, "sig_wind": 0.05})
        self.max_steps = int(max_steps)

        self.observation_space = {
            "wrist_rgb": _SimpleBoxSpace(0, 255, (h, w, 3), np.uint8),
            "head_rgb": _SimpleBoxSpace(0, 255, (h, w, 3), np.uint8),
            "proprio": _SimpleBoxSpace(-100.0, 100.0, (self.model.nq + self.model.nv,), np.float32),
        }
        self.action_space = _SimpleBoxSpace(-25.0, 25.0, (max(self.model.nu, 1),), np.float32)

        self._rng = np.random.default_rng(0)
        self._q = np.zeros(self.model.nq, dtype=np.float64)
        self._v = np.zeros(self.model.nv, dtype=np.float64)
        self._u_hold = np.zeros(max(self.model.nu, 1), dtype=np.float64)
        self._object_pos = np.array([0.42, 0.14, 0.06], dtype=np.float64)
        self._object_vel = np.array([0.0, -0.08, 0.0], dtype=np.float64)
        self._step_count = 0
        self._sim_time = 0.0
        self._last_obs_wall = time.perf_counter()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        _ = options
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._sim_time = 0.0
        self._q = self._rng.normal(0.0, 0.06, size=self.model.nq)
        if self.model.benchmark_kind == "cartpole":
            self._q[1] = math.pi - 0.15
        elif self.model.benchmark_kind == "arm6":
            self._q[:] = np.array([0.15, 0.55, 0.85, 0.0, 0.35, 0.0]) + self._rng.normal(0.0, 0.03, size=6)
        self._v = np.zeros(self.model.nv, dtype=np.float64)
        self._u_hold = np.zeros(max(self.model.nu, 1), dtype=np.float64)
        self._object_pos = np.array([
            0.40 + float(self._rng.uniform(-0.08, 0.08)),
            0.12 + float(self._rng.uniform(-0.14, 0.14)),
            0.055,
        ], dtype=np.float64)
        self._object_vel = np.array([0.0, -0.18, 0.0], dtype=np.float64)
        obs = self._observe()
        self._last_obs_wall = time.perf_counter()
        return obs, self._public_info(latency_s=0.0)

    def _advance_physics(self, duration_s: float, u_cmd: np.ndarray) -> None:
        n_sub = max(1, int(round(duration_s / self.dt)))
        for _ in range(n_sub):
            z = self._rng.normal(0.0, 1.0, size=self.model.nv)
            self._q, self._v = R.stepStochasticMilstein(
                self.model, self._q, self._v, u_cmd, self.dt, z, self.noise_cfg,
            )
            # Dynamic target moves continuously in real physical time while slow VLA policies stall!
            self._object_pos = self._object_pos + self.dt * self._object_vel
            if abs(self._object_pos[1]) > 0.34:
                self._object_vel[1] *= -1.0
            self._sim_time += self.dt

    def _observe(self) -> dict[str, np.ndarray]:
        world = {
            "model": self.model,
            "q": self._q,
            "v": self._v,
            "object_pos": self._object_pos,
            "rng": self._rng,
        }
        obs = captureEmbodiedObservation(
            world,
            resolution=self.image_size,
            sensor_noise_std=self.sensor_noise_std,
            rng=self._rng,
        )
        if not self.honest_pixels:
            obs["privileged_target_pos"] = self._object_pos.astype(np.float32)
        return obs

    def _public_info(self, *, latency_s: float) -> dict[str, Any]:
        info: dict[str, Any] = {
            "sim_time": self._sim_time,
            "inference_latency_ms": latency_s * 1000.0,
            "honest_pixels": self.honest_pixels,
            "go_ham": self.go_ham,
        }
        if not self.honest_pixels:
            info["target_pos"] = self._object_pos.copy()
        return info

    def step(self, action: np.ndarray, *, simulated_inference_latency_s: float | None = None):
        now = time.perf_counter()
        if simulated_inference_latency_s is not None:
            infer_lag = max(0.0, float(simulated_inference_latency_s))
        elif self.go_ham:
            infer_lag = max(0.0, now - self._last_obs_wall)
        else:
            infer_lag = 0.0

        # During inference delay, the previous held torque continues acting while the world keeps moving!
        if self.go_ham and infer_lag > 0.0:
            self._advance_physics(min(infer_lag, 30.0), self._u_hold)

        u_new = np.clip(np.asarray(action, dtype=np.float64).ravel(), -25.0, 25.0)
        if u_new.size != self._u_hold.size:
            raise ValueError(f"Expected action size {self._u_hold.size}, got {u_new.size}")
        self._u_hold = u_new
        self._advance_physics(self.control_substeps * self.dt, self._u_hold)
        self._step_count += 1

        fk = R.forwardKinematics(self.model, self._q)
        if self.model.benchmark_kind == "cartpole":
            th_err = abs(math.atan2(math.sin(self._q[1]), math.cos(self._q[1])))
            reward = float(-th_err - 0.1 * abs(self._q[0]))
            terminated = False
        else:
            dist = float(np.linalg.norm(fk["ee_pos"] - self._object_pos))
            reward = float(-dist - 0.002 * float(np.dot(self._u_hold, self._u_hold)) + (1.0 if dist < 0.07 else 0.0))
            terminated = dist < 0.045

        truncated = self._step_count >= self.max_steps
        obs = self._observe()
        self._last_obs_wall = time.perf_counter()
        return obs, reward, terminated, truncated, self._public_info(latency_s=infer_lag)

    def render(self) -> np.ndarray:
        return self._observe()["head_rgb"]
