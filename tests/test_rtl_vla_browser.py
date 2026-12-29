"""Verification of:
  1. Hardware Verilog motor-reflex synthesis (`sel/reflex_rtl.sel` -> `examples/reflex_rtl.v` via `sel2rtl`),
     cycle-by-cycle bit-exact simulation under `iverilog` + Python Q10.14 fixed-point reference,
     and strict torque-saturation clamping inside `[-tau_max, +tau_max]` even under sensor spikes.
  2. Pure-pixel embodied Gymnasium interface (`src/gym_env.py`): zero ground-truth coordinate leaks
     when `honest_pixels=True`, configurable 32x32..512x512 RGB frames, and `go_ham=True` wall-clock
     inference-latency physical lag coupling.
  3. Bilateral WebXR hand-plane SE(3) teleoperation mapping and graceful safe pose hold on tracking loss.
  4. Headless Chrome zero-console-error workbench & WebGPU 4,096-path WGSL compute verification."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import chrome           # noqa: E402
import gym_env as G     # noqa: E402
import orobotics as R   # noqa: E402


def test_verilog_reflex_bit_exact_and_torque_saturation_under_spikes():
    """Verify `examples/reflex_rtl.v` simulates bit-for-bit identically to the `.sel` Q10.14 fixed-point
    reference on every clock cycle, and clamps torque strictly inside `[-tau_max, +tau_max]` under huge spikes."""
    exported = R.exportVerilogReflex()
    assert "module reflex_rtl(" in exported["verilog"]
    assert "r_tau_cmd" in exported["verilog"]

    ref = json.loads(exported["reference_json"])
    sim = R.simulateReflexFixedPoint(ref["stimulus"])
    for reg in ("q_hat", "v_hat", "d_hat", "tau_cmd", "q_true", "v_true"):
        assert sim["trace_q10_14"][reg] == ref["trace_q10_14"][reg], f"Bit mismatch on register {reg}"

    # Verify torque rail saturation was actively hit on both +6.0 N*m and -6.0 N*m during the +/-7.5 N*m shoves
    tau_max_int = 6 * (1 << 14)
    taus = np.array(ref["trace_q10_14"]["tau_cmd"], dtype=np.int64)
    assert np.all(taus >= -tau_max_int) and np.all(taus <= tau_max_int)
    assert int(np.sum(taus == tau_max_int)) >= 3
    assert int(np.sum(taus == -tau_max_int)) >= 3

    # Extreme sensor spike test: inject +/-50 rad encoder spike & +/-80 N*m disturbance; torque never exceeds [-6, +6]!
    spike_stim = {
        "q_ref": [0.5] * 32,
        "v_ref": [0.0] * 32,
        "u_ff": [45.0, -45.0] * 16,
        "d_ext": [50.0, -50.0] * 16,
        "noise_q": [12.0, -12.0] * 16,
    }
    spike_sim = R.simulateReflexFixedPoint(spike_stim)
    spike_taus = np.array(spike_sim["trace_q10_14"]["tau_cmd"], dtype=np.int64)
    assert np.all(spike_taus >= -tau_max_int) and np.all(spike_taus <= tau_max_int)

    # Run Icarus Verilog cycle-by-cycle self-checking testbench!
    iv = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if iv and vvp:
        with tempfile.TemporaryDirectory() as td:
            out_vvp = pathlib.Path(td) / "reflex_rtl.vvp"
            subprocess.run(
                [iv, "-o", str(out_vvp), str(ROOT / "examples" / "reflex_rtl.v"), str(ROOT / "examples" / "reflex_rtl_tb.v")],
                check=True,
            )
            run_res = subprocess.run([vvp, str(out_vvp)], capture_output=True, text=True, check=True)
            assert "RTL OK: 257 steps bit-exact" in run_res.stdout
    elif os.environ.get("CI"):
        pytest.fail("iverilog must be installed in CI to verify reflex_rtl.v")


def test_pure_pixel_gym_honesty_and_goham_inference_latency_cost():
    """Audit `PurePixelRoboticsEnv`:
      1. `honest_pixels=True` (default) exposes ONLY `wrist_rgb`, `head_rgb`, and `proprio` (zero target coordinates!).
      2. Supports configurable camera resolutions from 32x32 up to 512x512.
      3. `go_ham=True` (default) advances physics during model inference latency so a slow 2.5s CPU policy
         suffers real physical drift compared to a fast 15ms WebGPU policy."""
    env = G.PurePixelRoboticsEnv("arm6", image_size=(128, 128))
    assert env.honest_pixels is True and env.go_ham is True

    obs, info = env.reset(seed=42)
    assert set(obs.keys()) == {"wrist_rgb", "head_rgb", "proprio"}
    assert obs["wrist_rgb"].shape == (128, 128, 3) and obs["wrist_rgb"].dtype == np.uint8
    assert obs["head_rgb"].shape == (128, 128, 3) and obs["head_rgb"].dtype == np.uint8
    assert obs["proprio"].shape == (12,) and obs["proprio"].dtype == np.float32

    forbidden_keys = {"target_pos", "object_pos", "privileged_target_pos", "sdf", "contact_normal", "goal_pos"}
    assert forbidden_keys.isdisjoint(obs.keys())
    assert forbidden_keys.isdisjoint(info.keys())

    # Verify target object is genuinely rendered in the RGB pixels (non-uniform non-zero image with orange object pixels)
    head = obs["head_rgb"].astype(np.int32)
    orange_pixels = np.sum((head[:, :, 0] > 140) & (head[:, :, 0] - head[:, :, 2] > 50))
    assert orange_pixels > 10, "Manipulation target must be visible in rendered head RGB camera pixels"

    # Configurable resolution check (32x32 and 256x256)
    for res in ((32, 32), (256, 256)):
        e_res = G.PurePixelRoboticsEnv("cartpole", image_size=res)
        o_res, _ = e_res.reset(seed=1)
        assert o_res["wrist_rgb"].shape == (res[0], res[1], 3)

    # GoHam latency-cost comparison on identical seed: fast 10ms policy vs slow 2.0s stalled policy
    env_fast = G.PurePixelRoboticsEnv("arm6", image_size=(64, 64))
    env_slow = G.PurePixelRoboticsEnv("arm6", image_size=(64, 64))
    env_fast.reset(seed=99)
    env_slow.reset(seed=99)

    _, r_fast, _, _, info_fast = env_fast.step(np.zeros(6), simulated_inference_latency_s=0.010)
    _, r_slow, _, _, info_slow = env_slow.step(np.zeros(6), simulated_inference_latency_s=2.000)
    assert info_slow["sim_time"] > info_fast["sim_time"] + 1.9
    assert not np.allclose(env_fast._object_pos, env_slow._object_pos)


def test_webxr_hand_plane_teleop_mapping_and_safe_tracking_loss_hold():
    """Verify bilateral WebXR hand-plane SE(3) pose + pinch gripper mapping and zero-velocity safe hold."""
    left = {"wrist": [-0.18, 0.22, 1.15], "palm_normal": [0.0, 0.0, 1.0], "confidence": 0.95}
    right = {
        "wrist": [0.18, 0.22, 1.15],
        "thumb_tip": [0.16, 0.24, 1.15],
        "index_tip": [0.16, 0.29, 1.15],
        "palm_normal": [0.0, 0.0, 1.0],
        "confidence": 0.92,
    }
    cal = {"last_pos": [0.38, 0.0, 0.30], "last_gripper": 0.5}
    active = R.mapXRHandPlaneToSE3(left, right, cal)
    assert active["hold_safe"] is False
    assert active["rotation"].shape == (3, 3)
    assert abs(np.linalg.det(active["rotation"]) - 1.0) < 1e-6
    assert 0.0 <= active["gripper"] <= 1.0

    # Lose right-hand tracking confidence -> hold last safe damped pose with zero velocity target
    lost = R.mapXRHandPlaneToSE3(left, {**right, "confidence": 0.1}, {"last_pos": active["position"], "last_gripper": active["gripper"]})
    assert lost["hold_safe"] is True
    assert np.allclose(lost["position"], active["position"])
    assert np.all(lost["velocity_target"] == 0.0)


@pytest.mark.skipif(not chrome.find(), reason="Chrome not installed")
def test_headless_chrome_workbench_zero_errors_aria_camera_and_webgpu():
    """Drive `viewer/index.html` and `viewer/mppi.wgsl.mjs` in real headless Chrome:
      - 0 console/page errors
      - pure-pixel observation honesty in JS (`wristRgba`, `headRgba`, `proprio` only)
      - all 6 task presets render with `[data-link]`, `[data-joint]`, `[data-actuator]` ARIA nodes
      - spectator camera strictly clamped above floor/terrain (`>= 0.65m` guard, `<= 60k` triangles)
      - honest HUD solver attribution badges & URDF refusal alert
      - 4,096-path WebGPU WGSL compute shader compiles and returns finite path costs when adapter available."""
    ui = chrome.run("ui.html")
    assert ui["errors"] == [], f"Console errors: {ui['errors']}"
    assert ui["viewportSized"] is True
    assert ui["purePixelHonest"] is True, f"JS observation leaked keys: {ui.get('obsKeys')}"
    assert ui["cameraClamped"] is True, f"Camera clipped underground or exceeded triangle budget: {ui['presets']}"
    assert ui["xrHoldSafe"] is True
    assert "RobotRefusalError" in ui["refusalText"] and "non-positive mass" in ui["refusalText"]

    for preset_id, stats in ui["presets"].items():
        assert stats["links"] >= 2, (preset_id, stats)
        assert stats["joints"] >= 1, (preset_id, stats)
        assert stats["triangles"] <= 60_000, (preset_id, stats)
        assert stats["distance"] >= 0.649, (preset_id, stats)

    assert "HUMAN TELEOP" in ui["badges"]["teleop"]
    assert "TUBE-iLQR REFLEX" in ui["badges"]["ilqr"]
    assert "MPPI" in ui["badges"]["mppi"]

    pnp = ui["pickAndPlace"]
    assert "PINCH GRASP" in pnp["phases"] and "LIFT & CARRY ACROSS WIND/SLIP" in pnp["phases"], pnp
    assert pnp["maxJawAngle"] > 1.8 and pnp["maxBallZ"] > 0.14 and pnp["placedCount"] >= 1, pnp

    gpu = chrome.run("gpu.html")
    if gpu.get("adapter"):
        assert gpu["compiled"] is True
        assert gpu["finiteCosts"] is True
        assert gpu["minCost"] > 0 and gpu["maxCost"] >= gpu["minCost"]
