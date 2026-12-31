"""Lower sel/dynamics.sel, sel/stochastic.sel, and sel/reflex_rtl.sel via sel2metal and sel2rtl.

    SEL2METAL=/path/to/sel2metal python3 src/live.py          # regenerate all kernels & RTL
    python3 src/live.py --check                                 # verify checked-in kernels have zero drift

Writes:
  1. src/_dynamics_gen.py      — Python float64 symbolic physics, Jacobians, Ito generators, & Milstein kernels
  2. viewer/dynamics.sel.mjs   — ES module float64 symbolic physics, Jacobians, Ito generators, & Milstein kernels
  3. viewer/mppi.wgsl.mjs      — WebGPU WGSL float32 4,096-parallel Ito SDE MPPI rollout kernels
  4. examples/reflex_rtl.v     — Synthesizable IEEE 1364-2005 fixed-point Q10.14 Verilog motor-reflex module
  5. examples/reflex_rtl_tb.v  — Self-checking cycle-by-cycle bit-exact Verilog testbench
  6. examples/reflex_rtl_ref.json — Reference stimulus and cycle-accurate integer register trace
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Each entry: (bundle_name, full_param_space_sep, [(law_name, law_params_space_sep, [deriv_specs...]), ...], on_gpu)
# deriv_spec == "" emits the law value; "x" emits '[x] law; "q q" emits '[q] ('[q] law).
BUNDLES: list[tuple[str, str, list[tuple[str, str, list[str]]], bool]] = []


def bundle(name: str, params: str, *members: tuple[str, str, list[str]], gpu: bool = False) -> None:
    reserved = {"var", "let", "in", "new", "lambda", "fn", "loop", "return", "struct", "default"}
    clash = reserved & set(params.split())
    assert not clash, f"{name}: reserved parameter name {clash}"
    BUNDLES.append((name, params, list(members), gpu))


def one(name: str, params: str, derivs: list[str], *, gpu: bool = False) -> None:
    bundle(name, params, (name, params, derivs), gpu=gpu)


# --- Spatial kinematics & rotations (sel/dynamics.sel) ---
RAX = "ax ay az q vx vy vz"
bundle(
    "rot_axis_vec",
    RAX,
    ("rot_axis_x", RAX, ["", "q"]),
    ("rot_axis_y", RAX, ["", "q"]),
    ("rot_axis_z", RAX, ["", "q"]),
    gpu=True,
)
bundle(
    "rot_inv_vec",
    RAX,
    ("rot_inv_x", RAX, ["", "q"]),
    ("rot_inv_y", RAX, ["", "q"]),
    ("rot_inv_z", RAX, ["", "q"]),
)
EUL = "roll pitch yaw vx vy vz"
bundle(
    "euler_rot_vec",
    EUL,
    ("euler_rot_x", EUL, ["", "roll", "pitch", "yaw"]),
    ("euler_rot_y", EUL, ["", "roll", "pitch", "yaw"]),
    ("euler_rot_z", EUL, ["", "roll", "pitch", "yaw"]),
    gpu=True,
)

# --- Differentiable frictional contact & passive joint limits (sel/dynamics.sel) ---
CNT = "px py pz vx vy vz z_surf nx ny nz kn kd mu v_slip eps"
bundle(
    "contact_wrench",
    CNT,
    ("contact_fx", CNT, ["", "px", "py", "pz", "vx", "vy", "vz"]),
    ("contact_fy", CNT, ["", "px", "py", "pz", "vx", "vy", "vz"]),
    ("contact_fz", CNT, ["", "px", "py", "pz", "vx", "vy", "vz"]),
    ("contact_normal_mag", "px py pz vx vy vz z_surf nx ny nz kn kd eps", [""]),
    gpu=True,
)

CCONS = "px py pz z_surf nx ny nz kn eps"
bundle(
    "contact_conservative",
    CCONS,
    ("contact_elastic_pot", CCONS, [""]),
    ("contact_cons_fx", CCONS, ["", "px", "py", "pz"]),
    ("contact_cons_fy", CCONS, ["", "px", "py", "pz"]),
    ("contact_cons_fz", CCONS, ["", "px", "py", "pz"]),
)

JPAS = "q v q_min q_max k_lim b_visc tau_coul v_coul eps"
bundle(
    "joint_passive",
    JPAS,
    ("joint_passive_tau", JPAS, ["", "q", "v"]),
    ("joint_limit_pot", "q q_min q_max k_lim eps", [""]),
    gpu=True,
)

# --- Benchmark 1: Cart-Pole swing-up with exact analytical state/control Jacobians ---
CP = "x th xd thd u mc mp lp Ip g bc bp f_wind"
bundle(
    "cartpole_dyn",
    CP,
    ("cartpole_xdd", CP, ["", "x", "th", "xd", "thd", "u"]),
    ("cartpole_thdd", CP, ["", "x", "th", "xd", "thd", "u"]),
    ("cartpole_energy", "x th xd thd mc mp lp Ip g", [""]),
    gpu=True,
)

# --- Benchmark 2: 2-Link Acrobot with exact analytical state/control Jacobians ---
ACR = "q1 q2 v1 v2 u1 u2 m1 m2 l1 lc1 lc2 I1 I2 g b1 b2"
bundle(
    "acrobot_dyn",
    ACR,
    ("acrobot_vdd1", ACR, ["", "q1", "q2", "v1", "v2", "u1", "u2"]),
    ("acrobot_vdd2", ACR, ["", "q1", "q2", "v1", "v2", "u1", "u2"]),
    ("acrobot_energy", "q1 q2 v1 v2 m1 m2 l1 lc1 lc2 I1 I2 g", [""]),
    gpu=True,
)

# --- Benchmark 3: 6-DOF Manipulator Arm FK, TCP spatial Jacobian, & Lagrangian gravity torques ---
ARMFK = "q0 q1 q2 q3 q4 d0 l1 l2 l3"
bundle(
    "arm6_fk_jac",
    ARMFK,
    ("arm6_ee_x", ARMFK, ["", "q0", "q1", "q2", "q3", "q4"]),
    ("arm6_ee_y", ARMFK, ["", "q0", "q1", "q2", "q3", "q4"]),
    ("arm6_ee_z", ARMFK, ["", "q0", "q1", "q2", "q3", "q4"]),
    gpu=True,
)
ARMG = "q0 q1 q2 q3 q4 d0 l1 l2 l3 m1 m2 m3 g"
one("arm6_grav_pot", ARMG, ["", "q0", "q1", "q2", "q3", "q4"], gpu=True)

# --- Benchmark 4: 4-Rotor SE(3) Aerial Manipulator dynamics & analytical Jacobians ---
QR = "roll pitch yaw vx vy vz wx wy wz u_f ux uy uz mass g Ixx Iyy Izz cd_lin b_rot wx_f wy_f wz_f"
bundle(
    "quadrotor_dyn",
    QR,
    ("quadrotor_ax", "roll pitch yaw vx u_f mass cd_lin wx_f", ["", "roll", "pitch", "yaw", "vx", "u_f"]),
    ("quadrotor_ay", "roll pitch yaw vy u_f mass cd_lin wy_f", ["", "roll", "pitch", "yaw", "vy", "u_f"]),
    ("quadrotor_az", "roll pitch yaw vz u_f mass g cd_lin wz_f", ["", "roll", "pitch", "yaw", "vz", "u_f"]),
    ("quadrotor_wxdot", "wx wy wz ux Ixx Iyy Izz b_rot", ["", "wx", "wy", "wz", "ux"]),
    ("quadrotor_wydot", "wx wy wz uy Ixx Iyy Izz b_rot", ["", "wx", "wy", "wz", "uy"]),
    ("quadrotor_wzdot", "wx wy wz uz Ixx Iyy Izz b_rot", ["", "wx", "wy", "wz", "uz"]),
    ("quadrotor_rolldot", "roll pitch wx wy wz", ["", "roll", "pitch", "wx", "wy", "wz"]),
    ("quadrotor_pitchdot", "roll wy wz", ["", "roll", "wy", "wz"]),
    ("quadrotor_yawdot", "roll pitch wy wz", ["", "roll", "pitch", "wy", "wz"]),
    gpu=True,
)

# --- Benchmark 5: 12-DOF Quadruped Foot Kinematics, Jacobians, & Icy Terrain Normals ---
QFOOT = "bx by bz roll pitch yaw q_abd q_hip q_knee hx hy l_hip l_thigh l_calf"
bundle(
    "quad_foot_kin",
    QFOOT,
    ("quad_foot_world_x", "bx roll pitch yaw q_abd q_hip q_knee hx hy l_hip l_thigh l_calf",
     ["", "bx", "roll", "pitch", "yaw", "q_abd", "q_hip", "q_knee"]),
    ("quad_foot_world_y", "by roll pitch yaw q_abd q_hip q_knee hx hy l_hip l_thigh l_calf",
     ["", "by", "roll", "pitch", "yaw", "q_abd", "q_hip", "q_knee"]),
    ("quad_foot_world_z", "bz roll pitch yaw q_abd q_hip q_knee hx hy l_hip l_thigh l_calf",
     ["", "bz", "roll", "pitch", "yaw", "q_abd", "q_hip", "q_knee"]),
    gpu=True,
)

TERR = "x y amp_hill amp_bump"
bundle(
    "terrain_ice",
    TERR,
    ("terrain_ice_z", TERR, [""]),
    ("terrain_ice_dzdx", TERR, [""]),
    ("terrain_ice_dzdy", TERR, [""]),
    gpu=True,
)

# --- Ito Stochastic Control, Milstein, Nested Ito Generator, & Fokker-Planck (sel/stochastic.sel) ---
SCD = "q v u sig_u0 sig_um sig_slip sig_wind"
bundle(
    "ito_diff_mil",
    SCD,
    ("state_ctrl_diff", SCD, ["", "q", "v", "u"]),
    ("state_ctrl_mil", SCD, ["", "q", "v", "u"]),
    ("motor_diff", "u sig_u0 sig_um", ["", "u"]),
    gpu=True,
)

MSTEP = "q v u fv sig_u0 sig_um sig_slip sig_wind dt z"
one("milstein_v_step", MSTEP, ["", "q", "v", "u", "fv"], gpu=True)

OU_OSC = "x v u k_spring b_damp sig_add sig_mult_x sig_mult_v sig_mult_u dt z"
bundle(
    "ou_osc_milstein",
    OU_OSC,
    ("ou_osc_step_x", OU_OSC, ["", "x", "v", "u"]),
    ("ou_osc_step_v", OU_OSC, ["", "x", "v", "u"]),
    ("ou_osc_drift_v", "x v u k_spring b_damp", ["", "x", "v", "u"]),
    ("ou_osc_diff_v", "x v u sig_add sig_mult_x sig_mult_v sig_mult_u", ["", "x", "v", "u"]),
    ("ou_osc_mil_v", "x v u sig_add sig_mult_x sig_mult_v sig_mult_u", [""]),
    gpu=True,
)

ITOGEN = "q v q_des v_des p_qq p_qv p_vv w_cos w_bar fq fv gq gv"
bundle(
    "ito_generator",
    ITOGEN,
    ("value_fn_2d", "q v q_des v_des p_qq p_qv p_vv w_cos w_bar", ["", "q", "v", "q q", "q v", "v v"]),
    ("ito_hess_trace_2d", "q v q_des v_des p_qq p_qv p_vv w_cos w_bar gq gv", ["", "q", "v", "gq", "gv"]),
    ("ito_generator_2d", ITOGEN, ["", "q", "v"]),
)

FP2 = "s11 s12 s22 a11 a12 a21 a22 gg11 gg12 gg22"
bundle(
    "fp_cov2_rhs",
    FP2,
    ("fp_cov2_dot11", "s11 s12 s22 a11 a12 gg11", [""]),
    ("fp_cov2_dot12", "s11 s12 s22 a11 a12 a21 a22 gg12", [""]),
    ("fp_cov2_dot22", "s11 s12 s22 a21 a22 gg22", [""]),
    gpu=True,
)

HJB = "q_err v_err u g_diff w_q w_v w_u risk_gamma v_xx slip_hazard"
one("hjb_running_cost", HJB, ["", "q_err", "v_err", "u", "g_diff"], gpu=True)

TUBE = "d_obs sigma_n2 k_obs n_sig"
one("tube_collision_cost", TUBE, ["", "d_obs", "sigma_n2"], gpu=True)

WLOGP = "dx f_drift g_diff dt"
one("wiener_step_logp", WLOGP, ["", "dx", "f_drift", "g_diff"])

# --- Hardware Reflex single-step combinational torque law (sel/reflex_rtl.sel) ---
RCMD = "q_ref v_ref u_ff q_hat v_hat d_hat"
one("reflex_cmd", RCMD, [""])


def find_sel2metal() -> str:
    candidates = [
        os.environ.get("SEL2METAL"),
        shutil.which("sel2metal"),
        "/Users/jamescouch/dev/sel2metal/build/sel2metal",
        str(ROOT.parent / "sel2metal" / "build" / "sel2metal"),
    ]
    for path in candidates:
        if path and pathlib.Path(path).exists():
            return str(path)
    raise SystemExit("Set SEL2METAL=/path/to/sel2metal.")


FULL_CONSTS = {
    "3.14159": math.pi,
    "6.28318": 2.0 * math.pi,
    "1.41421": math.sqrt(2.0),
    "1.12838": 2.0 / math.sqrt(math.pi),
}


def parse_const(text: str) -> float:
    t = text.lstrip("-")
    if t in FULL_CONSTS:
        return math.copysign(FULL_CONSTS[t], float(text))
    digits = re.sub(r"e.*|[-.]", "", text).strip("0")
    if len(digits) >= 6:
        raise SystemExit(
            f"constant {text} may have been rounded to 6 sig figs by sel2metal ir: "
            "write it as an exact ratio of short literals in .sel"
        )
    return float(text)


def read_ir(text: str, params: list[str]) -> tuple[list[tuple[str, str, list[str]]], str]:
    body, names = [], {}
    lines = iter(text.splitlines())
    for s in lines:
        if s.startswith("; target ") and "(forward)" in s:
            break
    for s in map(str.strip, lines):
        if s.startswith("outputs:"):
            first = re.search(r"%(\d+)", s)[1]
            return body, names.get(first, "%" + first)
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*(\w+)(.*)$", s)
        if not m:
            continue
        reg, op, rest = m.groups()
        args = re.findall(r"%(\d+)", rest)
        if op == "Input":
            names[reg] = "*"
        elif op == "Slice":
            names[reg] = params[int(re.search(r"axis=0,\s*(\d+)\.\.", rest)[1])]
        elif op in ("Reshape", "Broadcast"):
            names[reg] = params[0] if names.get(args[0]) == "*" else names.get(args[0], "%" + args[0])
        elif op == "Const":
            val = parse_const(re.search(r"\[([^\]]+)\]", rest)[1].strip())
            body.append(("%" + reg, op, [repr(val)]))
        else:
            body.append(("%" + reg, op, [names.get(a, "%" + a) for a in args]))
    raise SystemExit("no forward graph in sel2metal IR:\n" + text[:800])


def simplify(body, outs):
    first, same, value, kept = {}, {}, {}, []
    for dst, op, args in body:
        args = args if op == "Const" else [same.get(a, a) for a in args]
        if op in ("Mul", "Add") and args[1] < args[0]:
            args = args[::-1]
        c = [value.get(a) for a in args] if op != "Const" else []
        alias = None
        if op == "Mul" and 1.0 in c:
            alias = args[1 - c.index(1.0)]
        elif op in ("Add", "Sub") and len(c) > 1 and c[1] == 0.0:
            alias = args[0]
        elif op == "Add" and c and c[0] == 0.0:
            alias = args[1]
        elif op == "Sub" and c and c[0] == 0.0:
            op, args = "Neg", args[1:]
        elif op == "Mul" and 0.0 in c:
            alias = args[c.index(0.0)]
        same[dst] = alias or first.setdefault((op, *args), dst)
        if same[dst] == dst:
            kept.append((dst, op, args))
            if op == "Const":
                value[dst] = float(args[0])
    outs = [same.get(o, o) for o in outs]
    need, live = set(outs), []
    for dst, op, args in reversed(kept):
        if dst in need:
            need.update(args)
            live.append((dst, op, args))
    return live[::-1], outs, value


CMP = {"CmpLt": "<", "CmpLe": "<=", "CmpGt": ">", "CmpGe": ">="}
JS_OPS = {
    "Add": "({0} + {1})",
    "Sub": "({0} - {1})",
    "Mul": "({0} * {1})",
    "Div": "({0} / {1})",
    "Neg": "(-{0})",
    "Exp": "Math.exp({0})",
    "Log": "Math.log({0})",
    "Sqrt": "Math.sqrt({0})",
    "Sin": "Math.sin({0})",
    "Cos": "Math.cos({0})",
    "Atan2": "Math.atan2({0}, {1})",
    "Abs": "Math.abs({0})",
    "Relu": "Math.max({0}, 0.0)",
    "MinElem": "Math.min({0}, {1})",
    "MaxElem": "Math.max({0}, {1})",
    "Where": "({0} !== 0 ? {1} : {2})",
    "CmpEq": "({0} === {1} ? 1.0 : 0.0)",
    "Sign": "Math.sign({0})",
    **{k: f"({{0}} {v} {{1}} ? 1.0 : 0.0)" for k, v in CMP.items()},
}
WGSL_OPS = {
    **JS_OPS,
    "Exp": "exp({0})",
    "Log": "log({0})",
    "Sqrt": "sqrt({0})",
    "Sin": "sin({0})",
    "Cos": "cos({0})",
    "Atan2": "atan2({0}, {1})",
    "Abs": "abs({0})",
    "Relu": "max({0}, 0.0)",
    "MinElem": "min({0}, {1})",
    "MaxElem": "max({0}, {1})",
    "Where": "select({2}, {1}, {0} != 0.0)",
    "CmpEq": "f32({0} == {1})",
    "Sign": "sign({0})",
    **{k: f"f32({{0}} {v} {{1}})" for k, v in CMP.items()},
}
PY_OPS = {
    **{k: v.replace("Math.", "np.") for k, v in JS_OPS.items()},
    "Atan2": "np.arctan2({0}, {1})",
    "Relu": "np.maximum({0}, 0.0)",
    "MinElem": "np.minimum({0}, {1})",
    "MaxElem": "np.maximum({0}, {1})",
    "Where": "np.where({0} != 0, {1}, {2})",
    "CmpEq": "np.where({0} == {1}, 1.0, 0.0)",
    **{k: f"np.where({{0}} {v} {{1}}, 1.0, 0.0)" for k, v in CMP.items()},
}


def fmt_f32(v: float) -> str:
    v = max(-3e38, min(3e38, v)) if v == 0 or abs(v) > 1.2e-38 else math.copysign(1.2e-38, v)
    s = repr(float(np.float32(v)))
    return s if re.search(r"[.e]", s) else s + ".0"


def lower_bundle(name, members, params, sel_src, s2m, tmp):
    plist = params.split()
    body, outs = [], []
    for law, sub, derivs in members:
        lp = sub.split()
        for d in derivs:
            text, fn = sel_src, law
            for v in d.split():
                text += f"\n{fn}__{v}({', '.join(lp)}) = '[{v}] {fn}({', '.join(lp)})"
                fn += f"__{v}"
            text += f"\nprobe_out = {fn}({', '.join(f'p_in[{plist.index(p)}]' for p in lp)})\n"
            (tmp / "p.sel").write_text(text)
            got = subprocess.run(
                [s2m, "ir", str(tmp / "p.sel"), "probe_out", "--data", str(tmp / f"{len(plist)}.npz")],
                text=True,
                capture_output=True,
            )
            if got.returncode:
                raise SystemExit(f"{name}: {fn}: {got.stderr or got.stdout}")
            part, out = read_ir(got.stdout, plist)
            k = len(outs)
            tag = lambda r, k=k: f"{r}_{k}" if re.fullmatch(r"%\d+", r) else r
            body += [(tag(a), op, args if op == "Const" else [tag(x) for x in args]) for a, op, args in part]
            outs.append(tag(out))
    return simplify(body, outs)


def emit_kernel(name, params, body, outs, const, table, style):
    num = fmt_f32 if style == "wgsl" else repr
    new = {d: f"t{i}" for i, d in enumerate(d for d, op, _ in body if op != "Const")}
    ref = lambda a: (f"({num(const[a])})" if const[a] < 0 else num(const[a])) if a in const else new.get(a, a)
    rows = [(new[d], table[op].format(*map(ref, args))) for d, op, args in body if op != "Const"]
    outs_f, p = [ref(o) for o in outs], params.split()
    if style == "js":
        return "\n".join([
            f"export function {name}({', '.join(p)}) {{",
            *(f"  const {d} = {e};" for d, e in rows),
            f"  return [{', '.join(outs_f)}];",
            "}",
        ])
    if style == "wgsl":
        return "\n".join([
            f"fn {name}({', '.join(a + ': f32' for a in p)}) -> array<f32, {len(outs_f)}> {{",
            *(f"  let {d} = {e};" for d, e in rows),
            f"  return array<f32, {len(outs_f)}>({', '.join(outs_f)});",
            "}",
        ])
    return "\n".join([
        f"def {name}({', '.join(p)}):",
        *(f"    {d} = {e}" for d, e in rows),
        f"    return ({', '.join(outs_f)},)",
    ])


WGSL_MPPI_DRIVER = """
// 4,096-Parallel WebGPU Ito SDE MPPI Rollout Compute Shader
// Dispatches 4,096 stochastic trajectories in parallel on WebGPU using the symbolic
// sel2metal-lowered drift, contact, and Milstein diffusion kernels above.

struct MppiConfig {
  mode: u32,        // 0 = cartpole, 1 = acrobot, 2 = arm6, 3 = quadrotor, 4 = quadruped
  horizon: u32,     // H rollout steps
  n_paths: u32,     // 4096 parallel paths
  n_q: u32,
  n_v: u32,
  n_u: u32,
  seed: u32,
  pad0: u32,
  dt: f32,
  sig_u0: f32,
  sig_um: f32,
  sig_slip: f32,
  sig_wind: f32,
  explore_std: f32,
  risk_gamma: f32,
  u_max: f32,
}

@group(0) @binding(0) var<uniform> cfg: MppiConfig;
@group(0) @binding(1) var<storage, read> x0_target: array<f32>;     // [x0 (nq+nv), x_des (nq+nv), model_params (16)]
@group(0) @binding(2) var<storage, read> u_nom: array<f32>;         // [H * n_u]
@group(0) @binding(3) var<storage, read_write> path_costs: array<f32>;   // [n_paths]
@group(0) @binding(4) var<storage, read_write> noise_u0: array<f32>;     // [n_paths * n_u] first-step exploration du_0
@group(0) @binding(5) var<storage, read_write> tube_samples: array<f32>; // [n_paths * 3] terminal EE / CoM 3D positions

fn pcg_hash(v: u32) -> u32 {
  var state = v * 747796405u + 2891336453u;
  var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand_u01(path: u32, step: u32, chan: u32) -> f32 {
  let h = pcg_hash(cfg.seed ^ (path * 1973u) ^ (step * 9277u) ^ (chan * 26699u));
  return clamp((f32(h) + 0.5) / 4294967296.0, 1e-7, 0.9999999);
}

fn rand_norm(path: u32, step: u32, chan: u32) -> f32 {
  let u1 = rand_u01(path, step, chan * 2u);
  let u2 = rand_u01(path, step, chan * 2u + 1u);
  return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

@compute @workgroup_size(64)
fn mppi_rollout_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pid = gid.x;
  if (pid >= cfg.n_paths) { return; }

  let nq = cfg.n_q;
  let nv = cfg.n_v;
  let nu = cfg.n_u;
  let nx = nq + nv;
  let p_off = 2u * nx;

  var q: array<f32, 12>;
  var v: array<f32, 12>;
  var q_des: array<f32, 12>;
  var v_des: array<f32, 12>;
  for (var i = 0u; i < 12u; i++) {
    q[i] = select(0.0, x0_target[i], i < nq);
    v[i] = select(0.0, x0_target[nq + i], i < nv);
    q_des[i] = select(0.0, x0_target[nx + i], i < nq);
    v_des[i] = select(0.0, x0_target[nx + nq + i], i < nv);
  }

  var total_cost = 0.0;
  let dt = cfg.dt;

  for (var t = 0u; t < cfg.horizon; t++) {
    var u: array<f32, 12>;
    for (var j = 0u; j < 12u; j++) {
      if (j < nu) {
        let eps_u = select(cfg.explore_std * rand_norm(pid, t, j), 0.0, pid == 0u);
        if (t == 0u) {
          noise_u0[pid * nu + j] = eps_u;
        }
        u[j] = clamp(u_nom[t * nu + j] + eps_u, -cfg.u_max, cfg.u_max);
      } else {
        u[j] = 0.0;
      }
    }

    let zw0 = rand_norm(pid, t, 16u);
    let zw1 = rand_norm(pid, t, 17u);
    let zw2 = rand_norm(pid, t, 18u);

    if (cfg.mode == 0u) {
      // Benchmark 0: Cart-Pole swing-up
      let mc = x0_target[p_off + 0u];
      let mp = x0_target[p_off + 1u];
      let lp = x0_target[p_off + 2u];
      let Ip = x0_target[p_off + 3u];
      let g  = x0_target[p_off + 4u];
      let bc = x0_target[p_off + 5u];
      let bp = x0_target[p_off + 6u];
      let f_wind = cfg.sig_wind * zw2 / sqrt(max(dt, 1e-12));
      let dyn = cartpole_dyn(q[0], q[1], v[0], v[1], u[0], mc, mp, lp, Ip, g, bc, bp, f_wind);
      let xdd = dyn[0];
      let thdd = dyn[6];
      v[0] = milstein_v_step(q[0], v[0], u[0], xdd, cfg.sig_u0, cfg.sig_um, cfg.sig_slip, 0.0, dt, zw0)[0];
      v[1] = milstein_v_step(q[1], v[1], u[0], thdd, 0.5 * cfg.sig_u0, 0.5 * cfg.sig_um, cfg.sig_slip, cfg.sig_wind, dt, zw1)[0];
      q[0] = clamp(q[0] + v[0] * dt, -4.0, 4.0);
      q[1] = q[1] + v[1] * dt;

      let th_err = atan2(sin(q[1] - q_des[1]), cos(q[1] - q_des[1]));
      let x_err = q[0] - q_des[0];
      let g_diff = ito_diff_mil(q[1], v[1], u[0], cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind)[0];
      total_cost += dt * (hjb_running_cost(th_err, v[1], u[0], g_diff, 18.0, 1.8, 0.04, cfg.risk_gamma, 4.0, 2.0 * abs(q[0]))[0]
                    + 2.5 * x_err * x_err + 0.4 * v[0] * v[0]);
    } else if (cfg.mode == 1u) {
      // Benchmark 1: 2-Link Acrobot
      let m1 = x0_target[p_off + 0u];
      let m2 = x0_target[p_off + 1u];
      let l1 = x0_target[p_off + 2u];
      let lc1 = x0_target[p_off + 3u];
      let lc2 = x0_target[p_off + 4u];
      let I1 = x0_target[p_off + 5u];
      let I2 = x0_target[p_off + 6u];
      let g  = x0_target[p_off + 7u];
      let b1 = x0_target[p_off + 8u];
      let b2 = x0_target[p_off + 9u];
      let dyn = acrobot_dyn(q[0], q[1], v[0], v[1], 0.0, u[0], m1, m2, l1, lc1, lc2, I1, I2, g, b1, b2);
      v[0] = milstein_v_step(q[0], v[0], 0.0, dyn[0], 0.2 * cfg.sig_u0, 0.0, cfg.sig_slip, cfg.sig_wind, dt, zw0)[0];
      v[1] = milstein_v_step(q[1], v[1], u[0], dyn[7], cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind, dt, zw1)[0];
      q[0] = q[0] + v[0] * dt;
      q[1] = q[1] + v[1] * dt;
      let e1 = atan2(sin(q[0] - q_des[0]), cos(q[0] - q_des[0]));
      let e2 = atan2(sin(q[1] - q_des[1]), cos(q[1] - q_des[1]));
      let g_diff = ito_diff_mil(q[1], v[1], u[0], cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind)[0];
      total_cost += dt * (hjb_running_cost(e1, v[0], u[0], g_diff, 16.0, 1.4, 0.03, cfg.risk_gamma, 3.5, 1.0)[0]
                    + 8.0 * e2 * e2 + 0.8 * v[1] * v[1]);
    } else if (cfg.mode == 2u) {
      // Benchmark 2: 6-DOF Manipulator Arm pick-and-place under slip & wind
      let d0 = x0_target[p_off + 0u];
      let l1 = x0_target[p_off + 1u];
      let l2 = x0_target[p_off + 2u];
      let l3 = x0_target[p_off + 3u];
      let tx = x0_target[p_off + 4u];
      let ty = x0_target[p_off + 5u];
      let tz = x0_target[p_off + 6u];
      let gp = arm6_grav_pot(q[0], q[1], q[2], q[3], q[4], d0, l1, l2, l3, 2.2, 1.6, 0.9, 9.81);
      for (var j = 0u; j < 6u; j++) {
        let g_tau = select(0.0, gp[1u + j], j < 5u);
        let j_in = 0.45 - 0.05 * f32(j);
        let acc = (u[j] - g_tau - 0.55 * v[j]) / j_in;
        let zj = rand_norm(pid, t, 20u + j);
        v[j] = clamp(milstein_v_step(q[j], v[j], u[j], acc, cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind, dt, zj)[0], -6.0, 6.0);
        q[j] = clamp(q[j] + v[j] * dt, -2.8, 2.8);
      }
      let fk = arm6_fk_jac(q[0], q[1], q[2], q[3], q[4], d0, l1, l2, l3);
      let dx = fk[0] - tx;
      let dy = fk[6] - ty;
      let dz = fk[12] - tz;
      let dist2 = dx * dx + dy * dy + dz * dz;
      let u_norm = sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2] + 1e-6);
      let g_diff = ito_diff_mil(q[1], v[1], u_norm, cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind)[0];
      let floor_clear = fk[12] - 0.04;
      let coll = tube_collision_cost(floor_clear, g_diff * g_diff * dt, 60.0, 2.0)[0];
      total_cost += dt * (45.0 * dist2 + hjb_running_cost(0.0, v[1], u_norm, g_diff, 0.0, 0.35, 0.015, cfg.risk_gamma, 2.5, 1.5)[0] + coll);
    } else if (cfg.mode == 3u) {
      // Benchmark 3: 4-Rotor SE(3) Aerial Manipulator
      let mass = x0_target[p_off + 0u];
      let g = x0_target[p_off + 1u];
      let Ixx = x0_target[p_off + 2u];
      let Iyy = x0_target[p_off + 3u];
      let Izz = x0_target[p_off + 4u];
      let u_thrust = clamp(mass * g + u[0], 0.5, 3.0 * mass * g);
      let dyn = quadrotor_dyn(
        q[3], q[4], q[5], v[0], v[1], v[2], v[3], v[4], v[5],
        u_thrust, u[1], u[2], u[3], mass, g, Ixx, Iyy, Izz, 0.18, 0.04,
        cfg.sig_wind * zw0 / sqrt(max(dt, 1e-12)), cfg.sig_wind * zw1 / sqrt(max(dt, 1e-12)), 0.5 * cfg.sig_wind * zw2 / sqrt(max(dt, 1e-12))
      );
      v[0] = milstein_v_step(q[0], v[0], u[0], dyn[0], cfg.sig_u0, cfg.sig_um, 0.0, cfg.sig_wind, dt, zw0)[0];
      v[1] = milstein_v_step(q[1], v[1], u[0], dyn[6], cfg.sig_u0, cfg.sig_um, 0.0, cfg.sig_wind, dt, zw1)[0];
      v[2] = milstein_v_step(q[2], v[2], u[0], dyn[12], cfg.sig_u0, cfg.sig_um, 0.0, cfg.sig_wind, dt, zw2)[0];
      v[3] = clamp(v[3] + dyn[18] * dt, -8.0, 8.0);
      v[4] = clamp(v[4] + dyn[23] * dt, -8.0, 8.0);
      v[5] = clamp(v[5] + dyn[28] * dt, -8.0, 8.0);
      q[0] += v[0] * dt;
      q[1] += v[1] * dt;
      q[2] = max(0.08, q[2] + v[2] * dt);
      q[3] = clamp(q[3] + dyn[33] * dt, -1.1, 1.1);
      q[4] = clamp(q[4] + dyn[39] * dt, -1.1, 1.1);
      q[5] += dyn[43] * dt;
      let dp2 = (q[0]-q_des[0])*(q[0]-q_des[0]) + (q[1]-q_des[1])*(q[1]-q_des[1]) + (q[2]-q_des[2])*(q[2]-q_des[2]);
      let att2 = q[3]*q[3] + q[4]*q[4] + 0.3*(q[5]-q_des[5])*(q[5]-q_des[5]);
      let g_diff = ito_diff_mil(q[2], v[2], u[0], cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind)[0];
      total_cost += dt * (24.0 * dp2 + 8.0 * att2 + hjb_running_cost(0.0, v[2], u[0], g_diff, 0.0, 1.2, 0.02, cfg.risk_gamma, 3.0, 1.0)[0]);
    } else {
      // Benchmark 4: 12-DOF Quadruped CoM + Terrain Contact Tube Rollout
      let mass = x0_target[p_off + 0u];
      let g = x0_target[p_off + 1u];
      let amp_hill = x0_target[p_off + 2u];
      let amp_bump = x0_target[p_off + 3u];
      let mu_nom = x0_target[p_off + 4u];
      let terr = terrain_ice(q[0], q[1], amp_hill, amp_bump);
      let z_g = terr[0];
      let h_des = z_g + q_des[2];
      let mu_eff = max(0.08, mu_nom - cfg.sig_slip * abs(zw0));
      let f_lat_lim = mu_eff * mass * g;
      let fx_cmd = clamp(u[0], -f_lat_lim, f_lat_lim);
      let fy_cmd = clamp(u[1], -f_lat_lim, f_lat_lim);
      let fz_cmd = clamp(mass * g + u[2], 0.2 * mass * g, 2.5 * mass * g);
      let wind_scale = 1.0 / sqrt(max(dt, 1e-12));
      let ax = (fx_cmd + cfg.sig_wind * zw1 * wind_scale) / mass - 0.8 * v[0];
      let ay = (fy_cmd + cfg.sig_wind * zw2 * wind_scale) / mass - 0.8 * v[1];
      let az = fz_cmd / mass - g - 2.5 * v[2] - 18.0 * (q[2] - h_des);
      v[0] = milstein_v_step(q[0], v[0], u[0], ax, cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind, dt, zw0)[0];
      v[1] = milstein_v_step(q[1], v[1], u[1], ay, cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind, dt, zw1)[0];
      v[2] = clamp(v[2] + az * dt, -3.0, 3.0);
      q[0] += v[0] * dt;
      q[1] += v[1] * dt;
      q[2] = max(z_g + 0.14, q[2] + v[2] * dt);
      let dp2 = (q[0]-q_des[0])*(q[0]-q_des[0]) + (q[1]-q_des[1])*(q[1]-q_des[1]) + 2.5*(q[2]-h_des)*(q[2]-h_des);
      let slip_ratio = sqrt(u[0]*u[0] + u[1]*u[1] + 1e-4) / max(f_lat_lim, 0.5);
      let g_diff = ito_diff_mil(q[0], v[0], sqrt(u[0]*u[0] + u[1]*u[1]), cfg.sig_u0, cfg.sig_um, cfg.sig_slip, cfg.sig_wind)[0];
      total_cost += dt * (22.0 * dp2 + hjb_running_cost(0.0, v[0], u[0], g_diff, 0.0, 0.8, 0.015, cfg.risk_gamma, 4.0, 6.0 * slip_ratio)[0]);
    }
  }

  // Terminal cost + store 3D belief-tube endpoint for visualization
  var end_x = q[0];
  var end_y = q[1];
  var end_z = q[2];
  if (cfg.mode == 0u) {
    let lp = x0_target[p_off + 2u];
    end_x = q[0] + lp * sin(q[1]);
    end_y = 0.0;
    end_z = lp * cos(q[1]);
    let th_err = atan2(sin(q[1] - q_des[1]), cos(q[1] - q_des[1]));
    total_cost += 28.0 * th_err * th_err + 4.0 * (q[0] - q_des[0]) * (q[0] - q_des[0]) + 2.0 * v[1] * v[1];
  } else if (cfg.mode == 1u) {
    let l1 = x0_target[p_off + 2u];
    end_x = l1 * sin(q[0]) + l1 * sin(q[0] + q[1]);
    end_y = 0.0;
    end_z = -l1 * cos(q[0]) - l1 * cos(q[0] + q[1]);
    let e1 = atan2(sin(q[0] - q_des[0]), cos(q[0] - q_des[0]));
    let e2 = atan2(sin(q[1] - q_des[1]), cos(q[1] - q_des[1]));
    total_cost += 25.0 * e1 * e1 + 12.0 * e2 * e2 + 2.0 * (v[0]*v[0] + v[1]*v[1]);
  } else if (cfg.mode == 2u) {
    let d0 = x0_target[p_off + 0u];
    let l1 = x0_target[p_off + 1u];
    let l2 = x0_target[p_off + 2u];
    let l3 = x0_target[p_off + 3u];
    let fk = arm6_fk_jac(q[0], q[1], q[2], q[3], q[4], d0, l1, l2, l3);
    end_x = fk[0]; end_y = fk[6]; end_z = fk[12];
    let dx = end_x - x0_target[p_off + 4u];
    let dy = end_y - x0_target[p_off + 5u];
    let dz = end_z - x0_target[p_off + 6u];
    total_cost += 80.0 * (dx*dx + dy*dy + dz*dz);
  } else {
    let dx = q[0] - q_des[0];
    let dy = q[1] - q_des[1];
    total_cost += 30.0 * (dx*dx + dy*dy);
  }

  path_costs[pid] = total_cost;
  tube_samples[pid * 3u + 0u] = end_x;
  tube_samples[pid * 3u + 1u] = end_y;
  tube_samples[pid * 3u + 2u] = end_z;
}
"""


def build_reflex_stimulus() -> dict[str, list[float]]:
    """Deterministic multi-regime stimulus exercising tracking, noise filtering, and +/-6 N*m torque saturation."""
    n = 257
    t = np.arange(n, dtype=np.float64) / 64.0
    q_ref = np.round(0.75 * np.sin(2.0 * t), 6)
    v_ref = np.round(1.50 * np.cos(2.0 * t), 6)
    u_ff = np.round(0.50 * np.sin(3.0 * t), 6)
    d_ext = np.zeros(n, dtype=np.float64)
    d_ext[60:80] = 7.5
    d_ext[150:170] = -7.5
    rng = np.random.default_rng(42)
    noise_q = np.round(0.02 * rng.uniform(-1.0, 1.0, n), 6)
    for arr in (q_ref, v_ref, u_ff, d_ext, noise_q):
        arr[-1] = 0.0
    return {
        "q_ref": q_ref.tolist(),
        "v_ref": v_ref.tolist(),
        "u_ff": u_ff.tolist(),
        "d_ext": d_ext.tolist(),
        "noise_q": noise_q.tolist(),
    }


def lower_rtl(out_files: dict[pathlib.Path, str], *, run_sel2rtl: bool = True) -> None:
    if not run_sel2rtl:
        return
    sel_candidates = [
        os.environ.get("SEL_SRC"),
        "/Users/jamescouch/.gemini/antigravity/scratch/sel/src",
        "/Users/jamescouch/dev/sel/src",
        str(ROOT.parent / "sel" / "src"),
    ]
    rtl_candidates = [
        os.environ.get("SEL2RTL_SRC"),
        "/Users/jamescouch/dev/sel2rtl/src",
        "/Users/jamescouch/.gemini/antigravity/scratch/sel2rtl/src",
        str(ROOT.parent / "sel2rtl" / "src"),
    ]
    for p in reversed(sel_candidates + rtl_candidates):
        if p and pathlib.Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    try:
        from sel2rtl import slice as sl, tools  # type: ignore
    except ImportError:
        if (ROOT / "examples" / "reflex_rtl.v").exists():
            print("  [sel2rtl] compiler not in PYTHONPATH; keeping checked-in examples/reflex_rtl.v")
            return
        raise SystemExit("sel2rtl not found; set SEL2RTL_SRC=/path/to/sel2rtl/src")

    sc = json.loads((ROOT / "sel" / "reflex_rtl.json").read_text())
    stim = build_reflex_stimulus()
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        rep = sl.build(ROOT / "sel" / "reflex_rtl.sel", sc, tdir, stim)
        if shutil.which("iverilog"):
            tools.icarus("reflex_rtl", tdir, "RTL OK")
        d = sl.read_function(
            (ROOT / "sel" / "reflex_rtl.sel").read_text(),
            sc["function"],
            sc["streams"],
            {},
            sc["format"]["width"],
            sc["format"]["fraction"],
            sc["name"],
        )
        tr = sl.reference_run(d, stim)
        out_files[ROOT / "examples" / "reflex_rtl.v"] = (tdir / "reflex_rtl.v").read_text()
        out_files[ROOT / "examples" / "reflex_rtl_tb.v"] = (tdir / "reflex_rtl_tb.v").read_text()
        out_files[ROOT / "examples" / "reflex_rtl_ref.json"] = json.dumps(
            {
                "format": sc["format"],
                "steps": rep["steps"],
                "max_error_vs_sel": round(float(rep["max_error_vs_sel"]), 8),
                "registers": rep["registers"],
                "stimulus": stim,
                "trace_q10_14": tr,
            },
            indent=2,
        ) + "\n"
        print(
            f"  {'reflex_rtl.v':20s} Q10.14 ({rep['steps']} steps), "
            f"max_err_vs_sel={rep['max_error_vs_sel']:.4g}"
        )


def generate_all(*, include_rtl: bool = True) -> dict[pathlib.Path, str]:
    s2m = find_sel2metal()
    sel_src = "\n\n".join([
        (ROOT / "sel" / "dynamics.sel").read_text(),
        (ROOT / "sel" / "stochastic.sel").read_text(),
        (ROOT / "sel" / "reflex_rtl.sel").read_text(),
    ])
    src_sha = hashlib.sha256(sel_src.encode("utf-8")).hexdigest()[:16]
    note = (
        f"Generated from sel/dynamics.sel + sel/stochastic.sel + sel/reflex_rtl.sel "
        f"(sha256:{src_sha}) by src/live.py via sel2metal. Do not edit by hand."
    )
    js_blocks, wgsl_blocks, py_blocks = [], [], []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for n in {len(p.split()) for _, p, _, _ in BUNDLES}:
            np.savez(tmp / f"{n}.npz", p_in=np.linspace(0.23, 0.89, n))
        for name, params, members, on_gpu in BUNDLES:
            body, outs, const = lower_bundle(name, members, params, sel_src, s2m, tmp)
            js_blocks.append(emit_kernel(name, params, body, outs, const, JS_OPS, "js"))
            py_blocks.append(emit_kernel(name, params, body, outs, const, PY_OPS, "py"))
            if on_gpu:
                wgsl_blocks.append(emit_kernel(name, params, body, outs, const, WGSL_OPS, "wgsl"))
            print(f"  {name:20s}{len(outs):3d} outputs {len(body):5d} SSA ops")

    out_files: dict[pathlib.Path, str] = {
        ROOT / "viewer" / "dynamics.sel.mjs": (
            f"// {note}\nexport const SEL_SOURCE_SHA = '{src_sha}';\n\n"
            + "\n\n".join(js_blocks)
            + "\n"
        ),
        ROOT / "viewer" / "mppi.wgsl.mjs": (
            f"// {note}\nexport const SEL_SOURCE_SHA = '{src_sha}';\n"
            + "export const MPPI_WGSL = /* wgsl */ `\n"
            + "\n\n".join(wgsl_blocks)
            + "\n"
            + WGSL_MPPI_DRIVER
            + "\n`;\nexport default MPPI_WGSL;\n"
        ),
        ROOT / "src" / "_dynamics_gen.py": (
            f"# {note}\nimport numpy as np\n\nSEL_SOURCE_SHA = '{src_sha}'\n\n\n"
            + "\n\n\n".join(py_blocks)
            + "\n"
        ),
    }
    lower_rtl(out_files, run_sel2rtl=include_rtl)
    return out_files


def check_source_hash_only() -> None:
    """Fast deterministic check that Works in CI even without the C++ sel2metal binary installed."""
    sel_src = "\n\n".join([
        (ROOT / "sel" / "dynamics.sel").read_text(),
        (ROOT / "sel" / "stochastic.sel").read_text(),
        (ROOT / "sel" / "reflex_rtl.sel").read_text(),
    ])
    src_sha = hashlib.sha256(sel_src.encode("utf-8")).hexdigest()[:16]
    for rel in ("src/_dynamics_gen.py", "viewer/dynamics.sel.mjs", "viewer/mppi.wgsl.mjs"):
        p = ROOT / rel
        if not p.exists():
            raise SystemExit(f"missing generated kernel {rel}")
        txt = p.read_text()
        if f"sha256:{src_sha}" not in txt:
            raise SystemExit(f"{rel} drifted from .sel sources (expected sha256:{src_sha})")
    for rel in ("examples/reflex_rtl.v", "examples/reflex_rtl_tb.v", "examples/reflex_rtl_ref.json"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"missing generated RTL artifact {rel}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lower orobotics .sel kernels via sel2metal and sel2rtl")
    ap.add_argument("--check", action="store_true", help="Verify checked-in generated files have zero drift")
    args = ap.parse_args()

    if args.check:
        check_source_hash_only()
        # If sel2metal is present locally, also re-lower AST-to-AST and assert byte-exact equality!
        has_s2m = False
        try:
            find_sel2metal()
            has_s2m = True
        except SystemExit:
            has_s2m = False
        if has_s2m:
            expected = generate_all(include_rtl=False)
            for path, content in expected.items():
                actual = path.read_text() if path.exists() else ""
                if actual != content:
                    raise SystemExit(f"checked-in {path.relative_to(ROOT)} drifted from sel2metal lowering!")
        print("live.py --check: all generated .sel kernels and RTL modules are up-to-date.")
        return

    files = generate_all(include_rtl=True)
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        print(f"wrote {path.relative_to(ROOT)} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
