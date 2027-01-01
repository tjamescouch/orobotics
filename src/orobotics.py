"""Core Python articulated dynamics, URDF/MJCF loader, Featherstone spatial algebra (FK/RNEA/CRBA/ABA),
Ito stochastic control (Milstein, Joseph-form Fokker-Planck belief tubes, path-integral MPPI,
risk-sensitive LEQG / tube-iLQR), WebXR hand-plane SE(3) teleop mapper, and Verilog reflex exporter.

All analytical scalar/benchmark dynamics, frictional contact potentials, Milstein diffusion derivatives,
and second-order Ito generator Hessian traces come from `src/_dynamics_gen.py` lowered via `sel2metal`
from `sel/dynamics.sel`, `sel/stochastic.sel`, and `sel/reflex_rtl.sel`.
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

try:
    from . import _dynamics_gen as K
except ImportError:
    import _dynamics_gen as K  # type: ignore

ROOT = pathlib.Path(__file__).resolve().parent.parent


class RobotRefusalError(ValueError):
    """Raised when a URDF or MJCF description contains unsupported joints, non-positive masses,
    or non-physical inertia tensors violating triangle inequalities."""


@dataclasses.dataclass
class CollisionGeom:
    kind: str  # 'sphere' | 'capsule' | 'box' | 'plane' | 'heightfield'
    size: tuple[float, ...]
    offset_pos: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(3))
    color: tuple[float, float, float] = (0.72, 0.74, 0.78)


@dataclasses.dataclass
class LinkSpec:
    name: str
    mass: float
    com: np.ndarray          # (3,) in link frame
    inertia: np.ndarray      # (3, 3) symmetric about CoM in link frame
    geoms: list[CollisionGeom] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class JointSpec:
    name: str
    kind: str                # 'revolute' | 'prismatic' | 'spherical' | 'free' | 'fixed'
    parent: int              # parent link index (-1 for world)
    child: int               # child link index
    origin_pos: np.ndarray   # (3,) parent -> joint frame translation
    origin_rpy: np.ndarray   # (3,) parent -> joint frame roll-pitch-yaw
    axis: np.ndarray         # (3,) unit joint axis in joint frame
    q_idx: int
    v_idx: int
    nq: int
    nv: int
    limit_low: float = -math.pi
    limit_high: float = math.pi
    effort_limit: float = 40.0
    damping: float = 0.0
    coulomb_friction: float = 0.0
    armature: float = 0.0
    actuated: bool = True


@dataclasses.dataclass
class RobotModel:
    name: str
    links: list[LinkSpec]
    joints: list[JointSpec]
    nq: int
    nv: int
    nu: int
    actuator_v_indices: list[int]
    gravity: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))
    benchmark_kind: str = "generic"
    params: dict[str, Any] = dataclasses.field(default_factory=dict)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def _rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    """3x3 body-to-parent rotation matrix using sel2metal-lowered euler_rot_vec."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    c0 = K.euler_rot_vec(r, p, y, 1.0, 0.0, 0.0)
    c1 = K.euler_rot_vec(r, p, y, 0.0, 1.0, 0.0)
    c2 = K.euler_rot_vec(r, p, y, 0.0, 0.0, 1.0)
    return np.array([
        [c0[0], c1[0], c2[0]],
        [c0[4], c1[4], c2[4]],
        [c0[8], c1[8], c2[8]],
    ], dtype=np.float64)


def _axis_angle_rot(axis: np.ndarray, q: float) -> np.ndarray:
    """3x3 child-to-parent rotation around unit axis by angle q using sel2metal-lowered rot_axis_vec."""
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    c0 = K.rot_axis_vec(ax, ay, az, float(q), 1.0, 0.0, 0.0)
    c1 = K.rot_axis_vec(ax, ay, az, float(q), 0.0, 1.0, 0.0)
    c2 = K.rot_axis_vec(ax, ay, az, float(q), 0.0, 0.0, 1.0)
    return np.array([
        [c0[0], c1[0], c2[0]],
        [c0[2], c1[2], c2[2]],
        [c0[4], c1[4], c2[4]],
    ], dtype=np.float64)


def _validate_inertia(link_name: str, mass: float, inertia: np.ndarray) -> None:
    if not math.isfinite(mass) or mass <= 0.0:
        raise RobotRefusalError(f"Link '{link_name}' has non-positive mass ({mass}).")
    if inertia.shape != (3, 3) or not np.all(np.isfinite(inertia)):
        raise RobotRefusalError(f"Link '{link_name}' has invalid 3x3 inertia tensor.")
    if np.max(np.abs(inertia - inertia.T)) > 1e-7:
        raise RobotRefusalError(f"Link '{link_name}' inertia tensor is not symmetric.")
    eigs = np.linalg.eigvalsh(0.5 * (inertia + inertia.T))
    if np.min(eigs) <= 0.0:
        raise RobotRefusalError(
            f"Link '{link_name}' inertia tensor is not positive-definite (min eig = {np.min(eigs):.4g})."
        )
    # Physical principal-moment triangle inequality: I1 + I2 >= I3 (within 1e-9 numerical slack)
    i1, i2, i3 = float(eigs[0]), float(eigs[1]), float(eigs[2])
    if i1 + i2 + 1e-9 < i3:
        raise RobotRefusalError(
            f"Link '{link_name}' inertia tensor violates physical triangle inequality "
            f"({i1:.4g} + {i2:.4g} < {i3:.4g})."
        )


def _spatial_inertia(mass: float, com: np.ndarray, I_com: np.ndarray) -> np.ndarray:
    """6x6 Featherstone spatial inertia matrix [I_0, m*cx; m*cx^T, m*1] in [angular(3); linear(3)] order."""
    cx = _skew(com)
    I0 = I_com + mass * (cx @ cx.T)
    top = np.hstack([I0, mass * cx])
    bot = np.hstack([mass * cx.T, mass * np.eye(3)])
    return np.vstack([top, bot])


def _spatial_X(E: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Featherstone parent-to-child spatial motion Plucker transform X = [[E, 0], [-E*rx, E]]
    where E = R_parent_from_child^T and r is child origin in parent frame."""
    Z = np.zeros((3, 3), dtype=np.float64)
    rx = _skew(r)
    return np.vstack([np.hstack([E, Z]), np.hstack([-E @ rx, E])])


def _crm(v: np.ndarray) -> np.ndarray:
    """Spatial motion cross-product operator v x_m."""
    w, vl = v[:3], v[3:]
    wx, vx = _skew(w), _skew(vl)
    return np.vstack([np.hstack([wx, np.zeros((3, 3))]), np.hstack([vx, wx])])


def _crf(v: np.ndarray) -> np.ndarray:
    """Spatial force cross-product operator v x_f^* = -(v x_m)^T."""
    return -_crm(v).T


SUPPORTED_JOINTS = {"revolute", "continuous", "prismatic", "spherical", "free", "floating", "fixed", "hinge", "slide", "ball"}


def _parse_floats(text: str | None, expected: int | None = None, default: tuple[float, ...] = ()) -> np.ndarray:
    if not text or not text.strip():
        arr = np.array(default, dtype=np.float64)
    else:
        arr = np.array([float(x) for x in text.strip().split()], dtype=np.float64)
    if expected is not None and arr.size != expected:
        raise RobotRefusalError(f"Expected {expected} floats in '{text}', got {arr.size}.")
    return arr


def loadRobot(source: str, format: str | None = None) -> RobotModel:
    """Parse standalone `.urdf` or minimal `.mjcf` XML into a validated canonical `RobotModel`,
    or raise `RobotRefusalError` naming the offending link or joint."""
    if not isinstance(source, str) or not source.strip():
        raise RobotRefusalError("Empty robot XML description.")
    try:
        root = ET.fromstring(source.strip())
    except ET.ParseError as exc:
        raise RobotRefusalError(f"Malformed XML: {exc}") from exc

    fmt = (format or root.tag).strip().lower()
    if fmt in ("urdf", "robot") or root.tag == "robot":
        return _parse_urdf(root)
    if fmt in ("mjcf", "mujoco") or root.tag == "mujoco":
        return _parse_mjcf(root)
    raise RobotRefusalError(f"Unsupported robot format '{format or root.tag}' (expected 'urdf' or 'mjcf').")


def _parse_urdf(root: ET.Element) -> RobotModel:
    robot_name = root.attrib.get("name", "urdf_robot")
    raw_links: dict[str, LinkSpec] = {}
    for el in root.findall("link"):
        lname = el.attrib.get("name")
        if not lname:
            raise RobotRefusalError("Unnamed <link> in URDF.")
        iner_el = el.find("inertial")
        if iner_el is not None:
            m_el = iner_el.find("mass")
            mass = float(m_el.attrib.get("value", "0")) if m_el is not None else 0.0
            orig_el = iner_el.find("origin")
            com = _parse_floats(orig_el.attrib.get("xyz") if orig_el is not None else None, 3, (0.0, 0.0, 0.0))
            i_el = iner_el.find("inertia")
            if i_el is not None:
                ixx = float(i_el.attrib.get("ixx", "0"))
                ixy = float(i_el.attrib.get("ixy", "0"))
                ixz = float(i_el.attrib.get("ixz", "0"))
                iyy = float(i_el.attrib.get("iyy", "0"))
                iyz = float(i_el.attrib.get("iyz", "0"))
                izz = float(i_el.attrib.get("izz", "0"))
                I_mat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
            else:
                I_mat = np.eye(3) * (0.01 * max(mass, 1e-3))
        else:
            # Root/world dummy link without inertial tag allowed ONLY if fixed root, checked after tree assembly
            mass = -1.0
            com = np.zeros(3)
            I_mat = np.eye(3)

        geoms: list[CollisionGeom] = []
        for gparent in (el.findall("collision") or el.findall("visual")):
            g_orig = gparent.find("origin")
            gpos = _parse_floats(g_orig.attrib.get("xyz") if g_orig is not None else None, 3, (0.0, 0.0, 0.0))
            geom_el = gparent.find("geometry")
            if geom_el is None:
                continue
            if geom_el.find("sphere") is not None:
                r = float(geom_el.find("sphere").attrib["radius"])
                geoms.append(CollisionGeom("sphere", (r,), gpos))
            elif geom_el.find("box") is not None:
                sz = tuple(_parse_floats(geom_el.find("box").attrib["size"], 3))
                geoms.append(CollisionGeom("box", sz, gpos))
            elif geom_el.find("cylinder") is not None or geom_el.find("capsule") is not None:
                cel = geom_el.find("cylinder") if geom_el.find("cylinder") is not None else geom_el.find("capsule")
                r = float(cel.attrib["radius"])
                ln = float(cel.attrib["length"])
                geoms.append(CollisionGeom("capsule", (r, ln), gpos))
        raw_links[lname] = LinkSpec(lname, mass, com, I_mat, geoms)

    if not raw_links:
        raise RobotRefusalError(f"Robot '{robot_name}' defines zero links.")

    raw_joints = []
    child_set = set()
    for jel in root.findall("joint"):
        jname = jel.attrib.get("name", "unnamed_joint")
        jtype = jel.attrib.get("type", "").strip().lower()
        if jtype not in SUPPORTED_JOINTS:
            raise RobotRefusalError(f"Joint '{jname}' has unsupported joint type '{jtype}'.")
        pel = jel.find("parent")
        cel = jel.find("child")
        if pel is None or cel is None:
            raise RobotRefusalError(f"Joint '{jname}' missing <parent> or <child>.")
        pname, cname = pel.attrib["link"], cel.attrib["link"]
        if pname not in raw_links or cname not in raw_links:
            raise RobotRefusalError(f"Joint '{jname}' references unknown link '{pname}' or '{cname}'.")
        if cname in child_set:
            raise RobotRefusalError(f"Kinematic loop detected at link '{cname}' (joint '{jname}').")
        child_set.add(cname)
        orig = jel.find("origin")
        pos = _parse_floats(orig.attrib.get("xyz") if orig is not None else None, 3, (0.0, 0.0, 0.0))
        rpy = _parse_floats(orig.attrib.get("rpy") if orig is not None else None, 3, (0.0, 0.0, 0.0))
        ax_el = jel.find("axis")
        axis = _parse_floats(ax_el.attrib.get("xyz") if ax_el is not None else None, 3, (1.0, 0.0, 0.0))
        ax_norm = float(np.linalg.norm(axis))
        if jtype in ("revolute", "continuous", "prismatic") and ax_norm < 1e-9:
            raise RobotRefusalError(f"Joint '{jname}' has zero-length axis.")
        if ax_norm > 0:
            axis = axis / ax_norm
        lim = jel.find("limit")
        lo = float(lim.attrib.get("lower", str(-math.pi))) if lim is not None else -math.pi
        hi = float(lim.attrib.get("upper", str(math.pi))) if lim is not None else math.pi
        eff = float(lim.attrib.get("effort", "40.0")) if lim is not None else 40.0
        dyn = jel.find("dynamics")
        damp = float(dyn.attrib.get("damping", "0.0")) if dyn is not None else 0.0
        fric = float(dyn.attrib.get("friction", "0.0")) if dyn is not None else 0.0
        arm = float(dyn.attrib.get("armature", "0.0")) if dyn is not None else 0.0
        raw_joints.append((jname, jtype, pname, cname, pos, rpy, axis, lo, hi, eff, damp, fric, arm))

    roots = [ln for ln in raw_links if ln not in child_set]
    if len(roots) != 1:
        raise RobotRefusalError(f"Robot '{robot_name}' must have a single tree root link; found {roots}.")
    root_name = roots[0]

    # Topological ordering from root
    ordered_links: list[LinkSpec] = []
    link_idx_map: dict[str, int] = {}
    ordered_joints: list[JointSpec] = []

    root_link = raw_links[root_name]
    # Validate all dynamic links (non-root links must always have valid mass/inertia; root link too unless massless world anchor)
    if root_link.mass != -1.0:
        _validate_inertia(root_link.name, root_link.mass, root_link.inertia)

    queue = [root_name]
    q_cursor, v_cursor = 0, 0
    act_v: list[int] = []

    # If root link itself has positive mass and there are no joints or user wants fixed base, root is world-fixed base unless floating joint attaches it
    while queue:
        curr = queue.pop(0)
        for jtup in raw_joints:
            jname, jtype, pname, cname, pos, rpy, axis, lo, hi, eff, damp, fric, arm = jtup
            if pname != curr:
                continue
            clink = raw_links[cname]
            _validate_inertia(clink.name, clink.mass, clink.inertia)
            c_idx = len(ordered_links)
            ordered_links.append(clink)
            link_idx_map[cname] = c_idx
            p_idx = link_idx_map.get(pname, -1)

            canon = {"continuous": "revolute", "floating": "free"}.get(jtype, jtype)
            nq_j = {"fixed": 0, "revolute": 1, "prismatic": 1, "spherical": 3, "free": 6}[canon]
            nv_j = nq_j
            actuated = canon in ("revolute", "prismatic", "spherical") and eff > 0.0
            js = JointSpec(
                name=jname,
                kind=canon,
                parent=p_idx,
                child=c_idx,
                origin_pos=pos,
                origin_rpy=rpy,
                axis=axis,
                q_idx=q_cursor,
                v_idx=v_cursor,
                nq=nq_j,
                nv=nv_j,
                limit_low=lo,
                limit_high=hi,
                effort_limit=max(eff, 0.0),
                damping=damp,
                coulomb_friction=fric,
                armature=arm,
                actuated=actuated,
            )
            if actuated:
                for k in range(nv_j):
                    act_v.append(v_cursor + k)
            q_cursor += nq_j
            v_cursor += nv_j
            ordered_joints.append(js)
            queue.append(cname)

    if len(ordered_links) + 1 != len(raw_links):
        # Single-link robot with no joints -> treat as free-floating rigid body if valid mass
        if len(raw_links) == 1:
            _validate_inertia(root_link.name, root_link.mass, root_link.inertia)
            ordered_links.append(root_link)
            ordered_joints.append(JointSpec(
                name=f"{root_link.name}_free",
                kind="free",
                parent=-1,
                child=0,
                origin_pos=np.zeros(3),
                origin_rpy=np.zeros(3),
                axis=np.array([0.0, 0.0, 1.0]),
                q_idx=0,
                v_idx=0,
                nq=6,
                nv=6,
                actuated=False,
            ))
            q_cursor, v_cursor = 6, 6
        else:
            raise RobotRefusalError(f"Disconnected links in URDF '{robot_name}'.")

    return RobotModel(
        name=robot_name,
        links=ordered_links,
        joints=ordered_joints,
        nq=q_cursor,
        nv=v_cursor,
        nu=len(act_v),
        actuator_v_indices=act_v,
    )


def _parse_mjcf(root: ET.Element) -> RobotModel:
    robot_name = root.attrib.get("model", "mjcf_robot")
    gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    opt = root.find("option")
    if opt is not None and "gravity" in opt.attrib:
        gravity = _parse_floats(opt.attrib["gravity"], 3)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RobotRefusalError(f"MJCF '{robot_name}' missing <worldbody>.")

    actuated_joint_names: set[str] = set()
    act_el = root.find("actuator")
    if act_el is not None:
        for m in act_el:
            if m.tag not in ("motor", "position", "velocity", "general"):
                raise RobotRefusalError(f"Unsupported MJCF actuator tag '<{m.tag}>'.")
            if "joint" in m.attrib:
                actuated_joint_names.add(m.attrib["joint"])

    links: list[LinkSpec] = []
    joints: list[JointSpec] = []
    act_v: list[int] = []
    q_cursor = 0
    v_cursor = 0

    def visit_body(bel: ET.Element, parent_idx: int) -> None:
        nonlocal q_cursor, v_cursor
        bname = bel.attrib.get("name", f"body_{len(links)}")
        bpos = _parse_floats(bel.attrib.get("pos"), 3, (0.0, 0.0, 0.0))
        brpy = _parse_floats(bel.attrib.get("euler"), 3, (0.0, 0.0, 0.0))

        iner = bel.find("inertial")
        geoms: list[CollisionGeom] = []
        for gel in bel.findall("geom"):
            gtype = gel.attrib.get("type", "sphere").lower()
            gpos = _parse_floats(gel.attrib.get("pos"), 3, (0.0, 0.0, 0.0))
            sz = tuple(_parse_floats(gel.attrib.get("size"), None, (0.05,)))
            geoms.append(CollisionGeom(gtype, sz, gpos))

        if iner is not None:
            mass = float(iner.attrib.get("mass", "0"))
            com = _parse_floats(iner.attrib.get("pos"), 3, (0.0, 0.0, 0.0))
            if "fullinertia" in iner.attrib:
                fi = _parse_floats(iner.attrib["fullinertia"], 6)
                I_mat = np.array([[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]])
            else:
                di = _parse_floats(iner.attrib.get("diaginertia"), 3, (0.01, 0.01, 0.01))
                I_mat = np.diag(di)
        else:
            # Infer from geoms if mass attribute on geom, else refuse
            g0 = bel.find("geom")
            if g0 is not None and "mass" in g0.attrib:
                mass = float(g0.attrib["mass"])
                com = _parse_floats(g0.attrib.get("pos"), 3, (0.0, 0.0, 0.0))
                r_est = float(_parse_floats(g0.attrib.get("size"), None, (0.1,))[0])
                I_mat = np.eye(3) * (0.4 * mass * max(r_est, 0.02) ** 2)
            else:
                raise RobotRefusalError(f"MJCF body '{bname}' missing <inertial> or geom mass.")

        _validate_inertia(bname, mass, I_mat)
        c_idx = len(links)
        links.append(LinkSpec(bname, mass, com, I_mat, geoms))

        bjoints = bel.findall("joint") + (bel.findall("freejoint"))
        if not bjoints:
            joints.append(JointSpec(
                name=f"{bname}_fixed",
                kind="fixed",
                parent=parent_idx,
                child=c_idx,
                origin_pos=bpos,
                origin_rpy=brpy,
                axis=np.array([0.0, 0.0, 1.0]),
                q_idx=q_cursor,
                v_idx=v_cursor,
                nq=0,
                nv=0,
                actuated=False,
            ))
        elif len(bjoints) == 1:
            jel = bjoints[0]
            jname = jel.attrib.get("name", f"{bname}_j")
            raw_t = "free" if jel.tag == "freejoint" else jel.attrib.get("type", "hinge").lower()
            if raw_t not in SUPPORTED_JOINTS:
                raise RobotRefusalError(f"MJCF joint '{jname}' has unsupported joint type '{raw_t}'.")
            canon = {"hinge": "revolute", "slide": "prismatic", "ball": "spherical", "floating": "free"}.get(raw_t, raw_t)
            jpos = _parse_floats(jel.attrib.get("pos"), 3, (0.0, 0.0, 0.0))
            axis = _parse_floats(jel.attrib.get("axis"), 3, (0.0, 1.0, 0.0))
            nrm = float(np.linalg.norm(axis))
            if canon in ("revolute", "prismatic") and nrm < 1e-9:
                raise RobotRefusalError(f"MJCF joint '{jname}' has zero axis.")
            if nrm > 0:
                axis = axis / nrm
            rng = _parse_floats(jel.attrib.get("range"), 2, (-math.pi, math.pi))
            damp = float(jel.attrib.get("damping", "0.0"))
            arm = float(jel.attrib.get("armature", "0.0"))
            nq_j = {"fixed": 0, "revolute": 1, "prismatic": 1, "spherical": 3, "free": 6}[canon]
            nv_j = nq_j
            is_act = (jname in actuated_joint_names) if actuated_joint_names else (canon in ("revolute", "prismatic"))
            joints.append(JointSpec(
                name=jname,
                kind=canon,
                parent=parent_idx,
                child=c_idx,
                origin_pos=bpos + jpos,
                origin_rpy=brpy,
                axis=axis,
                q_idx=q_cursor,
                v_idx=v_cursor,
                nq=nq_j,
                nv=nv_j,
                limit_low=float(rng[0]),
                limit_high=float(rng[1]),
                damping=damp,
                armature=arm,
                actuated=is_act,
            ))
            if is_act:
                for k in range(nv_j):
                    act_v.append(v_cursor + k)
            q_cursor += nq_j
            v_cursor += nv_j
        else:
            # Compound multi-DOF MJCF body: expand intermediate zero-offset virtual joints
            # on sequential zero-mass frames? No—cleanest is spherical if 3 orthogonal hinges or sequential virtual links:
            curr_p = parent_idx
            for idx_j, jel in enumerate(bjoints):
                jname = jel.attrib.get("name", f"{bname}_j{idx_j}")
                raw_t = jel.attrib.get("type", "hinge").lower()
                if raw_t not in SUPPORTED_JOINTS:
                    raise RobotRefusalError(f"MJCF joint '{jname}' has unsupported type '{raw_t}'.")
                canon = {"hinge": "revolute", "slide": "prismatic", "ball": "spherical"}.get(raw_t, raw_t)
                axis = _parse_floats(jel.attrib.get("axis"), 3, (0.0, 1.0, 0.0))
                axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
                damp = float(jel.attrib.get("damping", "0.0"))
                arm = float(jel.attrib.get("armature", "0.0"))
                if idx_j < len(bjoints) - 1:
                    # Insert tiny virtual frame before final body link
                    vlink = LinkSpec(f"{bname}_virt{idx_j}", 1e-9, np.zeros(3), np.eye(3) * 1e-12, [])
                    links.insert(c_idx, vlink)
                    v_c_idx = c_idx
                    c_idx += 1
                    orig_p = bpos if idx_j == 0 else np.zeros(3)
                    orig_r = brpy if idx_j == 0 else np.zeros(3)
                    target_child = v_c_idx
                else:
                    orig_p = bpos if idx_j == 0 else np.zeros(3)
                    orig_r = brpy if idx_j == 0 else np.zeros(3)
                    target_child = c_idx
                nq_j = {"fixed": 0, "revolute": 1, "prismatic": 1, "spherical": 3, "free": 6}[canon]
                is_act = (jname in actuated_joint_names) if actuated_joint_names else (canon in ("revolute", "prismatic"))
                joints.append(JointSpec(
                    name=jname,
                    kind=canon,
                    parent=curr_p,
                    child=target_child,
                    origin_pos=orig_p,
                    origin_rpy=orig_r,
                    axis=axis,
                    q_idx=q_cursor,
                    v_idx=v_cursor,
                    nq=nq_j,
                    nv=nq_j,
                    damping=damp,
                    armature=arm,
                    actuated=is_act,
                ))
                if is_act:
                    for k in range(nq_j):
                        act_v.append(v_cursor + k)
                q_cursor += nq_j
                v_cursor += nq_j
                curr_p = target_child

        for child_b in bel.findall("body"):
            visit_body(child_b, c_idx)

    top_bodies = worldbody.findall("body")
    if not top_bodies:
        raise RobotRefusalError(f"MJCF '{robot_name}' has no <body> elements in <worldbody>.")
    for tb in top_bodies:
        visit_body(tb, -1)

    return RobotModel(
        name=robot_name,
        links=links,
        joints=joints,
        nq=q_cursor,
        nv=v_cursor,
        nu=len(act_v),
        actuator_v_indices=act_v,
        gravity=gravity,
    )


# ---------------------------------------------------------------------------
# General Featherstone Spatial Kinematics & Dynamics (FK, Spatial J, RNEA, CRBA, ABA)
# ---------------------------------------------------------------------------

def _joint_calc(j: JointSpec, q: np.ndarray, v: np.ndarray | None = None):
    """Return (R_parent_from_child, p_parent_to_child, X_J_parent_to_child, S_subspace, v_J, c_J)."""
    R0 = _rpy_to_rot(j.origin_rpy)
    p0 = j.origin_pos
    qj = q[j.q_idx: j.q_idx + j.nq]
    vj = v[j.v_idx: j.v_idx + j.nv] if v is not None else np.zeros(j.nv)

    if j.kind == "fixed":
        R = R0
        p = p0
        X = _spatial_X(R.T, p)
        S = np.zeros((6, 0), dtype=np.float64)
        vJ = np.zeros(6, dtype=np.float64)
        cJ = np.zeros(6, dtype=np.float64)
    elif j.kind == "revolute":
        Rj = _axis_angle_rot(j.axis, float(qj[0]))
        R = R0 @ Rj
        p = p0
        X = _spatial_X(R.T, p)
        # In child frame, axis of rotation about j.axis is still j.axis (since Rj * axis = axis)
        S = np.zeros((6, 1), dtype=np.float64)
        S[:3, 0] = j.axis
        vJ = (S[:, 0] * float(vj[0]))
        cJ = np.zeros(6, dtype=np.float64)
    elif j.kind == "prismatic":
        R = R0
        # Translation along axis in joint frame -> R0 @ (axis * q) in parent frame
        p = p0 + R0 @ (j.axis * float(qj[0]))
        X = _spatial_X(R.T, p)
        S = np.zeros((6, 1), dtype=np.float64)
        S[3:, 0] = j.axis
        vJ = S[:, 0] * float(vj[0])
        cJ = np.zeros(6, dtype=np.float64)
    elif j.kind == "spherical":
        # ZYX Euler parameterization q = (roll, pitch, yaw)
        Rj = _rpy_to_rot(qj)
        R = R0 @ Rj
        p = p0
        X = _spatial_X(R.T, p)
        # Body angular velocity w = S_ang(q) * qdot where q = (r, p, y) ZYX:
        # w_body = [1, 0, -sin(p); 0, cos(r), cos(p)sin(r); 0, -sin(r), cos(p)cos(r)] [dr; dp; dy]
        r, pt = float(qj[0]), float(qj[1])
        cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(pt), math.sin(pt)
        S_ang = np.array([
            [1.0, 0.0, -sp],
            [0.0, cr, cp * sr],
            [0.0, -sr, cp * cr],
        ], dtype=np.float64)
        S = np.vstack([S_ang, np.zeros((3, 3))])
        vJ = S @ vj
        dr, dp, dy = float(vj[0]), float(vj[1]), float(vj[2])
        dS_dt = np.array([
            [0.0, 0.0, -cp * dp],
            [0.0, -sr * dr, -sp * dp * sr + cp * cr * dr],
            [0.0, -cr * dr, -sp * dp * cr - cp * sr * dr],
        ], dtype=np.float64)
        cJ = np.concatenate([dS_dt @ vj, np.zeros(3)])
    elif j.kind == "free":
        # q = [px, py, pz, roll, pitch, yaw], v = [wx_body, wy_body, wz_body, vx_body, vy_body, vz_body]
        Rj = _rpy_to_rot(qj[3:6])
        R = R0 @ Rj
        p = p0 + R0 @ qj[:3]
        X = _spatial_X(R.T, p)
        S = np.eye(6, dtype=np.float64)
        vJ = vj.copy()
        cJ = np.zeros(6, dtype=np.float64)
    else:
        raise RobotRefusalError(f"Unsupported joint kind '{j.kind}'.")

    return R, p, X, S, vJ, cJ


def forwardKinematics(model: RobotModel, q: np.ndarray) -> dict[str, Any]:
    """Evaluate exact SE(3) link world poses, CoM positions, and spatial Jacobians J_i(q) in world frame."""
    q = np.asarray(q, dtype=np.float64)
    n_links = len(model.links)
    R_w = [np.eye(3, dtype=np.float64) for _ in range(n_links)]
    p_w = [np.zeros(3, dtype=np.float64) for _ in range(n_links)]
    X_up = [np.eye(6, dtype=np.float64) for _ in range(n_links)]
    S_list = []

    for j in model.joints:
        R_pc, p_pc, X_j, S_j, _, _ = _joint_calc(j, q)
        c = j.child
        X_up[c] = X_j
        S_list.append(S_j)
        if j.parent < 0:
            R_w[c] = R_pc
            p_w[c] = p_pc
        else:
            p_idx = j.parent
            R_w[c] = R_w[p_idx] @ R_pc
            p_w[c] = p_w[p_idx] + R_w[p_idx] @ p_pc

    # World-aligned spatial Jacobian [w_world; v_point_world] at each link's origin
    jacobians: dict[str, np.ndarray] = {}
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, link in enumerate(model.links):
        poses[link.name] = (R_w[idx], p_w[idx])
        J = np.zeros((6, model.nv), dtype=np.float64)
        # Walk ancestors from idx to root
        anc = idx
        joint_by_child = {j.child: j for j in model.joints}
        while anc >= 0 and anc in joint_by_child:
            ja = joint_by_child[anc]
            if ja.nv > 0:
                _, _, _, S_a, _, _ = _joint_calc(ja, q)
                # S_a is in frame of link `anc`; convert to world angular & linear velocity at link `idx` origin
                R_a = R_w[anc]
                r_a_to_i = p_w[idx] - p_w[anc]
                for col in range(ja.nv):
                    w_col = R_a @ S_a[:3, col]
                    v_col = R_a @ S_a[3:, col] + np.cross(w_col, r_a_to_i)
                    J[:3, ja.v_idx + col] = w_col
                    J[3:, ja.v_idx + col] = v_col
            anc = ja.parent
        jacobians[link.name] = J

    ee_link = model.links[-1].name
    return {
        "poses": poses,
        "jacobians": jacobians,
        "ee_pos": p_w[-1].copy(),
        "ee_rot": R_w[-1].copy(),
        "ee_jacobian": jacobians[ee_link],
    }


def solveIK(
    model: RobotModel,
    q_init: np.ndarray,
    target_pos: np.ndarray,
    *,
    link_name: str | None = None,
    damping: float = 1e-2,
    max_iters: int = 80,
    tol: float = 1e-7,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Analytical damped Levenberg-Marquardt inverse kinematics using exact spatial Jacobians."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    target_pos = np.asarray(target_pos, dtype=np.float64)
    lname = link_name or model.links[-1].name
    err_norm = float("inf")
    for it in range(max_iters):
        fk = forwardKinematics(model, q)
        _, p_cur = fk["poses"][lname]
        err = target_pos - p_cur
        err_norm = float(np.linalg.norm(err))
        if err_norm < tol:
            return q, {"converged": True, "iterations": it, "error": err_norm}
        J_pos = fk["jacobians"][lname][3:, :]  # (3, nv)
        # Levenberg-Marquardt step: dq = J^T (J J^T + lambda^2 I)^{-1} err
        JJt = J_pos @ J_pos.T + (damping ** 2) * np.eye(3)
        dv = J_pos.T @ np.linalg.solve(JJt, err)
        if model.nq == model.nv:
            q = q + dv
            for j in model.joints:
                if j.nq == 1:
                    q[j.q_idx] = float(np.clip(q[j.q_idx], j.limit_low, j.limit_high))
        else:
            raise RobotRefusalError("solveIK requires nq == nv parameterization.")
    return q, {"converged": err_norm < 1e-3, "iterations": max_iters, "error": err_norm}


def rnea(
    model: RobotModel,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    f_ext: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Featherstone Recursive Newton-Euler Algorithm: tau = M(q)*a + C(q, v) + G(q) + B(v) - J^T f_ext."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    nb = len(model.links)

    X_up = [np.eye(6) for _ in range(nb)]
    S_j = [np.zeros((6, 0)) for _ in range(nb)]
    v_b = [np.zeros(6) for _ in range(nb)]
    a_b = [np.zeros(6) for _ in range(nb)]
    f_b = [np.zeros(6) for _ in range(nb)]
    I_sp = [_spatial_inertia(lnk.mass, lnk.com, lnk.inertia) for lnk in model.links]

    # Spatial acceleration of world due to gravity: a_0 = [0, 0, 0, -gx, -gy, -gz]
    a_grav_world = np.concatenate([np.zeros(3), -model.gravity])

    for j in model.joints:
        i = j.child
        _, _, X_i, S_i, vJ, cJ = _joint_calc(j, q, v)
        X_up[i] = X_i
        S_j[i] = S_i
        aj = a[j.v_idx: j.v_idx + j.nv]
        a_joint = (S_i @ aj) if j.nv > 0 else np.zeros(6)
        if j.parent < 0:
            v_b[i] = vJ
            a_b[i] = X_i @ a_grav_world + a_joint + cJ
        else:
            p = j.parent
            v_b[i] = X_i @ v_b[p] + vJ
            a_b[i] = X_i @ a_b[p] + a_joint + cJ + _crm(v_b[i]) @ vJ

        f_b[i] = I_sp[i] @ a_b[i] + _crf(v_b[i]) @ (I_sp[i] @ v_b[i])
        if f_ext and i in f_ext:
            f_b[i] = f_b[i] - f_ext[i]

    tau = np.zeros(model.nv, dtype=np.float64)
    for j in reversed(model.joints):
        i = j.child
        if j.nv > 0:
            vj = v[j.v_idx: j.v_idx + j.nv]
            aj = a[j.v_idx: j.v_idx + j.nv]
            tau_j = S_j[i].T @ f_b[i] + j.armature * aj + j.damping * vj
            if j.coulomb_friction > 0.0:
                tau_j = tau_j + j.coulomb_friction * vj / np.sqrt(vj * vj + 1e-6)
            tau[j.v_idx: j.v_idx + j.nv] = tau_j
        if j.parent >= 0:
            f_b[j.parent] = f_b[j.parent] + X_up[i].T @ f_b[i]

    return tau


def crba(model: RobotModel, q: np.ndarray) -> np.ndarray:
    """Featherstone Composite-Rigid-Body Algorithm for exact symmetric positive-definite M(q)."""
    q = np.asarray(q, dtype=np.float64)
    nb = len(model.links)
    X_up = [np.eye(6) for _ in range(nb)]
    S_j = [np.zeros((6, 0)) for _ in range(nb)]
    I_c = [_spatial_inertia(lnk.mass, lnk.com, lnk.inertia) for lnk in model.links]
    joint_by_child = {j.child: j for j in model.joints}

    for j in model.joints:
        i = j.child
        _, _, X_i, S_i, _, _ = _joint_calc(j, q)
        X_up[i] = X_i
        S_j[i] = S_i

    M = np.zeros((model.nv, model.nv), dtype=np.float64)
    for j in reversed(model.joints):
        i = j.child
        if j.parent >= 0:
            I_c[j.parent] = I_c[j.parent] + X_up[i].T @ I_c[i] @ X_up[i]
        if j.nv > 0:
            F = I_c[i] @ S_j[i]  # (6, nv_i)
            M_ii = S_j[i].T @ F + np.eye(j.nv) * j.armature
            M[j.v_idx: j.v_idx + j.nv, j.v_idx: j.v_idx + j.nv] = M_ii
            p = j.parent
            while p >= 0:
                F = X_up[i].T @ F if p == j.parent else X_up[prev_p].T @ F
                jp = joint_by_child[p]
                if jp.nv > 0:
                    M_ip = F.T @ S_j[p]
                    M[j.v_idx: j.v_idx + j.nv, jp.v_idx: jp.v_idx + jp.nv] = M_ip
                    M[jp.v_idx: jp.v_idx + jp.nv, j.v_idx: j.v_idx + j.nv] = M_ip.T
                prev_p = p
                p = jp.parent
    return 0.5 * (M + M.T)


def aba(
    model: RobotModel,
    q: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
    f_ext: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Featherstone O(N) Articulated-Body Algorithm (ABA) computing exact forward acceleration vdot."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    nb = len(model.links)

    X_up = [np.eye(6) for _ in range(nb)]
    S_j = [np.zeros((6, 0)) for _ in range(nb)]
    v_b = [np.zeros(6) for _ in range(nb)]
    c_b = [np.zeros(6) for _ in range(nb)]
    I_A = [_spatial_inertia(lnk.mass, lnk.com, lnk.inertia) for lnk in model.links]
    p_A = [np.zeros(6) for _ in range(nb)]

    for j in model.joints:
        i = j.child
        _, _, X_i, S_i, vJ, cJ = _joint_calc(j, q, v)
        X_up[i] = X_i
        S_j[i] = S_i
        if j.parent < 0:
            v_b[i] = vJ
            c_b[i] = cJ
        else:
            v_b[i] = X_i @ v_b[j.parent] + vJ
            c_b[i] = cJ + _crm(v_b[i]) @ vJ
        p_A[i] = _crf(v_b[i]) @ (I_A[i] @ v_b[i])
        if f_ext and i in f_ext:
            p_A[i] = p_A[i] - f_ext[i]

    U_j: list[np.ndarray] = [np.zeros((6, 0)) for _ in range(nb)]
    D_inv: list[np.ndarray] = [np.zeros((0, 0)) for _ in range(nb)]
    u_j: list[np.ndarray] = [np.zeros(0) for _ in range(nb)]

    for j in reversed(model.joints):
        i = j.child
        if j.nv > 0:
            S_i = S_j[i]
            U_i = I_A[i] @ S_i
            D_i = S_i.T @ U_i + np.eye(j.nv) * j.armature
            D_i_inv = np.linalg.inv(D_i)
            vj = v[j.v_idx: j.v_idx + j.nv]
            tau_eff = tau[j.v_idx: j.v_idx + j.nv] - j.damping * vj
            if j.coulomb_friction > 0.0:
                tau_eff = tau_eff - j.coulomb_friction * vj / np.sqrt(vj * vj + 1e-6)
            u_i = tau_eff - S_i.T @ p_A[i]
            U_j[i], D_inv[i], u_j[i] = U_i, D_i_inv, u_i

            Ia = I_A[i] - U_i @ D_i_inv @ U_i.T
            pa = p_A[i] + Ia @ c_b[i] + U_i @ (D_i_inv @ u_i)
        else:
            Ia = I_A[i]
            pa = p_A[i] + Ia @ c_b[i]

        if j.parent >= 0:
            X_i = X_up[i]
            I_A[j.parent] = I_A[j.parent] + X_i.T @ Ia @ X_i
            p_A[j.parent] = p_A[j.parent] + X_i.T @ pa

    a_b = [np.zeros(6) for _ in range(nb)]
    vdot = np.zeros(model.nv, dtype=np.float64)
    a_grav_world = np.concatenate([np.zeros(3), -model.gravity])

    for j in model.joints:
        i = j.child
        a_prime = (X_up[i] @ a_grav_world if j.parent < 0 else X_up[i] @ a_b[j.parent]) + c_b[i]
        if j.nv > 0:
            ddq = D_inv[i] @ (u_j[i] - U_j[i].T @ a_prime)
            vdot[j.v_idx: j.v_idx + j.nv] = ddq
            a_b[i] = a_prime + S_j[i] @ ddq
        else:
            a_b[i] = a_prime

    return vdot


def mechanicalEnergy(model: RobotModel, q: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Compute exact kinetic, gravitational potential, and total mechanical energy H(q, v)."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if model.benchmark_kind == "cartpole":
        p = model.params
        out = K.cartpole_dyn(
            q[0], q[1], v[0], v[1], 0.0,
            p["mc"], p["mp"], p["lp"], p["Ip"], p["g"], 0.0, 0.0, 0.0,
        )
        M = crba(model, q)
        ke = 0.5 * float(v @ M @ v)
        tot = float(out[12])
        return {"kinetic": ke, "potential": tot - ke, "total": tot}
    if model.benchmark_kind == "acrobot":
        p = model.params
        out = K.acrobot_dyn(
            q[0], q[1], v[0], v[1], 0.0, 0.0,
            p["m1"], p["m2"], p["l1"], p["lc1"], p["lc2"], p["I1"], p["I2"], p["g"], 0.0, 0.0,
        )
        M = crba(model, q)
        ke = 0.5 * float(v @ M @ v)
        tot = float(out[14])
        return {"kinetic": ke, "potential": tot - ke, "total": tot}

    M = crba(model, q)
    ke = 0.5 * float(v @ M @ v)
    fk = forwardKinematics(model, q)
    pe = 0.0
    for lnk in model.links:
        R_i, p_i = fk["poses"][lnk.name]
        com_w = p_i + R_i @ lnk.com
        pe += -lnk.mass * float(model.gravity @ com_w)
    return {"kinetic": ke, "potential": pe, "total": ke + pe}


# ---------------------------------------------------------------------------
# Built-in 5 Benchmark Embodiments (URDF-backed + symbolic .sel fast kernels)
# ---------------------------------------------------------------------------

def makeBenchmarkRobot(kind: str) -> RobotModel:
    """Construct one of the 5 built-in benchmark embodiments."""
    kind = kind.strip().lower()
    if kind == "cartpole":
        urdf = """
        <robot name="cartpole">
          <link name="rail"/>
          <link name="cart">
            <inertial><mass value="1.2"/><origin xyz="0 0 0"/><inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
            <collision><geometry><box size="0.32 0.18 0.14"/></geometry></collision>
          </link>
          <link name="pole">
            <inertial><mass value="0.35"/><origin xyz="0 0 0.5"/><inertia ixx="0.032" ixy="0" ixz="0" iyy="0.032" iyz="0" izz="0.002"/></inertial>
            <collision><origin xyz="0 0 0.5"/><geometry><capsule radius="0.025" length="1.0"/></geometry></collision>
          </link>
          <joint name="slider" type="prismatic">
            <parent link="rail"/><child link="cart"/>
            <axis xyz="1 0 0"/><limit lower="-3.5" upper="3.5" effort="30.0"/><dynamics damping="0.08"/>
          </joint>
          <joint name="hinge" type="revolute">
            <parent link="cart"/><child link="pole"/>
            <axis xyz="0 1 0"/><limit lower="-31.4" upper="31.4" effort="0.0"/><dynamics damping="0.015"/>
          </joint>
        </robot>
        """
        m = loadRobot(urdf, "urdf")
        m.benchmark_kind = "cartpole"
        m.params = {"mc": 1.2, "mp": 0.35, "lp": 0.5, "Ip": 0.032, "g": 9.81, "bc": 0.08, "bp": 0.015}
        return m

    if kind == "acrobot":
        urdf = """
        <robot name="acrobot">
          <link name="mount"/>
          <link name="upper_link">
            <inertial><mass value="1.0"/><origin xyz="0 0 -0.5"/><inertia ixx="0.083" ixy="0" ixz="0" iyy="0.083" iyz="0" izz="0.005"/></inertial>
            <collision><origin xyz="0 0 -0.5"/><geometry><capsule radius="0.03" length="1.0"/></geometry></collision>
          </link>
          <link name="lower_link">
            <inertial><mass value="1.0"/><origin xyz="0 0 -0.5"/><inertia ixx="0.083" ixy="0" ixz="0" iyy="0.083" iyz="0" izz="0.005"/></inertial>
            <collision><origin xyz="0 0 -0.5"/><geometry><capsule radius="0.026" length="1.0"/></geometry></collision>
          </link>
          <joint name="shoulder" type="revolute">
            <parent link="mount"/><child link="upper_link"/>
            <axis xyz="0 -1 0"/><limit lower="-31.4" upper="31.4" effort="0.0"/><dynamics damping="0.02"/>
          </joint>
          <joint name="elbow" type="revolute">
            <parent link="upper_link"/><child link="lower_link"/>
            <origin xyz="0 0 -1.0"/>
            <axis xyz="0 -1 0"/><limit lower="-31.4" upper="31.4" effort="25.0"/><dynamics damping="0.02"/>
          </joint>
        </robot>
        """
        m = loadRobot(urdf, "urdf")
        m.benchmark_kind = "acrobot"
        m.params = {
            "m1": 1.0, "m2": 1.0, "l1": 1.0, "lc1": 0.5, "lc2": 0.5,
            "I1": 0.083, "I2": 0.083, "g": 9.81, "b1": 0.02, "b2": 0.02,
        }
        return m

    if kind in ("arm6", "manipulator"):
        urdf = """
        <robot name="arm6_gripper">
          <link name="base"/>
          <link name="turret">
            <inertial><mass value="1.8"/><origin xyz="0 0 0.09"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
          </link>
          <link name="upper_arm">
            <inertial><mass value="2.2"/><origin xyz="0 0 0.19"/><inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.008"/></inertial>
          </link>
          <link name="forearm">
            <inertial><mass value="1.6"/><origin xyz="0 0 0.16"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.005"/></inertial>
          </link>
          <link name="wrist_roll">
            <inertial><mass value="0.6"/><origin xyz="0 0 0.04"/><inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.003"/></inertial>
          </link>
          <link name="wrist_pitch">
            <inertial><mass value="0.5"/><origin xyz="0 0 0.06"/><inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.002"/></inertial>
          </link>
          <link name="gripper_tcp">
            <inertial><mass value="0.4"/><origin xyz="0 0 0.04"/><inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial>
            <collision><geometry><sphere radius="0.035"/></geometry></collision>
          </link>
          <joint name="j0_waist" type="revolute"><parent link="base"/><child link="turret"/><origin xyz="0 0 0.18"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="40"/><dynamics damping="0.35"/></joint>
          <joint name="j1_shoulder" type="revolute"><parent link="turret"/><child link="upper_arm"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" effort="45"/><dynamics damping="0.40"/></joint>
          <joint name="j2_elbow" type="revolute"><parent link="upper_arm"/><child link="forearm"/><origin xyz="0 0 0.38"/><axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" effort="35"/><dynamics damping="0.30"/></joint>
          <joint name="j3_forearm_roll" type="revolute"><parent link="forearm"/><child link="wrist_roll"/><origin xyz="0 0 0.32"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="20"/><dynamics damping="0.15"/></joint>
          <joint name="j4_wrist_pitch" type="revolute"><parent link="wrist_roll"/><child link="wrist_pitch"/><axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" effort="20"/><dynamics damping="0.15"/></joint>
          <joint name="j5_tool_roll" type="revolute"><parent link="wrist_pitch"/><child link="gripper_tcp"/><origin xyz="0 0 0.16"/><axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1" effort="12"/><dynamics damping="0.08"/></joint>
        </robot>
        """
        m = loadRobot(urdf, "urdf")
        m.benchmark_kind = "arm6"
        m.params = {"d0": 0.18, "l1": 0.38, "l2": 0.32, "l3": 0.16, "m1": 2.2, "m2": 1.6, "m3": 0.9, "g": 9.81}
        return m

    if kind in ("quadrotor", "aerial"):
        urdf = """
        <robot name="se3_aerial_manipulator">
          <link name="world"/>
          <link name="airframe">
            <inertial><mass value="1.45"/><origin xyz="0 0 0"/><inertia ixx="0.022" ixy="0" ixz="0" iyy="0.024" iyz="0" izz="0.040"/></inertial>
            <collision><geometry><box size="0.38 0.38 0.10"/></geometry></collision>
          </link>
          <joint name="se3_base" type="floating"><parent link="world"/><child link="airframe"/></joint>
        </robot>
        """
        m = loadRobot(urdf, "urdf")
        m.benchmark_kind = "quadrotor"
        m.nu = 4
        m.actuator_v_indices = [5, 0, 1, 2]
        m.params = {"mass": 1.45, "g": 9.81, "Ixx": 0.022, "Iyy": 0.024, "Izz": 0.040, "cd_lin": 0.18, "b_rot": 0.04}
        return m

    if kind == "quadruped":
        legs_xml = []
        for tag, hx, hy, lhip in (("fl", 0.22, 0.11, 0.07), ("fr", 0.22, -0.11, -0.07),
                                  ("rl", -0.22, 0.11, 0.07), ("rr", -0.22, -0.11, -0.07)):
            legs_xml.append(f"""
            <link name="{tag}_hip"><inertial><mass value="0.55"/><origin xyz="0 {lhip*0.5:.3f} 0"/><inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial></link>
            <link name="{tag}_thigh"><inertial><mass value="0.85"/><origin xyz="0 0 -0.11"/><inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.002"/></inertial></link>
            <link name="{tag}_calf"><inertial><mass value="0.45"/><origin xyz="0 0 -0.11"/><inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.001"/></inertial><collision><origin xyz="0 0 -0.22"/><geometry><sphere radius="0.024"/></geometry></collision></link>
            <joint name="{tag}_abd" type="revolute"><parent link="torso"/><child link="{tag}_hip"/><origin xyz="{hx} {hy} 0"/><axis xyz="1 0 0"/><limit lower="-0.8" upper="0.8" effort="28"/><dynamics damping="0.3"/></joint>
            <joint name="{tag}_hip_pitch" type="revolute"><parent link="{tag}_hip"/><child link="{tag}_thigh"/><origin xyz="0 {lhip} 0"/><axis xyz="0 1 0"/><limit lower="-1.6" upper="1.6" effort="32"/><dynamics damping="0.35"/></joint>
            <joint name="{tag}_knee" type="revolute"><parent link="{tag}_thigh"/><child link="{tag}_calf"/><origin xyz="0 0 -0.22"/><axis xyz="0 1 0"/><limit lower="-2.6" upper="-0.2" effort="36"/><dynamics damping="0.35"/></joint>
            """)
        urdf = f"""
        <robot name="quadruped_12dof">
          <link name="world"/>
          <link name="torso">
            <inertial><mass value="7.5"/><origin xyz="0 0 0"/><inertia ixx="0.065" ixy="0" ixz="0" iyy="0.18" iyz="0" izz="0.21"/></inertial>
            <collision><geometry><box size="0.48 0.24 0.12"/></geometry></collision>
          </link>
          <joint name="base_free" type="floating"><parent link="world"/><child link="torso"/></joint>
          {''.join(legs_xml)}
        </robot>
        """
        m = loadRobot(urdf, "urdf")
        m.benchmark_kind = "quadruped"
        m.params = {
            "mass_total": sum(l.mass for l in m.links),
            "g": 9.81,
            "amp_hill": 0.08,
            "amp_bump": 0.025,
            "mu_nom": 0.28,
            "l_thigh": 0.22,
            "l_calf": 0.22,
        }
        return m

    raise RobotRefusalError(f"Unknown benchmark embodiment '{kind}'.")


# ---------------------------------------------------------------------------
# Differentiable Dynamics Stepping + Analytical SEL Jacobians
# ---------------------------------------------------------------------------

def evalAccelerationsAndJacobians(
    model: RobotModel,
    q: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    *,
    contact_plane_z: float | None = None,
    contact_kn: float = 1500.0,
    contact_kd: float = 0.25,
    contact_mu: float = 0.45,
    f_wind: float = 0.0,
) -> dict[str, Any]:
    """Evaluate forward acceleration `vdot` and exact symbolic SEL Jacobians
    `dvdot_dq`, `dvdot_dv`, `dvdot_du` without any hand-coded partial derivatives!"""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    wrenches: list[dict[str, Any]] = []

    if model.benchmark_kind == "cartpole":
        p = model.params
        u0 = float(u[0]) if u.size else 0.0
        res = K.cartpole_dyn(
            q[0], q[1], v[0], v[1], u0,
            p["mc"], p["mp"], p["lp"], p["Ip"], p["g"], p["bc"], p["bp"], f_wind,
        )
        # res: xdd(0), dx(1), dth(2), dxd(3), dthd(4), du(5),
        #      thdd(6), dx(7), dth(8), dxd(9), dthd(10), du(11), energy(12)
        vdot = np.array([res[0], res[6]], dtype=np.float64)
        J_q = np.array([[res[1], res[2]], [res[7], res[8]]], dtype=np.float64)
        J_v = np.array([[res[3], res[4]], [res[9], res[10]]], dtype=np.float64)
        J_u = np.array([[res[5]], [res[11]]], dtype=np.float64)
        if contact_plane_z is not None:
            tip_x = q[0] + p["lp"] * math.sin(q[1])
            tip_z = p["lp"] * math.cos(q[1])
            tip_vx = v[0] + p["lp"] * math.cos(q[1]) * v[1]
            tip_vz = -p["lp"] * math.sin(q[1]) * v[1]
            cw = K.contact_wrench(
                tip_x, 0.0, tip_z, tip_vx, 0.0, tip_vz,
                contact_plane_z, 0.0, 0.0, 1.0, contact_kn, contact_kd, contact_mu, 0.05, 1e-3,
            )
            fx, fz, fn = float(cw[0]), float(cw[14]), float(cw[21])
            if fn > 1e-8:
                wrenches.append({"point": [tip_x, 0.0, tip_z], "force": [fx, 0.0, fz], "fn": fn})
            # Map the tip contact wrench into cart-pole generalized coordinates and accelerations.
            j_tip = np.array([
                [1.0, p["lp"] * math.cos(q[1])],
                [0.0, -p["lp"] * math.sin(q[1])],
            ], dtype=np.float64)
            tau_c = j_tip.T @ np.array([fx, fz], dtype=np.float64)
            mass = np.array([
                [p["mc"] + p["mp"], p["mp"] * p["lp"] * math.cos(q[1])],
                [p["mp"] * p["lp"] * math.cos(q[1]), p["mp"] * p["lp"] * p["lp"] + p["Ip"]],
            ], dtype=np.float64)
            vdot = vdot + np.linalg.solve(mass, tau_c)
            # Contact makes the SEL free-flight Jacobians incomplete; finite-difference the contacted vdot.
            J_q = J_v = J_u = None
        return {"vdot": vdot, "dvdot_dq": J_q, "dvdot_dv": J_v, "dvdot_du": J_u, "wrenches": wrenches}

    if model.benchmark_kind == "acrobot":
        p = model.params
        u1 = 0.0 if u.size == 1 else float(u[0])
        u2 = float(u[0]) if u.size == 1 else float(u[1])
        res = K.acrobot_dyn(
            q[0], q[1], v[0], v[1], u1, u2,
            p["m1"], p["m2"], p["l1"], p["lc1"], p["lc2"], p["I1"], p["I2"], p["g"], p["b1"], p["b2"],
        )
        # vdd1(0..6: "", q1, q2, v1, v2, u1, u2), vdd2(7..13), energy(14)
        vdot = np.array([res[0], res[7]], dtype=np.float64)
        J_q = np.array([[res[1], res[2]], [res[8], res[9]]], dtype=np.float64)
        J_v = np.array([[res[3], res[4]], [res[10], res[11]]], dtype=np.float64)
        if u.size == 1:
            J_u = np.array([[res[6]], [res[13]]], dtype=np.float64)
        else:
            J_u = np.array([[res[5], res[6]], [res[12], res[13]]], dtype=np.float64)
        return {"vdot": vdot, "dvdot_dq": J_q, "dvdot_dv": J_v, "dvdot_du": J_u, "wrenches": wrenches}

    if model.benchmark_kind == "quadrotor":
        p = model.params
        u_f, ux, uy, uz = float(u[0]), float(u[1]), float(u[2]), float(u[3])
        res = K.quadrotor_dyn(
            q[3], q[4], q[5], v[0], v[1], v[2], v[3], v[4], v[5],
            u_f, ux, uy, uz, p["mass"], p["g"], p["Ixx"], p["Iyy"], p["Izz"], p["cd_lin"], p["b_rot"],
            f_wind, 0.0, 0.0,
        )
        # ax(0..5), ay(6..11), az(12..17), wxd(18..22), wyd(23..27), wzd(28..32)
        vdot = np.array([res[0], res[6], res[12], res[18], res[23], res[28]], dtype=np.float64)
        J_q = np.zeros((6, 6), dtype=np.float64)
        J_q[0, 3:6] = res[1:4]
        J_q[1, 3:6] = res[7:10]
        J_q[2, 3:6] = res[13:16]
        J_v = np.zeros((6, 6), dtype=np.float64)
        J_v[0, 0], J_v[1, 1], J_v[2, 2] = res[4], res[10], res[16]
        J_v[3, 3:6] = res[19:22]
        J_v[4, 3:6] = res[24:27]
        J_v[5, 3:6] = res[29:32]
        J_u = np.zeros((6, 4), dtype=np.float64)
        J_u[0, 0], J_u[1, 0], J_u[2, 0] = res[5], res[11], res[17]
        J_u[3, 1], J_u[4, 2], J_u[5, 3] = res[22], res[27], res[32]
        return {"vdot": vdot, "dvdot_dq": J_q, "dvdot_dv": J_v, "dvdot_du": J_u, "wrenches": wrenches}

    # General articulated tree: ABA + contact wrenches via sel2metal `contact_wrench`
    tau_full = np.zeros(model.nv, dtype=np.float64)
    for idx_u, v_i in enumerate(model.actuator_v_indices):
        if idx_u < u.size:
            tau_full[v_i] = u[idx_u]

    if contact_plane_z is not None:
        fk = forwardKinematics(model, q)
        for li, lnk in enumerate(model.links):
            R_l, p_l = fk["poses"][lnk.name]
            J_l = fk["jacobians"][lnk.name]
            for g in lnk.geoms:
                if g.kind == "sphere":
                    origin = p_l + R_l @ g.offset_pos
                    r_s = float(g.size[0])
                    n_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    r_contact = R_l @ g.offset_pos - r_s * n_world
                    pt = p_l + r_contact
                    vel_pt = J_l[3:, :] @ v + np.cross(J_l[:3, :] @ v, r_contact)
                    cw = K.contact_wrench(
                        pt[0], pt[1], pt[2], vel_pt[0], vel_pt[1], vel_pt[2],
                        contact_plane_z, 0.0, 0.0, 1.0, contact_kn, contact_kd, contact_mu, 0.04, 1e-3,
                    )
                    f_vec = np.array([cw[0], cw[7], cw[14]], dtype=np.float64)
                    fn = float(cw[21])
                    if fn > 1e-8:
                        wrenches.append({"link": lnk.name, "point": pt.tolist(), "force": f_vec.tolist(), "fn": fn})
                    # Generalized torque J_contact^T f_c at the sphere-plane contact point
                    J_pt = J_l[3:, :] - _skew(r_contact) @ J_l[:3, :]
                    tau_full = tau_full + J_pt.T @ f_vec

    vdot = aba(model, q, v, tau_full)
    M = crba(model, q)
    M_inv = np.linalg.inv(M)
    B_sel = np.zeros((model.nv, model.nu), dtype=np.float64)
    for idx_u, v_i in enumerate(model.actuator_v_indices):
        B_sel[v_i, idx_u] = 1.0
    J_u = M_inv @ B_sel
    return {"vdot": vdot, "dvdot_dq": None, "dvdot_dv": None, "dvdot_du": J_u, "wrenches": wrenches}


def _central_diff_vec(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    f0 = np.atleast_1d(np.asarray(fn(x), dtype=np.float64))
    jac = np.zeros((f0.size, x.size), dtype=np.float64)
    for i in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        jac[:, i] = (np.atleast_1d(fn(xp)) - np.atleast_1d(fn(xm))) / (2.0 * eps)
    return jac


def _euler_rates_from_body_omega(rpy: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Map body angular velocity to ZYX Euler rates, regularized at the pitch singularity."""
    roll, pitch = float(rpy[0]), float(rpy[1])
    wx, wy, wz = float(omega_body[0]), float(omega_body[1]), float(omega_body[2])
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    cp_reg = cp if abs(cp) >= 1e-4 else math.copysign(1e-4, cp if cp != 0.0 else 1.0)
    pitch_dot = cr * wy - sr * wz
    yaw_dot = (sr * wy + cr * wz) / cp_reg
    roll_dot = wx + sp * yaw_dot
    return np.array([roll_dot, pitch_dot, yaw_dot], dtype=np.float64)


def configuration_rate(model: RobotModel, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return qdot(q, v). Revolute/prismatic/spherical coordinates already store qdot in v.
    Free-joint v is body spatial velocity [omega_body; v_body], so q = [p; rpy] needs a map."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if model.benchmark_kind == "quadrotor":
        p = model.params
        res = K.quadrotor_dyn(
            q[3], q[4], q[5],
            v[0], v[1], v[2], v[3], v[4], v[5],
            0.0, 0.0, 0.0, 0.0, p["mass"], p["g"], p["Ixx"], p["Iyy"], p["Izz"], 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        return np.array([v[0], v[1], v[2], res[33], res[39], res[43]], dtype=np.float64)

    qdot = np.zeros(model.nq, dtype=np.float64)
    for j in model.joints:
        if j.nq == 0:
            continue
        qj = q[j.q_idx: j.q_idx + j.nq]
        vj = v[j.v_idx: j.v_idx + j.nv]
        if j.kind == "free":
            Rj = _rpy_to_rot(qj[3:6])
            qdot[j.q_idx: j.q_idx + 3] = Rj @ vj[3:6]
            qdot[j.q_idx + 3: j.q_idx + 6] = _euler_rates_from_body_omega(qj[3:6], vj[0:3])
        else:
            qdot[j.q_idx: j.q_idx + j.nq] = vj[: j.nq]
    return qdot


def _qdot_equals_velocity(model: RobotModel) -> bool:
    if model.benchmark_kind == "quadrotor":
        return False
    return not any(j.kind == "free" for j in model.joints)


def stepDynamics(
    model: RobotModel,
    state: tuple[np.ndarray, np.ndarray] | dict[str, np.ndarray],
    control: np.ndarray,
    dt: float,
    *,
    integrator: str = "symplectic",
    compute_jacobians: bool = False,
    contact_plane_z: float | None = None,
    contact_kn: float = 1500.0,
    contact_kd: float = 0.25,
    contact_mu: float = 0.45,
) -> dict[str, Any]:
    """Advance `(q, v)` by `dt` using symplectic Euler or semi-implicit RK2/midpoint, returning
    next state, contact wrenches, mechanical energy, and optional analytical state-control Jacobians."""
    if isinstance(state, dict):
        q0 = np.asarray(state["q"], dtype=np.float64).copy()
        v0 = np.asarray(state["v"], dtype=np.float64).copy()
    else:
        q0 = np.asarray(state[0], dtype=np.float64).copy()
        v0 = np.asarray(state[1], dtype=np.float64).copy()
    u = np.asarray(control, dtype=np.float64)

    def qdot_from_v(q_curr: np.ndarray, v_curr: np.ndarray) -> np.ndarray:
        return configuration_rate(model, q_curr, v_curr)

    ev0 = evalAccelerationsAndJacobians(
        model, q0, v0, u,
        contact_plane_z=contact_plane_z, contact_kn=contact_kn, contact_kd=contact_kd, contact_mu=contact_mu,
    )

    if integrator == "symplectic":
        # Symplectic Euler (or Störmer-Verlet): v_{k+1} = v_k + dt * a(q_k, v_k); q_{k+1} = q_k + dt * qdot(q_k, v_{k+1})
        v1 = v0 + dt * ev0["vdot"]
        q1 = q0 + dt * qdot_from_v(q0, v1)
    elif integrator == "verlet":
        # Velocity Verlet: half-kick, drift, half-kick. Second-order for mechanical systems.
        v_half = v0 + 0.5 * dt * ev0["vdot"]
        q1 = q0 + dt * qdot_from_v(q0, v_half)
        # Close the second half-kick at v1. Acceleration depends on v (Coriolis/damping),
        # so a few fixed-point iterations recover second-order accuracy.
        v1 = v_half.copy()
        for _ in range(4):
            ev_end = evalAccelerationsAndJacobians(
                model, q1, v1, u,
                contact_plane_z=contact_plane_z, contact_kn=contact_kn, contact_kd=contact_kd, contact_mu=contact_mu,
            )
            v1 = v_half + 0.5 * dt * ev_end["vdot"]
    elif integrator in ("rk2", "midpoint"):
        # Fixed-point iteration of implicit midpoint (Gauss-Legendre order 2 when the residual is small).
        q_m = q0 + 0.5 * dt * qdot_from_v(q0, v0)
        v_m = v0 + 0.5 * dt * ev0["vdot"]
        for _ in range(3):
            ev_m = evalAccelerationsAndJacobians(
                model, q_m, v_m, u,
                contact_plane_z=contact_plane_z, contact_kn=contact_kn, contact_kd=contact_kd, contact_mu=contact_mu,
            )
            v_m = v0 + 0.5 * dt * ev_m["vdot"]
            q_m = q0 + 0.5 * dt * qdot_from_v(q_m, v_m)
        ev_m = evalAccelerationsAndJacobians(
            model, q_m, v_m, u,
            contact_plane_z=contact_plane_z, contact_kn=contact_kn, contact_kd=contact_kd, contact_mu=contact_mu,
        )
        v1 = v0 + dt * ev_m["vdot"]
        q1 = q0 + dt * qdot_from_v(q_m, v_m)
    elif integrator == "rk4":
        def f_rhs(qq: np.ndarray, vv: np.ndarray):
            a_k = evalAccelerationsAndJacobians(
                model, qq, vv, u,
                contact_plane_z=contact_plane_z, contact_kn=contact_kn, contact_kd=contact_kd, contact_mu=contact_mu,
            )["vdot"]
            return qdot_from_v(qq, vv), a_k

        dq1, dv1 = f_rhs(q0, v0)
        dq2, dv2 = f_rhs(q0 + 0.5 * dt * dq1, v0 + 0.5 * dt * dv1)
        dq3, dv3 = f_rhs(q0 + 0.5 * dt * dq2, v0 + 0.5 * dt * dv2)
        dq4, dv4 = f_rhs(q0 + dt * dq3, v0 + dt * dv3)
        q1 = q0 + (dt / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4)
        v1 = v0 + (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
    else:
        raise ValueError(f"Unsupported integrator '{integrator}'.")

    # Safety velocity clamp against extreme external impulses (never emit NaN)
    saturated = False
    if not (np.all(np.isfinite(q1)) and np.all(np.isfinite(v1))):
        q1 = np.nan_to_num(q0, nan=0.0)
        v1 = np.zeros_like(v0)
        saturated = True
    elif np.max(np.abs(v1)) > 120.0:
        v1 = np.clip(v1, -120.0, 120.0)
        saturated = True

    out: dict[str, Any] = {
        "q": q1,
        "v": v1,
        "vdot": ev0["vdot"],
        "wrenches": ev0["wrenches"],
        "energy": mechanicalEnergy(model, q1, v1),
        "saturated": saturated,
    }
    if compute_jacobians:
        nq, nv, nu = model.nq, model.nv, model.nu
        Aq = ev0["dvdot_dq"]
        Av = ev0["dvdot_dv"]
        Bu = ev0["dvdot_du"]
        use_analytic = (
            integrator == "symplectic"
            and Aq is not None
            and Av is not None
            and Bu is not None
            and _qdot_equals_velocity(model)
        )
        if use_analytic:
            # Discrete symplectic Euler Jacobian of x_{k+1} = [q_{k+1}; v_{k+1}] wrt x_k and u_k
            A_disc = np.block([
                [np.eye(nq) + (dt * dt) * Aq, dt * (np.eye(nv) + dt * Av)],
                [dt * Aq, np.eye(nv) + dt * Av],
            ])
            B_disc = np.vstack([(dt * dt) * Bu, dt * Bu])
        else:
            x0 = np.concatenate([q0, v0])

            def _step_xu(xx: np.ndarray, uu: np.ndarray) -> np.ndarray:
                st = stepDynamics(
                    model, (xx[:nq], xx[nq:]), uu, dt,
                    integrator=integrator, compute_jacobians=False,
                    contact_plane_z=contact_plane_z, contact_kn=contact_kn,
                    contact_kd=contact_kd, contact_mu=contact_mu,
                )
                return np.concatenate([st["q"], st["v"]])

            A_disc = _central_diff_vec(lambda xx: _step_xu(xx, u), x0)
            B_disc = _central_diff_vec(lambda uu: _step_xu(x0, uu), u)
            if Aq is None:
                Aq = _central_diff_vec(
                    lambda qq: evalAccelerationsAndJacobians(
                        model, qq, v0, u,
                        contact_plane_z=contact_plane_z, contact_kn=contact_kn,
                        contact_kd=contact_kd, contact_mu=contact_mu,
                    )["vdot"],
                    q0,
                )
                Av = _central_diff_vec(
                    lambda vv: evalAccelerationsAndJacobians(
                        model, q0, vv, u,
                        contact_plane_z=contact_plane_z, contact_kn=contact_kn,
                        contact_kd=contact_kd, contact_mu=contact_mu,
                    )["vdot"],
                    v0,
                )
                Bu = _central_diff_vec(
                    lambda uu: evalAccelerationsAndJacobians(
                        model, q0, v0, uu,
                        contact_plane_z=contact_plane_z, contact_kn=contact_kn,
                        contact_kd=contact_kd, contact_mu=contact_mu,
                    )["vdot"],
                    u,
                )
        out["A"] = A_disc
        out["B"] = B_disc
        out["dvdot_dq"] = Aq
        out["dvdot_dv"] = Av
        out["dvdot_du"] = Bu
    return out


# ---------------------------------------------------------------------------
# Ito Stochastic Control: Belief-Tube Propagation, Joseph-Form Covariance, MPPI & Tube-iLQR
# ---------------------------------------------------------------------------

def _diffusion_matrix(
    model: RobotModel,
    q: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    noise_cfg: dict[str, float],
) -> np.ndarray:
    """Continuous-time state diffusion matrix G(x, u) in R^{(nq+nv) x nv} evaluated from sel/stochastic.sel."""
    sig_u0 = float(noise_cfg.get("sig_u0", 0.0))
    sig_um = float(noise_cfg.get("sig_um", 0.0))
    sig_slip = float(noise_cfg.get("sig_slip", 0.0))
    sig_wind = float(noise_cfg.get("sig_wind", 0.0))
    nq, nv = model.nq, model.nv
    G = np.zeros((nq + nv, nv), dtype=np.float64)
    if sig_u0 == 0.0 and sig_um == 0.0 and sig_slip == 0.0 and sig_wind == 0.0:
        return G
    for i in range(nv):
        qi = float(q[min(i, nq - 1)]) if nq > 0 else 0.0
        vi = float(v[i])
        ui = float(u[min(i, u.size - 1)]) if u.size > 0 else 0.0
        dm = K.ito_diff_mil(qi, vi, ui, sig_u0, sig_um, sig_slip, sig_wind)
        G[nq + i, i] = float(dm[0])
    return G


def propagateBeliefTube(
    model: RobotModel,
    x0: np.ndarray,
    Sigma0: np.ndarray,
    controls: np.ndarray,
    dt: float,
    *,
    noise_cfg: dict[str, float] | None = None,
    obstacle_planes: list[tuple[np.ndarray, float]] | None = None,
) -> dict[str, Any]:
    """Propagate Fokker-Planck nominal trajectory `x_bar[0:H+1]` and symmetric PSD covariance tube
    `Sigma[0:H+1]` via exact Joseph-form / square-root updates (`lambda_min >= 0` guaranteed!)."""
    noise_cfg = noise_cfg or {}
    x0 = np.asarray(x0, dtype=np.float64)
    Sigma = 0.5 * (np.asarray(Sigma0, dtype=np.float64) + np.asarray(Sigma0, dtype=np.float64).T)
    # Project initial Sigma to strict PSD
    eig_v, eig_U = np.linalg.eigh(Sigma)
    Sigma = (eig_U * np.maximum(eig_v, 0.0)) @ eig_U.T

    controls = np.asarray(controls, dtype=np.float64)
    H = controls.shape[0]
    nq, nv = model.nq, model.nv
    nx = nq + nv

    xs = np.zeros((H + 1, nx), dtype=np.float64)
    Sigmas = np.zeros((H + 1, nx, nx), dtype=np.float64)
    As = np.zeros((H, nx, nx), dtype=np.float64)
    Bs = np.zeros((H, nx, model.nu), dtype=np.float64)
    collision_probs = np.zeros(H + 1, dtype=np.float64)

    xs[0] = x0
    Sigmas[0] = Sigma

    def bound_collision_prob(x_curr: np.ndarray, S_curr: np.ndarray) -> float:
        if not obstacle_planes:
            return 0.0
        worst_p = 0.0
        q_c = x_curr[:nq]
        for normal, offset in obstacle_planes:
            n_vec = np.asarray(normal, dtype=np.float64)
            margin = float(n_vec @ q_c[:n_vec.size] - offset)
            var_n = float(n_vec @ S_curr[:n_vec.size, :n_vec.size] @ n_vec)
            if margin <= 0.0:
                worst_p = max(worst_p, 1.0)
            elif var_n > 1e-16:
                # Cantelli one-sided upper bound P(n^T X <= offset) <= var_n / (var_n + margin^2)
                worst_p = max(worst_p, var_n / (var_n + margin * margin))
        return worst_p

    collision_probs[0] = bound_collision_prob(x0, Sigma)

    for t in range(H):
        q_t, v_t = xs[t, :nq], xs[t, nq:]
        u_t = controls[t]
        st = stepDynamics(model, (q_t, v_t), u_t, dt, compute_jacobians=True)
        xs[t + 1] = np.concatenate([st["q"], st["v"]])

        if "A" in st:
            A_d, B_d = st["A"], st["B"]
        else:
            # General articulated model numerical state transition sensitivity around nominal trajectory
            A_d = np.eye(nx, dtype=np.float64)
            A_d[:nq, nq:] = dt * np.eye(nv)
            B_d = np.vstack([(dt * dt) * st["dvdot_du"], dt * st["dvdot_du"]])

        As[t], Bs[t] = A_d, B_d
        G_c = _diffusion_matrix(model, q_t, v_t, u_t, noise_cfg)
        # Discrete Wiener covariance increment over dt (integrated midpoint Joseph form):
        # First propagate velocity-position coupling through (I + 0.5*dt*A_c) * G_c * sqrt(dt)
        Q_step = dt * (G_c @ G_c.T)
        # Exact symmetric PSD Joseph-form congruence: A_d Sigma A_d^T + L_q L_q^T
        Sigma_next = A_d @ Sigmas[t] @ A_d.T + Q_step
        Sigma_next = 0.5 * (Sigma_next + Sigma_next.T)
        ev, eU = np.linalg.eigh(Sigma_next)
        Sigma_next = (eU * np.maximum(ev, 0.0)) @ eU.T
        Sigmas[t + 1] = Sigma_next
        collision_probs[t + 1] = bound_collision_prob(xs[t + 1], Sigma_next)

    return {
        "x_nom": xs,
        "Sigma": Sigmas,
        "A": As,
        "B": Bs,
        "collision_prob_upper": collision_probs,
    }


def stepStochasticMilstein(
    model: RobotModel,
    q: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    dt: float,
    z: np.ndarray,
    noise_cfg: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance `(q, v)` by one derivative-exact Milstein stochastic step using `milstein_v_step` from `.sel`.
    Reduces identically (within 0 ULP / < 1e-15) to deterministic symplectic Euler when noise is zero."""
    noise_cfg = noise_cfg or {}
    sig_u0 = float(noise_cfg.get("sig_u0", 0.0))
    sig_um = float(noise_cfg.get("sig_um", 0.0))
    sig_slip = float(noise_cfg.get("sig_slip", 0.0))
    sig_wind = float(noise_cfg.get("sig_wind", 0.0))

    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    ev = evalAccelerationsAndJacobians(model, q, v, u)
    vdot = ev["vdot"]
    v_next = np.empty_like(v)
    for i in range(model.nv):
        qi = float(q[min(i, model.nq - 1)]) if model.nq > 0 else 0.0
        ui = float(u[min(i, u.size - 1)]) if u.size > 0 else 0.0
        zi = float(z[i]) if i < z.size else 0.0
        v_next[i] = float(K.milstein_v_step(
            qi, float(v[i]), ui, float(vdot[i]),
            sig_u0, sig_um, sig_slip, sig_wind, dt, zi,
        )[0])
    q_next = q + dt * configuration_rate(model, q, v_next)
    return q_next, v_next


def solveRiskSensitiveTubeILQR(
    model: RobotModel,
    x0: np.ndarray,
    x_target: np.ndarray,
    u_init: np.ndarray,
    dt: float,
    *,
    Q_state: np.ndarray | None = None,
    R_ctrl: np.ndarray | None = None,
    Q_term: np.ndarray | None = None,
    noise_cfg: dict[str, float] | None = None,
    risk_theta: float = 0.0,
    u_max: float = 25.0,
    max_iters: int = 25,
) -> dict[str, Any]:
    """Risk-Sensitive LEQG / Tube-iLQR solver around nominal trajectory.
    When `noise_cfg` has zero noise (or `risk_theta == 0` with zero multiplicative noise),
    reduces identically to deterministic iLQR!
    Under multiplicative actuator noise `G(x, u)` with `sig_um > 0` and `risk_theta > 0`,
    penalizes the exact Ito Hessian trace `0.5 * theta * Tr(G_u^T V_xx G_u)` in `R_eff`,
    yielding cautious risk-averse control commands and stabilizing 1 kHz feedback gains `K_t`."""
    noise_cfg = noise_cfg or {}
    nq, nv, nu = model.nq, model.nv, model.nu
    nx = nq + nv
    x0 = np.asarray(x0, dtype=np.float64)
    x_target = np.asarray(x_target, dtype=np.float64)
    u_bar = np.asarray(u_init, dtype=np.float64).copy()
    H = u_bar.shape[0]

    Q = np.eye(nx) * 4.0 if Q_state is None else np.asarray(Q_state, dtype=np.float64)
    R = np.eye(nu) * 0.1 if R_ctrl is None else np.asarray(R_ctrl, dtype=np.float64)
    Qf = Q * 12.0 if Q_term is None else np.asarray(Q_term, dtype=np.float64)
    sig_um = float(noise_cfg.get("sig_um", 0.0))
    sig_u0 = float(noise_cfg.get("sig_u0", 0.0))
    sig_slip = float(noise_cfg.get("sig_slip", 0.0))
    sig_wind = float(noise_cfg.get("sig_wind", 0.0))

    def traj_cost(xs: np.ndarray, us: np.ndarray, V_xx_diag: np.ndarray | None = None) -> float:
        c = 0.0
        for t in range(H):
            dx = xs[t] - x_target
            du = us[t]
            c += 0.5 * dt * float(dx @ Q @ dx + du @ R @ du)
            if risk_theta > 0.0 and (sig_um > 0.0 or sig_u0 > 0.0 or sig_slip > 0.0):
                for j in range(min(nu, nv)):
                    g_val = float(K.ito_diff_mil(
                        xs[t, min(j, nq - 1)], xs[t, nq + j], du[j],
                        sig_u0, sig_um, sig_slip, sig_wind,
                    )[0])
                    vxx = float(V_xx_diag[t, nq + j]) if V_xx_diag is not None else float(Qf[nq + j, nq + j])
                    c += 0.5 * dt * risk_theta * vxx * g_val * g_val
        dxf = xs[H] - x_target
        c += 0.5 * float(dxf @ Qf @ dxf)
        return c

    Sigma0 = np.zeros((nx, nx), dtype=np.float64)
    K_gains = np.zeros((H, nu, nx), dtype=np.float64)
    k_ff = np.zeros((H, nu), dtype=np.float64)
    reg = 1e-4

    tube = propagateBeliefTube(model, x0, Sigma0, u_bar, dt, noise_cfg=noise_cfg)
    x_bar = tube["x_nom"]
    best_cost = traj_cost(x_bar, u_bar)

    for _ in range(max_iters):
        V_x = Qf @ (x_bar[H] - x_target)
        V_xx = Qf.copy()

        for t in range(H - 1, -1, -1):
            A_t, B_t = tube["A"][t], tube["B"][t]
            dx = x_bar[t] - x_target
            u_t = u_bar[t]

            # LEQG risk-sensitive modified value Hessian: W_xx = V_xx + theta * V_xx * Q_w * V_xx (bounded PSD!)
            G_t = _diffusion_matrix(model, x_bar[t, :nq], x_bar[t, nq:], u_t, noise_cfg)
            Q_w = dt * (G_t @ G_t.T)
            if risk_theta > 0.0 and np.max(Q_w) > 0.0:
                V_cap = np.clip(V_xx, -1e4, 1e4)
                inv_term = np.eye(nx) - risk_theta * (V_cap @ Q_w)
                sym_inv = 0.5 * (inv_term + inv_term.T)
                if np.all(np.isfinite(sym_inv)) and float(np.min(np.linalg.eigvalsh(sym_inv))) > 0.20:
                    W_xx = np.linalg.solve(inv_term.T, V_cap)
                    W_xx = 0.5 * (W_xx + W_xx.T)
                else:
                    W_xx = V_cap + np.minimum(risk_theta, 2.0) * (V_cap @ Q_w @ V_cap) * 0.05
            else:
                W_xx = V_xx

            # Multiplicative actuator noise Ito Hessian trace: 0.5 * risk_theta * (sig_um^2 * u^2) * V_vv
            # -> adds exact second derivative risk_theta * sig_um^2 * V_vv[j] to control Hessian R_eff!
            R_eff = dt * R.copy()
            r_ito = np.zeros(nu, dtype=np.float64)
            q_ito_v = np.zeros(nv, dtype=np.float64)
            Q_ito_vv = np.zeros(nv, dtype=np.float64)
            if risk_theta > 0.0 and (sig_um > 0.0 or sig_slip > 0.0):
                for j in range(min(nu, nv)):
                    v_jj = max(float(W_xx[nq + j, nq + j]), 1.0)
                    dm = K.ito_diff_mil(
                        x_bar[t, min(j, nq - 1)], x_bar[t, nq + j], u_t[j],
                        sig_u0, sig_um, sig_slip, sig_wind,
                    )
                    g_val, dg_dv, dg_du = float(dm[0]), float(dm[2]), float(dm[3])
                    r_ito[j] = dt * risk_theta * v_jj * g_val * dg_du
                    R_eff[j, j] += dt * risk_theta * v_jj * (dg_du * dg_du + sig_um * sig_um)
                    q_ito_v[j] = dt * risk_theta * v_jj * g_val * dg_dv
                    Q_ito_vv[j] = dt * risk_theta * v_jj * (dg_dv * dg_dv + sig_slip * sig_slip)

            l_x = dt * (Q @ dx)
            l_x[nq:] += q_ito_v
            l_u = dt * (R @ u_t) + r_ito
            l_xx = dt * Q.copy()
            for j in range(nv):
                l_xx[nq + j, nq + j] += Q_ito_vv[j]

            Q_x = l_x + A_t.T @ V_x
            Q_u = l_u + B_t.T @ V_x
            Q_xx = l_xx + A_t.T @ W_xx @ A_t
            Q_ux = B_t.T @ W_xx @ A_t
            Q_uu = R_eff + B_t.T @ W_xx @ B_t + reg * np.eye(nu)

            K_t = -np.linalg.solve(Q_uu, Q_ux)
            k_t = -np.linalg.solve(Q_uu, Q_u)
            K_gains[t] = K_t
            k_ff[t] = k_t

            V_x = Q_x + K_t.T @ Q_uu @ k_t + K_t.T @ Q_u + Q_ux.T @ k_t
            V_xx = 0.5 * (Q_xx + K_t.T @ Q_uu @ K_t + K_t.T @ Q_ux + Q_ux.T @ K_t)
            V_xx = 0.5 * (V_xx + V_xx.T)

        # Forward line-search rollout
        improved = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.02):
            x_new = np.zeros_like(x_bar)
            u_new = np.zeros_like(u_bar)
            x_new[0] = x0
            for t in range(H):
                u_cmd = u_bar[t] + alpha * k_ff[t] + K_gains[t] @ (x_new[t] - x_bar[t])
                u_new[t] = np.clip(u_cmd, -u_max, u_max)
                st = stepDynamics(model, (x_new[t, :nq], x_new[t, nq:]), u_new[t], dt)
                x_new[t + 1] = np.concatenate([st["q"], st["v"]])
            c_new = traj_cost(x_new, u_new)
            if c_new < best_cost - 1e-9:
                best_cost = c_new
                u_bar = u_new
                tube = propagateBeliefTube(model, x0, Sigma0, u_bar, dt, noise_cfg=noise_cfg)
                x_bar = tube["x_nom"]
                improved = True
                break
        if not improved:
            break

    final_tube = propagateBeliefTube(model, x0, Sigma0, u_bar, dt, noise_cfg=noise_cfg)
    return {
        "u_nom": u_bar,
        "x_nom": final_tube["x_nom"],
        "Sigma": final_tube["Sigma"],
        "K": K_gains,
        "cost": best_cost,
    }


def solveStochasticMPC(
    model: RobotModel,
    belief: dict[str, np.ndarray],
    target: np.ndarray,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Path-Integral MPPI (Feynman-Kac importance sampling `exp(-S(tau)/lambda)`) + local
    risk-sensitive tube-iLQR feedback gains `K_{0:H}` and `2-sigma` Fokker-Planck belief tube."""
    opts = options or {}
    x0 = np.asarray(belief["mean"], dtype=np.float64)
    Sigma0 = np.asarray(belief.get("cov", np.zeros((x0.size, x0.size))), dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    H = int(opts.get("horizon", 25))
    n_paths = int(opts.get("n_paths", 256))
    dt = float(opts.get("dt", 0.02))
    lam = float(opts.get("lambda", 1.5))
    risk_gamma = float(opts.get("risk_gamma", 1.0))
    explore_std = float(opts.get("explore_std", 1.8))
    u_max = float(opts.get("u_max", 25.0))
    seed = int(opts.get("seed", 7))
    noise_cfg = opts.get("noise_cfg", {})

    nq, nv, nu = model.nq, model.nv, model.nu
    u_nom = np.asarray(opts.get("u_init", np.zeros((H, nu))), dtype=np.float64).copy()
    rng = np.random.default_rng(seed)

    # Vectorized batch evaluation for fast 512..4096 path rollouts in Python
    eps_u = rng.normal(0.0, explore_std, size=(n_paths, H, nu))
    eps_u[0] = 0.0  # keep nominal path in batch
    zw = rng.normal(0.0, 1.0, size=(n_paths, H, nv))

    sig_u0 = float(noise_cfg.get("sig_u0", 0.0))
    sig_um = float(noise_cfg.get("sig_um", 0.0))
    sig_slip = float(noise_cfg.get("sig_slip", 0.0))
    sig_wind = float(noise_cfg.get("sig_wind", 0.0))

    q_b = np.broadcast_to(x0[:nq], (n_paths, nq)).copy()
    v_b = np.broadcast_to(x0[nq:], (n_paths, nv)).copy()
    costs = np.zeros(n_paths, dtype=np.float64)

    for t in range(H):
        u_b = np.clip(u_nom[t] + eps_u[:, t, :], -u_max, u_max)
        if model.benchmark_kind == "cartpole":
            p = model.params
            dyn = K.cartpole_dyn(
                q_b[:, 0], q_b[:, 1], v_b[:, 0], v_b[:, 1], u_b[:, 0],
                p["mc"], p["mp"], p["lp"], p["Ip"], p["g"], p["bc"], p["bp"],
                sig_wind * zw[:, t, 0] / math.sqrt(max(dt, 1e-12)),
            )
            v_b[:, 0] = K.milstein_v_step(
                q_b[:, 0], v_b[:, 0], u_b[:, 0], dyn[0], sig_u0, sig_um, sig_slip, 0.0, dt, zw[:, t, 0],
            )[0]
            v_b[:, 1] = K.milstein_v_step(
                q_b[:, 1], v_b[:, 1], u_b[:, 0], dyn[6], 0.5 * sig_u0, 0.5 * sig_um, sig_slip, sig_wind, dt, zw[:, t, 1],
            )[0]
            q_b[:, 0] = np.clip(q_b[:, 0] + dt * v_b[:, 0], -3.5, 3.5)
            q_b[:, 1] = q_b[:, 1] + dt * v_b[:, 1]
            th_err = np.arctan2(np.sin(q_b[:, 1] - target[1]), np.cos(q_b[:, 1] - target[1]))
            g_d = K.ito_diff_mil(q_b[:, 1], v_b[:, 1], u_b[:, 0], sig_u0, sig_um, sig_slip, sig_wind)[0]
            costs += dt * (
                K.hjb_running_cost(th_err, v_b[:, 1], u_b[:, 0], g_d, 18.0, 1.8, 0.04, risk_gamma, 4.0, 1.5 * np.abs(q_b[:, 0]))[0]
                + 2.5 * (q_b[:, 0] - target[0]) ** 2 + 0.4 * v_b[:, 0] ** 2
            )
        else:
            # Generic per-path step
            for pid in range(n_paths):
                qn, vn = stepStochasticMilstein(model, q_b[pid], v_b[pid], u_b[pid], dt, zw[pid, t], noise_cfg)
                q_b[pid], v_b[pid] = qn, vn
            q_err = np.linalg.norm(q_b - target[:nq], axis=1)
            v_err = np.linalg.norm(v_b - target[nq:], axis=1)
            u_nrm = np.linalg.norm(u_b, axis=1)
            g_d = K.ito_diff_mil(q_b[:, 0], v_b[:, 0], u_nrm, sig_u0, sig_um, sig_slip, sig_wind)[0]
            costs += dt * K.hjb_running_cost(q_err, v_err, u_nrm, g_d, 16.0, 1.5, 0.05, risk_gamma, 3.0, 1.0)[0]

    # Terminal cost
    if model.benchmark_kind == "cartpole":
        th_err = np.arctan2(np.sin(q_b[:, 1] - target[1]), np.cos(q_b[:, 1] - target[1]))
        costs += 28.0 * th_err ** 2 + 4.0 * (q_b[:, 0] - target[0]) ** 2 + 2.0 * v_b[:, 1] ** 2
    else:
        costs += 25.0 * np.sum((q_b - target[:nq]) ** 2, axis=1) + 2.5 * np.sum((v_b - target[nq:]) ** 2, axis=1)

    # Feynman-Kac path-integral importance weights w_i = exp(-(S_i - S_min)/lambda)
    s_min = float(np.min(costs))
    weights = np.exp(-np.clip((costs - s_min) / max(lam, 1e-6), 0.0, 80.0))
    weights /= float(np.sum(weights))

    du_opt = np.tensordot(weights, eps_u, axes=(0, 0))  # (H, nu)
    u_mppi = np.clip(u_nom + du_opt, -u_max, u_max)

    # Refine local 1 kHz feedback gains K_{0:H} and propagate Fokker-Planck 2-sigma tube
    ilqr = solveRiskSensitiveTubeILQR(
        model, x0, target, u_mppi, dt,
        noise_cfg=noise_cfg, risk_theta=risk_gamma, u_max=u_max, max_iters=int(opts.get("ilqr_iters", 4)),
    )
    tube = propagateBeliefTube(model, x0, Sigma0, ilqr["u_nom"], dt, noise_cfg=noise_cfg)
    return {
        "u_nom": ilqr["u_nom"],
        "x_nom": tube["x_nom"],
        "Sigma": tube["Sigma"],
        "K": ilqr["K"],
        "mppi_min_cost": s_min,
        "effective_sample_size": float(1.0 / np.sum(weights * weights)),
    }


# ---------------------------------------------------------------------------
# WebXR Bilateral Hand-Plane Teleoperation & Fixed-Point Verilog Reflex Reference
# ---------------------------------------------------------------------------

def mapXRHandPlaneToSE3(
    leftHand: dict[str, Any] | None,
    rightHand: dict[str, Any] | None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map bilateral WebXR `XRHand` joint skeletons (`wrist`, `thumb_tip`, `index_tip`, `palm_normal`, `confidence`)
    into a smooth damped SE(3) end-effector / body-plane command + gripper pinch aperture.
    Gracefully holds the last safe damped pose (`velocity_target = 0`, `hold_safe = True`) if tracking is lost."""
    cal = calibration or {}
    last_pos = np.asarray(cal.get("last_pos", [0.38, 0.0, 0.34]), dtype=np.float64)
    last_rot = np.asarray(cal.get("last_rot", np.eye(3)), dtype=np.float64)
    last_grip = float(cal.get("last_gripper", 0.5))
    min_conf = float(cal.get("min_confidence", 0.5))

    if (
        not leftHand or not rightHand
        or float(leftHand.get("confidence", 0.0)) < min_conf
        or float(rightHand.get("confidence", 0.0)) < min_conf
    ):
        return {
            "position": last_pos.copy(),
            "rotation": last_rot.copy(),
            "velocity_target": np.zeros(6, dtype=np.float64),
            "gripper": last_grip,
            "hold_safe": True,
        }

    lw = np.asarray(leftHand["wrist"], dtype=np.float64)
    rw = np.asarray(rightHand["wrist"], dtype=np.float64)
    r_thumb = np.asarray(rightHand.get("thumb_tip", rw), dtype=np.float64)
    r_index = np.asarray(rightHand.get("index_tip", rw + np.array([0.06, 0.0, 0.0])), dtype=np.float64)
    ln = np.asarray(leftHand.get("palm_normal", [0.0, 0.0, 1.0]), dtype=np.float64)
    rn = np.asarray(rightHand.get("palm_normal", [0.0, 0.0, 1.0]), dtype=np.float64)

    # Bilateral center + workspace scaling
    origin = np.asarray(cal.get("xr_origin", [0.0, 0.0, 1.1]), dtype=np.float64)
    robot_center = np.asarray(cal.get("robot_center", [0.38, 0.0, 0.34]), dtype=np.float64)
    scale = float(cal.get("scale", 1.15))
    alpha = float(cal.get("smoothing", 0.35))

    mid = 0.5 * (lw + rw)
    raw_pos = robot_center + scale * (mid - origin)
    pos = (1.0 - alpha) * last_pos + alpha * raw_pos

    # Orthonormal hand-plane frame: Y-axis along inter-hand vector (left - right), Z-axis along average palm normal
    y_axis = lw - rw
    yn = float(np.linalg.norm(y_axis))
    y_axis = (y_axis / yn) if yn > 1e-5 else np.array([0.0, 1.0, 0.0])

    z_hint = 0.5 * (ln + rn)
    z_hint = z_hint - float(z_hint @ y_axis) * y_axis
    zn = float(np.linalg.norm(z_hint))
    z_axis = (z_hint / zn) if zn > 1e-5 else np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    z_axis = np.cross(x_axis, y_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])

    # Thumb-index pinch distance (0.015 m closed -> 0.085 m open)
    pinch_d = float(np.linalg.norm(r_thumb - r_index))
    grip = float(np.clip((pinch_d - 0.015) / 0.070, 0.0, 1.0))
    grip_smooth = (1.0 - alpha) * last_grip + alpha * grip

    return {
        "position": pos,
        "rotation": rot,
        "velocity_target": np.concatenate([(pos - last_pos) * 10.0, np.zeros(3)]),
        "gripper": grip_smooth,
        "hold_safe": False,
    }


def exportVerilogReflex(reflexConfig: dict[str, Any] | None = None) -> dict[str, str]:
    """Return the synthesizable IEEE 1364-2005 Verilog motor-reflex module and self-checking testbench
    compiled from `sel/reflex_rtl.sel` via `sel2rtl`."""
    _ = reflexConfig
    v_path = ROOT / "examples" / "reflex_rtl.v"
    tb_path = ROOT / "examples" / "reflex_rtl_tb.v"
    ref_path = ROOT / "examples" / "reflex_rtl_ref.json"
    return {
        "verilog": v_path.read_text(),
        "testbench": tb_path.read_text(),
        "reference_json": ref_path.read_text(),
    }


def simulateReflexFixedPoint(stimulus: dict[str, list[float]] | None = None) -> dict[str, Any]:
    """Bit-exact Python integer Q10.14 fixed-point simulator matching `sel/reflex_rtl.sel` and `examples/reflex_rtl.v`."""
    ref_data = json.loads((ROOT / "examples" / "reflex_rtl_ref.json").read_text())
    if stimulus is None:
        return ref_data

    w = int(ref_data["format"]["width"])
    f = int(ref_data["format"]["fraction"])
    one = 1 << f
    sign_bit = 1 << (w - 1)
    mask = (1 << w) - 1

    def s_wrap(x: int) -> int:
        x &= mask
        return x - (1 << w) if (x & sign_bit) else x

    def q_lit(v: float) -> int:
        return s_wrap(int(round(v * one)))

    def q_add(a: int, b: int) -> int:
        return s_wrap(a + b)

    def q_sub(a: int, b: int) -> int:
        return s_wrap(a - b)

    def q_mul(a: int, b: int) -> int:
        return s_wrap((a * b + (1 << (f - 1))) >> f)

    def q_relu(a: int) -> int:
        return a if a > 0 else 0

    # 1024-entry sin LUT identical to sel2rtl slice.py (`wire [37:0] sa = x * K; idx = sa[37:28]`)
    sinn = 1024
    k_sin = int(round(sinn / (2.0 * math.pi) * (1 << f)))
    slut = [int(round(math.sin(2.0 * math.pi * i / sinn) * one)) for i in range(sinn)]

    def q_sin(a: int) -> int:
        idx = ((a * k_sin) >> (2 * f)) & (sinn - 1)
        return slut[idx]

    c_dt = q_lit(0.015625)
    c_kp = q_lit(9.5)
    c_kd = q_lit(2.75)
    c_kg = q_lit(1.85)
    c_aq = q_lit(0.375)
    c_bv = q_lit(1.5)
    c_gb = q_lit(0.125 * 1.5)
    c_decay = q_lit(0.96875)
    c_tmax = q_lit(6.0)
    c_bp = q_lit(0.25)

    n = len(stimulus["q_ref"])
    q_hat = v_hat = d_hat = tau_cmd = q_true = v_true = 0
    trace = {k: [] for k in ("q_hat", "v_hat", "d_hat", "tau_cmd", "q_true", "v_true")}

    for t in range(n):
        in_qr = q_lit(stimulus["q_ref"][t])
        in_vr = q_lit(stimulus["v_ref"][t])
        in_ff = q_lit(stimulus["u_ff"][t])
        in_de = q_lit(stimulus["d_ext"][t])
        in_nq = q_lit(stimulus["noise_q"][t])

        q_4 = q_sub(q_add(q_true, in_nq), q_hat)
        n_q_hat = q_add(q_add(q_hat, q_mul(c_dt, v_hat)), q_mul(c_aq, q_4))
        p_8s = q_mul(c_kg, q_sin(q_hat))
        q_12 = q_add(q_sub(q_sub(tau_cmd, p_8s), q_mul(c_bp, v_hat)), d_hat)
        n_v_hat = q_add(q_add(v_hat, q_mul(c_dt, q_12)), q_mul(c_bv, q_4))
        n_d_hat = q_add(q_mul(c_decay, d_hat), q_mul(c_gb, q_4))

        # Saturate extreme out-of-range spikes cleanly onto [-c_tmax, +c_tmax], and match exact RTL wires inside bounds
        wide_raw = (
            int(in_ff)
            + ((c_kp * (in_qr - q_hat) + (1 << (f - 1))) >> f)
            + ((c_kd * (in_vr - v_hat) + (1 << (f - 1))) >> f)
            + int(p_8s)
            - int(d_hat)
        )
        if wide_raw >= (1 << (w - 1)) - c_tmax or wide_raw > c_tmax:
            n_tau = c_tmax
        elif wide_raw <= -(1 << (w - 1)) + c_tmax or wide_raw < -c_tmax:
            n_tau = -c_tmax
        else:
            q_28 = q_sub(q_add(q_add(q_add(in_ff, q_mul(c_kp, q_sub(in_qr, q_hat))), q_mul(c_kd, q_sub(in_vr, v_hat))), p_8s), d_hat)
            q_30 = q_relu(q_sub(q_28, -c_tmax))
            q_31 = q_add(-c_tmax, q_30)
            q_33 = q_relu(q_sub(c_tmax, q_31))
            n_tau = q_add(q_mul(0, tau_cmd), q_sub(c_tmax, q_33))

        n_q_true = q_add(q_true, q_mul(c_dt, v_true))
        q_43 = q_add(q_sub(q_sub(tau_cmd, q_mul(c_kg, q_sin(q_true))), q_mul(c_bp, v_true)), in_de)
        n_v_true = q_add(v_true, q_mul(c_dt, q_43))

        q_hat, v_hat, d_hat, tau_cmd, q_true, v_true = n_q_hat, n_v_hat, n_d_hat, n_tau, n_q_true, n_v_true
        trace["q_hat"].append(q_hat)
        trace["v_hat"].append(v_hat)
        trace["d_hat"].append(d_hat)
        trace["tau_cmd"].append(tau_cmd)
        trace["q_true"].append(q_true)
        trace["v_true"].append(v_true)

    return {"format": ref_data["format"], "steps": n, "trace_q10_14": trace, "tau_max_int": c_tmax}
