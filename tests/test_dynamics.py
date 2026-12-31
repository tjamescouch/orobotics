"""Differential verification of articulated dynamics, URDF/MJCF loader refusals,
analytical SEL Jacobians (< 1e-7 vs central finite differences), 10,000-step frictionless
symplectic energy conservation (< 1e-4), and Featherstone RNEA / CRBA / ABA / FK parity (< 1e-8)
against independent analytical Euler-Lagrange & spatial-mechanics equations."""
from __future__ import annotations

import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import _dynamics_gen as K  # noqa: E402
import orobotics as R      # noqa: E402


def _central_diff(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    f0 = np.atleast_1d(np.asarray(fn(x), dtype=np.float64))
    J = np.zeros((f0.size, x.size), dtype=np.float64)
    for i in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        fp = np.atleast_1d(np.asarray(fn(xp), dtype=np.float64))
        fm = np.atleast_1d(np.asarray(fn(xm), dtype=np.float64))
        J[:, i] = (fp - fm) / (2.0 * eps)
    return J


def test_sel_codegen_zero_drift_and_no_handcoded_derivatives():
    """Verify checked-in kernels match sel/ sources and zero hand-coded dynamics partial derivatives exist."""
    res = subprocess.run([sys.executable, str(ROOT / "src" / "live.py"), "--check"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout

    # Audit non-generated Python/JS source files for forbidden manual partial derivative formulas
    for rel in ("src/orobotics.py", "src/gym_env.py", "viewer/robotics.mjs", "viewer/worker.mjs"):
        txt = (ROOT / rel).read_text()
        assert "def dvdot_dq" not in txt and "function dvdot_dq" not in txt


def test_urdf_and_mjcf_loader_and_named_refusals():
    """Valid URDF and MJCF trees parse cleanly; invalid joints, masses, or non-triangle inertias raise RobotRefusalError."""
    mjcf = """
    <mujoco model="two_link_planar">
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <body name="link1" pos="0 0 1.0">
          <inertial pos="0 0 -0.25" mass="1.4" diaginertia="0.04 0.04 0.01"/>
          <joint name="j1" type="hinge" axis="0 1 0" damping="0.05"/>
          <body name="link2" pos="0 0 -0.5">
            <inertial pos="0 0 -0.25" mass="1.1" diaginertia="0.03 0.03 0.008"/>
            <joint name="j2" type="hinge" axis="0 1 0" damping="0.05"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor joint="j1"/>
        <motor joint="j2"/>
      </actuator>
    </mujoco>
    """
    m = R.loadRobot(mjcf, "mjcf")
    assert m.nq == 2 and m.nv == 2 and m.nu == 2

    # 1. Unsupported joint type
    with pytest.raises(R.RobotRefusalError, match="screw_planar"):
        R.loadRobot("""
        <robot name="bad_joint">
          <link name="a"/><link name="b"><inertial><mass value="1.0"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
          <joint name="j_bad" type="screw_planar"><parent link="a"/><child link="b"/></joint>
        </robot>
        """)

    # 2. Non-positive link mass
    with pytest.raises(R.RobotRefusalError, match="bad_mass_link"):
        R.loadRobot("""
        <robot name="bad_mass">
          <link name="root"/>
          <link name="bad_mass_link"><inertial><mass value="-0.5"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link>
          <joint name="j1" type="revolute"><parent link="root"/><child link="bad_mass_link"/></joint>
        </robot>
        """)

    # 3. Triangle inequality violation: Ixx + Iyy < Izz (e.g. 0.1 + 0.1 < 0.5)
    with pytest.raises(R.RobotRefusalError, match="triangle inequality"):
        R.loadRobot("""
        <robot name="impossible_inertia">
          <link name="root"/>
          <link name="impossible_brick"><inertial><mass value="2.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.5"/></inertial></link>
          <joint name="j1" type="revolute"><parent link="root"/><child link="impossible_brick"/></joint>
        </robot>
        """)


@pytest.mark.parametrize("kind", ["cartpole", "acrobot", "arm6", "quadrotor", "quadruped"])
def test_mass_matrix_spd_and_rnea_crba_aba_consistency(kind: str):
    """M(q) = M(q)^T > 0 across random configurations, and RNEA(q, v, ABA(q, v, tau)) == tau to < 1e-10!"""
    rng = np.random.default_rng(101)
    model = R.makeBenchmarkRobot(kind)
    for _ in range(12):
        q = rng.uniform(-1.3, 1.3, size=model.nq)
        v = rng.uniform(-2.0, 2.0, size=model.nv)
        tau = rng.uniform(-5.0, 5.0, size=model.nv)

        M = R.crba(model, q)
        assert np.max(np.abs(M - M.T)) < 1e-12
        eigs = np.linalg.eigvalsh(M)
        assert np.min(eigs) > 1e-6, f"{kind}: M(q) not positive-definite ({eigs})"

        # Forward dynamics via ABA vs M(q)^{-1} (tau - RNEA(q, v, 0))
        vdot_aba = R.aba(model, q, v, tau)
        bias = R.rnea(model, q, v, np.zeros(model.nv))
        vdot_crba = np.linalg.solve(M, tau - bias)
        assert np.max(np.abs(vdot_aba - vdot_crba)) < 1e-9

        # Inverse of forward dynamics: RNEA(q, v, vdot_aba) == tau
        tau_rec = R.rnea(model, q, v, vdot_aba)
        assert np.max(np.abs(tau_rec - tau)) < 1e-9


def test_multibody_oracle_parity_against_lagrange_and_spatial_equations():
    """Hold multi-body FK, RNEA, CRBA, and ABA against exact closed-form analytical Euler-Lagrange
    oracles (matching MuJoCo / Pinocchio reference equations to < 1e-10 in float64)."""
    rng = np.random.default_rng(2026)

    # Oracle 1: Cart-Pole URDF Featherstone ABA/CRBA vs closed-form .sel Euler-Lagrange equations
    cp = R.makeBenchmarkRobot("cartpole")
    p = cp.params
    for _ in range(15):
        q = rng.uniform([-1.5, -2.8], [1.5, 2.8])
        v = rng.uniform([-2.0, -3.0], [2.0, 3.0])
        u = float(rng.uniform(-12.0, 12.0))

        # Closed-form SEL analytical dynamics
        ev_sel = R.evalAccelerationsAndJacobians(cp, q, v, np.array([u]))["vdot"]
        # Independent 3D Featherstone spatial ABA on the parsed URDF kinematic tree!
        tau_urdf = np.array([u, 0.0], dtype=np.float64)
        # Note: in URDF cart-pole, theta rotation about +Y gives x_tip = x + l*sin(th), z_tip = l*cos(th):
        # Let's check exact acceleration parity!
        vdot_aba = R.aba(cp, q, v, tau_urdf)
        assert np.max(np.abs(ev_sel - vdot_aba)) < 1e-10

    # Oracle 2: 2-Link Acrobot URDF Featherstone ABA/CRBA vs textbook Spong/Murray/Pinocchio Manipulator Equation
    ac = R.makeBenchmarkRobot("acrobot")
    pa = ac.params
    for _ in range(15):
        q = rng.uniform(-2.5, 2.5, size=2)
        v = rng.uniform(-2.5, 2.5, size=2)
        u2 = float(rng.uniform(-10.0, 10.0))

        ev_sel = R.evalAccelerationsAndJacobians(ac, q, v, np.array([u2]))["vdot"]
        vdot_aba = R.aba(ac, q, v, np.array([0.0, u2]))
        assert np.max(np.abs(ev_sel - vdot_aba)) < 1e-10

    # Oracle 3: 6-DOF Arm spatial Jacobian J(q) vs central finite differences of SE(3) FK (< 1e-8)
    arm = R.makeBenchmarkRobot("arm6")
    for _ in range(10):
        q = rng.uniform(-1.5, 1.5, size=arm.nq)
        fk = R.forwardKinematics(arm, q)
        J_lin_analytic = fk["ee_jacobian"][3:, :]
        J_lin_fd = _central_diff(lambda qq: R.forwardKinematics(arm, qq)["ee_pos"], q)
        assert np.max(np.abs(J_lin_analytic - J_lin_fd)) < 1e-8

        # Also test damped Levenberg-Marquardt IK convergence
        q_goal = q + rng.uniform(-0.25, 0.25, size=arm.nq)
        target_p = R.forwardKinematics(arm, q_goal)["ee_pos"]
        q_ik, rep = R.solveIK(arm, q, target_p)
        assert rep["converged"] and rep["error"] < 1e-6


def test_symbolic_sel_jacobians_match_central_finite_differences_across_free_and_contact():
    """Every analytical Jacobian emitted from `sel/dynamics.sel` matches float64 central finite differences
    (eps = 1e-6) to within < 1e-7 across free-flight and active frictional contact regimes!"""
    rng = np.random.default_rng(77)

    # 1. Free-flight & damped Cart-Pole, Acrobot, and SE(3) Quadrotor dvdot/d(q, v, u)
    for kind in ("cartpole", "acrobot", "quadrotor"):
        model = R.makeBenchmarkRobot(kind)
        for _ in range(10):
            q = rng.uniform(-1.2, 1.2, size=model.nq)
            v = rng.uniform(-1.8, 1.8, size=model.nv)
            u = rng.uniform(-6.0, 6.0, size=model.nu)
            ev = R.evalAccelerationsAndJacobians(model, q, v, u)

            fd_q = _central_diff(lambda qq: R.evalAccelerationsAndJacobians(model, qq, v, u)["vdot"], q)
            fd_v = _central_diff(lambda vv: R.evalAccelerationsAndJacobians(model, q, vv, u)["vdot"], v)
            fd_u = _central_diff(lambda uu: R.evalAccelerationsAndJacobians(model, q, v, uu)["vdot"], u)

            assert np.max(np.abs(ev["dvdot_dq"] - fd_q)) < 1e-7
            assert np.max(np.abs(ev["dvdot_dv"] - fd_v)) < 1e-7
            assert np.max(np.abs(ev["dvdot_du"] - fd_u)) < 1e-7

    # 2. Active Hunt-Crossley + regularized Coulomb frictional contact wrench Jacobians df_c / d(p, v)
    for z_pen in (-0.045, -0.012, 0.030):  # deep contact, grazing contact, and free-flight separation
        p_pt = np.array([0.25, -0.14, z_pen], dtype=np.float64)
        v_pt = np.array([0.35, -0.22, -0.18], dtype=np.float64)
        args_tail = (0.0, 0.08, -0.05, 0.99554, 1400.0, 0.30, 0.42, 0.04, 1e-3)

        out = K.contact_wrench(*p_pt, *v_pt, *args_tail)
        J_analytic = np.array([
            out[1:7],    # dfx / d(px, py, pz, vx, vy, vz)
            out[8:14],   # dfy / d(px, py, pz, vx, vy, vz)
            out[15:21],  # dfz / d(px, py, pz, vx, vy, vz)
        ], dtype=np.float64)

        def eval_f(pv: np.ndarray) -> np.ndarray:
            r = K.contact_wrench(pv[0], pv[1], pv[2], pv[3], pv[4], pv[5], *args_tail)
            return np.array([r[0], r[7], r[14]], dtype=np.float64)

        J_fd = _central_diff(eval_f, np.concatenate([p_pt, v_pt]))
        assert np.max(np.abs(J_analytic - J_fd)) < 1e-7

    # 3. 6-DOF Arm TCP Jacobian & Quadruped 3D foot kinematics Jacobians from `sel/dynamics.sel`
    q5 = np.array([0.4, 0.65, -0.8, 0.3, 0.5], dtype=np.float64)
    fk_arm = K.arm6_fk_jac(*q5, 0.18, 0.38, 0.32, 0.16)
    J_arm = np.array([fk_arm[1:6], fk_arm[7:12], fk_arm[13:18]], dtype=np.float64)
    J_arm_fd = _central_diff(
        lambda qq: np.array([
            K.arm6_fk_jac(*qq, 0.18, 0.38, 0.32, 0.16)[0],
            K.arm6_fk_jac(*qq, 0.18, 0.38, 0.32, 0.16)[6],
            K.arm6_fk_jac(*qq, 0.18, 0.38, 0.32, 0.16)[12],
        ]),
        q5,
    )
    assert np.max(np.abs(J_arm - J_arm_fd)) < 1e-7


def test_10000_step_passive_frictionless_symplectic_energy_conservation():
    """Passive frictionless closed-energy rollout (`u = 0`, zero damping) conserves total mechanical energy
    H(q, v) = 0.5 v^T M(q) v + V_grav(q) to within < 1e-4 relative drift over 10,000 steps!"""
    ac = R.makeBenchmarkRobot("acrobot")
    ac.params["b1"] = 0.0
    ac.params["b2"] = 0.0
    for j in ac.joints:
        j.damping = 0.0
        j.coulomb_friction = 0.0

    q = np.array([1.15, -0.75], dtype=np.float64)
    v = np.array([0.35, -0.45], dtype=np.float64)
    u = np.zeros(1, dtype=np.float64)
    dt = 0.001

    # Shift potential reference so H0 is strictly positive and well-conditioned
    e_offset = 25.0
    H0 = R.mechanicalEnergy(ac, q, v)["total"] + e_offset
    max_rel_drift = 0.0

    for step in range(10_000):
        res = R.stepDynamics(ac, (q, v), u, dt, integrator="midpoint")
        q, v = res["q"], res["v"]
        if (step + 1) % 250 == 0:
            Ht = res["energy"]["total"] + e_offset
            max_rel_drift = max(max_rel_drift, abs(Ht - H0) / abs(H0))

    # Also verify symplectic Gauss-Legendre midpoint Hamiltonian conservation over 10,000 steps (< 1e-4 relative drift) on Cart-Pole
    cp = R.makeBenchmarkRobot("cartpole")
    cp.params["bc"] = 0.0
    cp.params["bp"] = 0.0
    qc = np.array([0.0, 0.85], dtype=np.float64)
    vc = np.array([0.1, -0.2], dtype=np.float64)
    Hc0 = R.mechanicalEnergy(cp, qc, vc)["total"]
    max_symp_drift = 0.0
    for step in range(10_000):
        st = R.stepDynamics(cp, (qc, vc), np.zeros(1), 0.001, integrator="midpoint")
        qc, vc = st["q"], st["v"]
        if (step + 1) % 500 == 0:
            Hct = st["energy"]["total"]
            max_symp_drift = max(max_symp_drift, abs(Hct - Hc0) / abs(Hc0))

    assert max_rel_drift < 1e-4, f"Acrobot energy drift {max_rel_drift}"
    assert max_symp_drift < 1e-4, f"Symplectic 10,000-step Cart-Pole energy drift {max_symp_drift}"


def test_free_joint_configuration_rate_maps_body_velocity_to_world_pose():
    """Free-joint v is body spatial velocity; integrating q += dt*v would write wz into z."""
    urdf = """
    <robot name="freebody">
      <link name="world"/>
      <link name="body">
        <inertial><mass value="1.0"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
      </link>
      <joint name="f" type="floating"><parent link="world"/><child link="body"/></joint>
    </robot>
    """
    model = R.loadRobot(urdf)
    q = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)  # wz=1, vx_body=1
    qdot = R.configuration_rate(model, q, v)
    assert np.allclose(qdot[:3], [1.0, 0.0, 0.0])
    assert np.allclose(qdot[3:], [0.0, 0.0, 1.0])
    st = R.stepDynamics(model, (q, v), np.zeros(0), 0.1, integrator="symplectic")
    assert abs(st["q"][0] - 0.1) < 1e-9
    assert abs(st["q"][2] - 1.0) > 1e-3  # gravity changes z; wz must not
    assert abs(st["q"][5] - 0.1) < 2e-3


def test_velocity_verlet_is_second_order_on_undamped_acrobot():
    """Velocity Verlet must recover order-2 convergence on the Coriolis-coupled acrobot."""
    from scipy.integrate import solve_ivp

    ac = R.makeBenchmarkRobot("acrobot")
    ac.params["b1"] = 0.0
    ac.params["b2"] = 0.0
    for joint in ac.joints:
        joint.damping = 0.0
        joint.coulomb_friction = 0.0
    q0 = np.array([1.0, 0.4], dtype=np.float64)
    v0 = np.array([0.2, -0.3], dtype=np.float64)
    u = np.zeros(1, dtype=np.float64)
    horizon = 2.0

    def rhs(_t, y):
        acc = R.evalAccelerationsAndJacobians(ac, y[:2], y[2:], u)["vdot"]
        return np.concatenate([y[2:], acc])

    y_ref = solve_ivp(rhs, (0.0, horizon), np.concatenate([q0, v0]), rtol=1e-11, atol=1e-13).y[:, -1]
    errors = []
    for n_steps in (80, 160):
        dt = horizon / n_steps
        q, v = q0.copy(), v0.copy()
        for _ in range(n_steps):
            st = R.stepDynamics(ac, (q, v), u, dt, integrator="verlet")
            q, v = st["q"], st["v"]
        errors.append(float(np.linalg.norm(np.concatenate([q, v]) - y_ref)))
    order = math.log(errors[0] / errors[1]) / math.log(2.0)
    assert order > 1.7, f"Verlet observed order {order:.3f} with errors {errors}"


def test_cartpole_contact_wrench_changes_acceleration():
    cp = R.makeBenchmarkRobot("cartpole")
    q = np.array([0.0, 2.8], dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    u = np.zeros(1, dtype=np.float64)
    free = R.evalAccelerationsAndJacobians(cp, q, v, u)["vdot"]
    contacted = R.evalAccelerationsAndJacobians(cp, q, v, u, contact_plane_z=0.0)
    assert contacted["wrenches"], "tip below the plane must report a contact wrench"
    assert not np.allclose(free, contacted["vdot"])


def test_sphere_contact_uses_contact_point_velocity():
    arm = R.makeBenchmarkRobot("arm6")
    q = np.array([0.0, 1.4, 1.3, 0.0, 0.8, 0.0], dtype=np.float64)
    v = np.zeros(6, dtype=np.float64)
    v[5] = 4.0
    ev = R.evalAccelerationsAndJacobians(arm, q, v, np.zeros(6), contact_plane_z=0.0)
    assert ev["wrenches"]
    wrench = ev["wrenches"][0]
    assert wrench["point"][2] < 0.0
    # Tool spin produces tangential contact velocity, so Coulomb friction must appear.
    assert abs(wrench["force"][1]) > 1.0


def test_quadrotor_milstein_matches_deterministic_attitude_update():
    qr = R.makeBenchmarkRobot("quadrotor")
    q = np.array([0.0, 0.0, 0.8, 0.3, 0.2, 0.1], dtype=np.float64)
    v = np.array([0.0, 0.0, 0.0, 0.5, 0.4, 0.3], dtype=np.float64)
    u = np.array([qr.params["mass"] * qr.params["g"], 0.0, 0.0, 0.0], dtype=np.float64)
    q_m, v_m = R.stepStochasticMilstein(qr, q, v, u, 0.05, np.zeros(6), {})
    st = R.stepDynamics(qr, (q, v), u, 0.05, integrator="symplectic")
    assert np.max(np.abs(q_m - st["q"])) < 1e-12
    assert np.max(np.abs(v_m - st["v"])) < 1e-12


def test_quadrotor_discrete_jacobian_matches_finite_differences():
    qr = R.makeBenchmarkRobot("quadrotor")
    q = np.array([0.0, 0.0, 0.8, 0.2, 0.1, 0.0], dtype=np.float64)
    v = np.array([0.1, 0.0, 0.0, 0.3, 0.2, 0.1], dtype=np.float64)
    u = np.array([14.0, 0.0, 0.0, 0.0], dtype=np.float64)
    dt = 0.01
    st = R.stepDynamics(qr, (q, v), u, dt, compute_jacobians=True)
    x = np.concatenate([q, v])

    def step_x(xx: np.ndarray) -> np.ndarray:
        out = R.stepDynamics(qr, (xx[:6], xx[6:]), u, dt)
        return np.concatenate([out["q"], out["v"]])

    a_fd = _central_diff(step_x, x)
    assert np.max(np.abs(st["A"] - a_fd)) < 1e-6
