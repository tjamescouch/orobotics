"""Differential verification of Ito stochastic calculus, nested 2nd-order Ito generator Hessians,
zero-noise deterministic reduction (< 1e-11), positive-semidefinite Joseph-form covariance tubes,
16,384-path Milstein Monte Carlo vs analytical Fokker-Planck / Lyapunov ODE (< 2e-2), and
risk-sensitive Ito control beating certainty-equivalent deterministic MPC under multiplicative noise."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import _dynamics_gen as K  # noqa: E402
import orobotics as R      # noqa: E402


def _central_diff(fn, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    f0 = np.atleast_1d(np.asarray(fn(x), dtype=np.float64))
    J = np.zeros((f0.size, x.size), dtype=np.float64)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        J[:, i] = (np.atleast_1d(fn(xp)) - np.atleast_1d(fn(xm))) / (2.0 * eps)
    return J


def test_nested_ito_generator_hessian_trace_and_milstein_derivatives_match_finite_differences():
    """Verify nested 2nd-order `.sel` symbolic Ito Hessian trace Tr(G^T V_xx G) and Milstein 0.5*G*dG/dv
    against float64 central finite differences (< 1e-7)."""
    q, v = 0.62, -0.84
    q_des, v_des = 0.10, 0.05
    p_qq, p_qv, p_vv = 12.5, 2.4, 3.8
    w_cos, w_bar = 4.2, 1.7
    fq, fv = -0.84, -3.15
    gq, gv = 0.18, 0.46

    res = K.ito_generator(q, v, q_des, v_des, p_qq, p_qv, p_vv, w_cos, w_bar, fq, fv, gq, gv)
    # value_fn_2d: V(0), V_q(1), V_v(2), V_qq(3), V_qv(4), V_vv(5)
    # ito_hess_trace_2d: Tr(6), dTr_dq(7), dTr_dv(8), dTr_dgq(9), dTr_dgv(10)
    # ito_generator_2d: L_V(11), dLV_dq(12), dLV_dv(13)

    def V_scalar(qv: np.ndarray) -> float:
        return float(K.ito_generator(qv[0], qv[1], q_des, v_des, p_qq, p_qv, p_vv, w_cos, w_bar, fq, fv, gq, gv)[0])

    grad_fd = _central_diff(V_scalar, np.array([q, v])).ravel()
    assert np.max(np.abs(np.array([res[1], res[2]]) - grad_fd)) < 1e-8

    # Central-difference 2x2 Hessian of V
    H_fd = _central_diff(
        lambda qv: np.array(K.ito_generator(qv[0], qv[1], q_des, v_des, p_qq, p_qv, p_vv, w_cos, w_bar, fq, fv, gq, gv)[1:3]),
        np.array([q, v]),
    )
    H_sel = np.array([[res[3], res[4]], [res[4], res[5]]], dtype=np.float64)
    assert np.max(np.abs(H_sel - H_fd)) < 1e-7

    g_vec = np.array([gq, gv])
    expected_lv = float(grad_fd @ np.array([fq, fv]) + 0.5 * (g_vec @ H_fd @ g_vec))
    assert abs(float(res[11]) - expected_lv) < 1e-7

    # Milstein 0.5 * G * dG/dv symbolic parity
    dm = K.ito_diff_mil(0.45, -1.25, 3.4, 0.08, 0.15, 0.22, 0.12)
    g_val, mil_val = float(dm[0]), float(dm[4])
    dg_dv_fd = _central_diff(
        lambda vv: K.ito_diff_mil(0.45, vv[0], 3.4, 0.08, 0.15, 0.22, 0.12)[0],
        np.array([-1.25]),
    )[0, 0]
    assert abs(mil_val - 0.5 * g_val * dg_dv_fd) < 1e-8
    assert g_val >= 0.0
    g_reverse = float(K.ito_diff_mil(0.45, 1.25, 3.4, 0.08, 0.15, 0.22, 0.12)[0])
    assert g_reverse >= 0.0
    assert abs(g_val - g_reverse) < 1e-12


def test_zero_noise_deterministic_reduction_and_joseph_psd_covariance():
    """When G(x, u) == 0, Milstein rollouts, Fokker-Planck mean propagation, and risk-sensitive tube-iLQR
    reduce identically (< 1e-11 float64) to deterministic dynamics and deterministic iLQR; and under
    heavy stochasticity, Sigma_t stays symmetric PSD (lambda_min >= -1e-12) on every step."""
    cp = R.makeBenchmarkRobot("cartpole")
    q0 = np.array([0.12, 0.32], dtype=np.float64)
    v0 = np.array([-0.15, 0.20], dtype=np.float64)
    x0 = np.concatenate([q0, v0])
    dt = 0.015
    H = 20
    rng = np.random.default_rng(19)
    u_seq = rng.uniform(-4.0, 4.0, size=(H, 1))

    zero_noise = {"sig_u0": 0.0, "sig_um": 0.0, "sig_slip": 0.0, "sig_wind": 0.0}

    # 1. Milstein rollout vs deterministic symplectic Euler rollout
    qm, vm = q0.copy(), v0.copy()
    qd, vd = q0.copy(), v0.copy()
    for t in range(H):
        z = rng.normal(0.0, 1.0, size=2)
        qm, vm = R.stepStochasticMilstein(cp, qm, vm, u_seq[t], dt, z, zero_noise)
        st = R.stepDynamics(cp, (qd, vd), u_seq[t], dt, integrator="symplectic")
        qd, vd = st["q"], st["v"]
        assert np.max(np.abs(qm - qd)) < 1e-12
        assert np.max(np.abs(vm - vd)) < 1e-12

    # 2. Fokker-Planck nominal mean vs deterministic rollout
    tube_zero = R.propagateBeliefTube(cp, x0, np.zeros((4, 4)), u_seq, dt, noise_cfg=zero_noise)
    assert np.max(np.abs(tube_zero["x_nom"][-1] - np.concatenate([qd, vd]))) < 1e-12
    assert np.max(np.abs(tube_zero["Sigma"])) < 1e-15

    # 3. Risk-sensitive tube-iLQR at G == 0 vs deterministic iLQR (risk_theta = 0)
    u_init = np.zeros((H, 1), dtype=np.float64)
    target = np.zeros(4, dtype=np.float64)
    det_ilqr = R.solveRiskSensitiveTubeILQR(cp, x0, target, u_init, dt, noise_cfg=zero_noise, risk_theta=0.0)
    stoch_zero_ilqr = R.solveRiskSensitiveTubeILQR(cp, x0, target, u_init, dt, noise_cfg=zero_noise, risk_theta=2.5)
    assert np.max(np.abs(det_ilqr["u_nom"] - stoch_zero_ilqr["u_nom"])) < 1e-11
    assert np.max(np.abs(det_ilqr["K"] - stoch_zero_ilqr["K"])) < 1e-11

    # 4. Heavy noise PSD covariance invariant (lambda_min(Sigma_t) >= -1e-12 across all steps)
    heavy_noise = {"sig_u0": 0.35, "sig_um": 0.45, "sig_slip": 0.30, "sig_wind": 0.50}
    Sigma0 = np.diag([1e-4, 1e-4, 1e-3, 1e-3])
    tube_heavy = R.propagateBeliefTube(cp, x0, Sigma0, u_seq, dt, noise_cfg=heavy_noise)
    for t in range(H + 1):
        S = tube_heavy["Sigma"][t]
        assert np.max(np.abs(S - S.T)) < 1e-14
        eigs = np.linalg.eigvalsh(S)
        assert np.min(eigs) >= -1e-12


def test_16384_path_milstein_monte_carlo_matches_analytical_fokker_planck_lyapunov_ode():
    """On the Ornstein-Uhlenbeck damped oscillator with BOTH additive AND multiplicative state/velocity noise:
        dx = v dt
        dv = (-k x - b v + u) dt + (sig_add + sig_mult_x * x + sig_mult_v * v) dW_t
    verify 16,384-path Milstein Monte Carlo (using `ou_osc_milstein` from `sel/stochastic.sel`) matches the
    exact analytical Fokker-Planck / Ito moment & Lyapunov covariance ODE to within < 2e-2 relative error!"""
    n_paths = 16_384
    steps = 500
    dt = 0.002
    T = steps * dt

    k_spring = 4.0
    b_damp = 1.8
    u_const = 0.6
    sig_add = 0.45
    sig_mx = 0.14
    sig_mv = 0.16
    sig_mu = 0.10

    x_init, v_init = 0.50, -0.35

    # Quasi-Monte Carlo / stratified antithetic normal draws per step across 16,384 paths
    rng = np.random.default_rng(202612)
    half = n_paths // 2
    from scipy.stats import norm
    base_u = (np.arange(half, dtype=np.float64) + 0.5) / half
    base_z = norm.ppf(base_u)
    x_mc = np.full(n_paths, x_init, dtype=np.float64)
    v_mc = np.full(n_paths, v_init, dtype=np.float64)

    for _ in range(steps):
        perm = rng.permutation(base_z)
        z = np.concatenate([perm, -perm])
        res = K.ou_osc_milstein(x_mc, v_mc, u_const, k_spring, b_damp, sig_add, sig_mx, sig_mv, sig_mu, dt, z)
        x_mc, v_mc = res[0], res[4]

    mc_mean = np.array([np.mean(x_mc), np.mean(v_mc)])
    mc_cov = np.cov(np.vstack([x_mc, v_mc]), ddof=1)

    # Exact analytical Ito / Fokker-Planck 1st and 2nd moment ODEs:
    # dE[X]/dt = A E[X] + b_vec
    # For M2 = E[X X^T]: dM2/dt = A M2 + M2 A^T + E[X] b_vec^T + b_vec E[X]^T + E[G(X) G(X)^T]
    # where G(X) = [0; c0 + sig_mx * x + sig_mv * v], c0 = sig_add + sig_mu * u_const
    # E[g^2] = c0^2 + 2*c0*(sig_mx*E[x] + sig_mv*E[v]) + sig_mx^2*M2_11 + 2*sig_mx*sig_mv*M2_12 + sig_mv^2*M2_22
    A = np.array([[0.0, 1.0], [-k_spring, -b_damp]])
    b_vec = np.array([0.0, u_const])
    c0 = sig_add + sig_mu * u_const

    def moment_ode(_t: float, y: np.ndarray) -> np.ndarray:
        mx, mv, m11, m12, m22 = y
        m_vec = np.array([mx, mv])
        M2 = np.array([[m11, m12], [m12, m22]])
        dm = A @ m_vec + b_vec
        eg2 = (
            c0 * c0
            + 2.0 * c0 * (sig_mx * mx + sig_mv * mv)
            + (sig_mx ** 2) * m11
            + 2.0 * sig_mx * sig_mv * m12
            + (sig_mv ** 2) * m22
        )
        Q_ito = np.array([[0.0, 0.0], [0.0, eg2]])
        dM2 = A @ M2 + M2 @ A.T + np.outer(m_vec, b_vec) + np.outer(b_vec, m_vec) + Q_ito
        return np.array([dm[0], dm[1], dM2[0, 0], dM2[0, 1], dM2[1, 1]])

    y0 = np.array([x_init, v_init, x_init ** 2, x_init * v_init, v_init ** 2])
    sol = solve_ivp(moment_ode, [0.0, T], y0, rtol=1e-11, atol=1e-13)
    yf = sol.y[:, -1]
    ode_mean = yf[:2]
    ode_M2 = np.array([[yf[2], yf[3]], [yf[3], yf[4]]])
    ode_cov = ode_M2 - np.outer(ode_mean, ode_mean)

    mean_rel_err = float(np.linalg.norm(mc_mean - ode_mean) / np.linalg.norm(ode_mean))
    cov_rel_err = float(np.linalg.norm(mc_cov - ode_cov) / np.linalg.norm(ode_cov))

    assert mean_rel_err < 2e-2, f"Mean rel err {mean_rel_err:.4f} >= 2e-2"
    assert cov_rel_err < 2e-2, f"Cov rel err {cov_rel_err:.4f} >= 2e-2"


def test_risk_sensitive_ito_control_beats_deterministic_mpc_under_multiplicative_slip_noise():
    """Under strong multiplicative actuator noise (G(x, u) proportional to |u|) near an icy cliff/rail boundary,
    aggressive certainty-equivalent deterministic MPC triggers large multiplicative torque kicks and crashes/falls,
    whereas risk-averse Ito control (`risk_theta > 0`) penalizes `0.5 * Tr(G^T V_xx G)` and achieves strictly
    lower crash/fall failure rate!"""
    cp = R.makeBenchmarkRobot("cartpole")
    dt = 0.02
    H = 18
    x0 = np.array([0.42, 0.24, 0.10, 0.0], dtype=np.float64)
    target = np.zeros(4, dtype=np.float64)
    mult_noise = {"sig_u0": 0.02, "sig_um": 0.55, "sig_slip": 0.12, "sig_wind": 0.05}

    # Aggressive control weight R so deterministic MPC commands huge initial torque spikes
    Q_aggr = np.diag([14.0, 45.0, 2.0, 4.0])
    R_cheap = np.array([[0.004]], dtype=np.float64)

    det_plan = R.solveRiskSensitiveTubeILQR(
        cp, x0, target, np.zeros((H, 1)), dt,
        Q_state=Q_aggr, R_ctrl=R_cheap, noise_cfg=mult_noise, risk_theta=0.0, u_max=28.0,
    )
    risk_plan = R.solveRiskSensitiveTubeILQR(
        cp, x0, target, np.zeros((H, 1)), dt,
        Q_state=Q_aggr, R_ctrl=R_cheap, noise_cfg=mult_noise, risk_theta=3.5, u_max=28.0,
    )

    # Risk-averse policy explicitly moderates peak torque to avoid multiplicative Ito Hessian variance blowup
    assert float(np.max(np.abs(risk_plan["u_nom"]))) < float(np.max(np.abs(det_plan["u_nom"])))

    # Evaluate 512 seeded closed-loop Monte Carlo episodes on icy rail (|theta| > 0.85 rad or |x| > 0.85 m = fall/crash)
    n_trials = 512
    steps = H
    rng = np.random.default_rng(909)
    z_all = rng.normal(0.0, 1.0, size=(n_trials, steps, 2))

    def count_failures(plan: dict) -> tuple[int, float]:
        fails = 0
        total_err2 = 0.0
        for tr in range(n_trials):
            q = x0[:2].copy()
            v = x0[2:].copy()
            crashed = False
            for t in range(steps):
                x_curr = np.concatenate([q, v])
                u_cmd = np.clip(plan["u_nom"][t] + plan["K"][t] @ (x_curr - plan["x_nom"][t]), -28.0, 28.0)
                q, v = R.stepStochasticMilstein(cp, q, v, u_cmd, dt, z_all[tr, t], mult_noise)
                if abs(q[1]) > 0.75 or abs(q[0]) > 0.82:
                    crashed = True
            if crashed:
                fails += 1
            total_err2 += float(q[1] ** 2 + 0.5 * q[0] ** 2)
        return fails, total_err2 / n_trials

    det_fails, det_mse = count_failures(det_plan)
    risk_fails, risk_mse = count_failures(risk_plan)

    assert risk_fails < det_fails, f"Expected risk-averse failures ({risk_fails}) < deterministic ({det_fails})"
    assert risk_mse < det_mse
