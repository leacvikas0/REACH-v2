"""Comprehensive TDD suite for REACH Stage-2 coupled whole-body differential IK solver."""
from __future__ import annotations

import math
import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from _fixtures import build_diverse_rig, make_synthetic_flowhmr_clip
except ImportError:
    from tests._fixtures import build_diverse_rig, make_synthetic_flowhmr_clip
from reachkit.ik_solver import (
    FKFrameState,
    WholeBodyIKConfig,
    _ALMState,
    _build_anatomical_rig_model,
    _compute_fk_batch,
    _compute_smplh_targets_and_warmstart,
    _eval_and_assemble,
    _init_alm_state,
    _omega_jacobian_batch,
    _point_jacobian_batch,
    _project_world_to_state,
    _state_retract,
    _TrajectoryState,
    elliptical_cone_and_grad,
    project_swing_twist,
    rotmat_to_quat,
    so3_exp,
    so3_ljacinv,
    so3_log,
    so3_rjacinv,
    solve_banded_schur_step,
    solve_wholebody_ik,
    swing_twist_and_jac,
)
from reachkit.kinematics import check_smoothness, world_to_local_batch
from reachkit.skeleton import detect_rest_basis, resolve_humanoid_bones
from reachkit.synthetic import build_chibi_humanoid_rig


def _build_y_up_two_spine_vrm_rig() -> tuple[list[str], list[int], np.ndarray]:
    """Build a +Y-up, +Z-forward VRM rig with only 2 spine bones (Spine + Chest, no Spine2)."""
    names_z, parents_z, rest_z = build_diverse_rig(
        scale=0.95, facing="-Y", a_pose_deg=30.0, naming="vrm", include_fingers=True
    )
    # Remove UpperChest (index 9 in SMPL-H order) and reparent its children to Chest (index 6)
    drop_idx = names_z.index("J_Bip_C_UpperChest")
    keep = [i for i in range(len(names_z)) if i != drop_idx]
    old_to_new = {old: new for new, old in enumerate(keep)}
    chest_old = names_z.index("J_Bip_C_Chest")
    names = [names_z[i] for i in keep]
    parents = []
    for old in keep:
        p = parents_z[old]
        if p == drop_idx:
            p = chest_old
        parents.append(-1 if p < 0 else old_to_new[p])
    rest_z_2 = rest_z[keep]
    # Rotate +90 deg around X: Z-up (-Y fwd) -> +Y-up (+Z fwd, +X left)
    rx90 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rest_y = rx90[None] @ rest_z_2
    return names, parents, rest_y


def _build_one_spine_rig() -> tuple[list[str], list[int], np.ndarray]:
    """Build a 1-spine rig (Spine only; Spine1 & Spine2 removed)."""
    names_0, parents_0, rest_0 = build_diverse_rig(
        scale=1.0, facing="-Y", a_pose_deg=0.0, naming="plain", include_fingers=False
    )
    drop = {names_0.index("Spine1"), names_0.index("Spine2")}
    spine_old = names_0.index("Spine")
    keep = [i for i in range(len(names_0)) if i not in drop]
    old_to_new = {old: new for new, old in enumerate(keep)}
    names = [names_0[i] for i in keep]
    parents = []
    for old in keep:
        p = parents_0[old]
        while p in drop:
            p = spine_old
        parents.append(-1 if p < 0 else old_to_new[p])
    return names, parents, rest_0[keep]


def _make_perturbed_state(model, T: int, seed: int = 7) -> _TrajectoryState:
    rng = np.random.default_rng(seed)
    rest_batch = np.repeat(model.rest[None], T, axis=0)
    st = _project_world_to_state(model, rest_batch, clamp_limits=False)
    dq = rng.uniform(-0.22, 0.22, size=(T, model.nv))
    # Keep root displacement modest and knees inside flexion range
    hips_q0 = model.active_joints[model.hips_active_idx].q_start
    dq[:, hips_q0 : hips_q0 + 3] *= 0.25
    for r in ("LeftLeg", "RightLeg"):
        if r in model.role_to_active:
            aj = model.active_joints[model.role_to_active[r]]
            dq[:, aj.q_start] = rng.uniform(0.15, 0.65, size=T)
    return _state_retract(model, st, dq.ravel())


class TestAnalyticJacobians(unittest.TestCase):
    """Verify EVERY analytic derivative against central finite differences (< 1e-6)."""

    def test_so3_log_near_zero_and_near_pi(self) -> None:
        rng = np.random.default_rng(42)
        axes = rng.normal(size=(20, 3))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        angles = np.concatenate([
            np.array([0.0, 1e-10, 1e-6, 1e-3, 0.05, 0.5, 1.5, 2.8, math.pi - 1e-2, math.pi - 1e-5, math.pi - 1e-7]),
            rng.uniform(0.01, math.pi - 1e-4, size=9),
        ])
        phis = axes * angles[:, None]
        Rs = so3_exp(phis)
        # Check SO(3) orthogonality & det = +1
        dets = np.linalg.det(Rs)
        np.testing.assert_allclose(dets, 1.0, atol=1e-12)
        phis_rec = so3_log(Rs)
        Rs_rec = so3_exp(phis_rec)
        np.testing.assert_allclose(Rs_rec, Rs, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(phis_rec, axis=-1), angles, atol=1e-9)

        # Verify J_l^{-1} and J_r^{-1} via central FD on log(exp(d) @ R) and log(R @ exp(d))
        eps = 1e-7
        for phi in (np.array([1e-5, -2e-5, 3e-5]), np.array([0.6, -0.4, 0.8]), np.array([2.2, -1.5, 1.1])):
            R = so3_exp(phi)
            Jl_ana = so3_ljacinv(phi)
            Jr_ana = so3_rjacinv(phi)
            Jl_fd = np.zeros((3, 3))
            Jr_fd = np.zeros((3, 3))
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                Jl_fd[:, k] = (so3_log(so3_exp(e) @ R) - so3_log(so3_exp(-e) @ R)) / (2.0 * eps)
                Jr_fd[:, k] = (so3_log(R @ so3_exp(e)) - so3_log(R @ so3_exp(-e))) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(Jl_ana - Jl_fd))), 1e-7)
            self.assertLess(float(np.max(np.abs(Jr_ana - Jr_fd))), 1e-7)

    def test_swing_twist_and_elliptical_cone_jacobians_all_quadrants(self) -> None:
        """Verify Swing-Twist Jacobian and C1 4-quadrant cone gradient across all 4 quadrants + s ~ 0."""
        eps = 1e-7
        a_p, a_n, b_p, b_n = 1.4, 0.7, 1.1, 0.6
        test_vecs = [
            np.array([0.0, 0.0, 0.0]),  # exact origin s = 0
            np.array([0.5, 1e-7, -1e-7]),  # near s = 0 with nonzero twist
            np.array([0.3, +0.45, +0.35]),  # Q1 (+, +)
            np.array([-0.4, -0.30, +0.50]),  # Q2 (-, +)
            np.array([0.7, -0.25, -0.40]),  # Q3 (-, -)
            np.array([-0.6, +0.55, -0.20]),  # Q4 (+, -)
            np.array([0.2, 0.0, +0.40]),  # quadrant boundary sy = 0
            np.array([-0.2, -0.35, 0.0]),  # quadrant boundary sz = 0
        ]
        for v in test_vecs:
            R = so3_exp(v)
            tau, sy, sz, J_ana = swing_twist_and_jac(R)
            g, dg_sy, dg_sz = elliptical_cone_and_grad(sy, sz, a_p, a_n, b_p, b_n)
            grad_g_ana = dg_sy * J_ana[1] + dg_sz * J_ana[2]

            J_fd = np.zeros((3, 3))
            grad_g_fd = np.zeros(3)
            for k in range(3):
                e = np.zeros(3)
                e[k] = eps
                tp, syp, szp, _ = swing_twist_and_jac(R @ so3_exp(e))
                tm, sym, szm, _ = swing_twist_and_jac(R @ so3_exp(-e))
                J_fd[:, k] = np.array([tp - tm, syp - sym, szp - szm]) / (2.0 * eps)
                gp, _, _ = elliptical_cone_and_grad(syp, szp, a_p, a_n, b_p, b_n)
                gm, _, _ = elliptical_cone_and_grad(sym, szm, a_p, a_n, b_p, b_n)
                grad_g_fd[k] = (gp - gm) / (2.0 * eps)

            self.assertLess(float(np.max(np.abs(J_ana - J_fd))), 1e-6, msg=f"Swing-twist Jac mismatch at v={v}")
            self.assertLess(float(np.max(np.abs(grad_g_ana - grad_g_fd))), 1e-6, msg=f"Cone grad mismatch at v={v}")

            # Also verify projection enforces g_swing <= 0 and tau in [tau_min, tau_max]
            Rp = project_swing_twist(R, -0.3, 0.3, 0.35, 0.25, 0.30, 0.20)
            tp, syp, szp, _ = swing_twist_and_jac(Rp)
            gp, _, _ = elliptical_cone_and_grad(syp, szp, 0.35, 0.25, 0.30, 0.20)
            self.assertLessEqual(float(gp), 1e-9)
            self.assertGreaterEqual(float(tp), -0.3 - 1e-9)
            self.assertLessEqual(float(tp), 0.3 + 1e-9)

    def test_fk_point_and_omega_jacobians_all_joint_types(self) -> None:
        """Verify FK point_jacobian and omega_jacobian across root6, ball3, euler2, hinge1 on 3 rig conventions."""
        eps = 1e-7
        rigs = [
            ("minus_y_apose", build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=35.0, naming="plain")),
            ("plus_x_with_root", build_diverse_rig(scale=0.65, facing="+X", a_pose_deg=20.0, naming="mixamo", with_root=True)),
            ("y_up_two_spine_vrm", _build_y_up_two_spine_vrm_rig()),
        ]
        cfg = WholeBodyIKConfig()
        for tag, (names, parents, rest) in rigs:
            model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
            state = _make_perturbed_state(model, T=2, seed=11)
            pos, rot, S_w = _compute_fk_batch(model, state)

            # Check end-effectors exercising EVERY joint type (root6 -> ball3 -> euler2 -> ball3 / hinge1)
            for role in ("LeftHand", "RightHand", "LeftToeBase", "RightFoot", "Head"):
                if role not in model.bidx:
                    continue
                bi = model.bidx[role]
                loc_off = np.array([0.03, -0.02, 0.05], dtype=np.float64)
                p_w0 = pos[0, bi] + rot[0, bi] @ loc_off
                Jp_ana = _point_jacobian_batch(model, pos, S_w, bi, pos[:, bi] + np.einsum("tij,j->ti", rot[:, bi], loc_off))[0]
                Jw_ana = _omega_jacobian_batch(model, S_w, bi)[0]

                # Also verify FKFrameState matches batched helper identically
                fstate = FKFrameState(t=0, pos=pos[0], rot=rot[0], bidx=model.bidx, nv=model.nv, _model=model, _S_w=S_w[0])
                np.testing.assert_allclose(fstate.point_jacobian(bi, p_w0), Jp_ana, atol=1e-13)
                np.testing.assert_allclose(fstate.omega_jacobian(bi), Jw_ana, atol=1e-13)

                Jp_fd = np.zeros((3, model.nv))
                Jw_fd = np.zeros((3, model.nv))
                for col in range(model.nv):
                    dq = np.zeros((2, model.nv))
                    dq[0, col] = eps
                    pp, rp, _ = _compute_fk_batch(model, _state_retract(model, state, dq.ravel()))
                    pm, rm, _ = _compute_fk_batch(model, _state_retract(model, state, (-dq).ravel()))
                    pt_p = pp[0, bi] + rp[0, bi] @ loc_off
                    pt_m = pm[0, bi] + rm[0, bi] @ loc_off
                    Jp_fd[:, col] = (pt_p - pt_m) / (2.0 * eps)
                    # World instantaneous omega: log(R_p @ R_m^T) / (2*eps)
                    Jw_fd[:, col] = so3_log(rp[0, bi] @ rm[0, bi].T) / (2.0 * eps)

                self.assertLess(
                    float(np.max(np.abs(Jp_ana - Jp_fd))), 1e-6,
                    msg=f"{tag}/{role} Jp max err={np.max(np.abs(Jp_ana - Jp_fd)):.2e}",
                )
                self.assertLess(
                    float(np.max(np.abs(Jw_ana - Jw_fd))), 1e-6,
                    msg=f"{tag}/{role} Jw max err={np.max(np.abs(Jw_ana - Jw_fd)):.2e}",
                )

    def test_all_objective_terms_analytic_gradient_vs_finite_diff(self) -> None:
        """Verify exact analytic gradient of EVERY single energy term (and all combined) to < 1e-6."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=35.0, naming="plain")
        T = 4
        eps = 1e-6
        base_cfg = WholeBodyIKConfig(
            enable_contacts=False,
            enable_floor_alm=False,
            enable_clavicle_coupling=False,
            enable_knee_cushion=False,
            enable_joint_limits=False,
            enable_com_shift=False,
            enable_neck_head_coupling=False,
            w_orient_hips=0.0, w_orient_spine=0.0, w_orient_chest=0.0, w_orient_neck=0.0,
            w_orient_head=0.0, w_orient_clavicle=0.0, w_orient_arm=0.0, w_orient_forearm=0.0,
            w_orient_hand=0.0, w_orient_leg=0.0, w_orient_foot_swing=0.0, w_orient_foot_stance=0.0,
            w_orient_toe=0.0, w_root_disp=0.0, w_root_z=0.0, w_root_xy_anchor=0.0,
            w_posture_default=0.0, w_forearm_pronation=0.0, sigma_gaze_base=0.0,
            w_vel=0.0, w_acc=0.0, w_root_vel=0.0, w_root_acc=0.0,
            w_corr_joint=0.0, w_corr_root_pos=0.0, w_corr_root_rot=0.0,
        )

        def _make_cfg(**overrides) -> WholeBodyIKConfig:
            kw = {k: getattr(base_cfg, k) for k in base_cfg.__dataclass_fields__}
            kw.update(overrides)
            return WholeBodyIKConfig(**kw)

        def _check_term(label: str, cfg: WholeBodyIKConfig, gaze=None, with_segments=False, with_alm_push=False) -> None:
            model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
            state = _make_perturbed_state(model, T=T, seed=19)
            state0 = _make_perturbed_state(model, T=T, seed=23)
            # Build nontrivial target orientations
            state_tgt = _make_perturbed_state(model, T=T, seed=29)
            _, rot_tgt, _ = _compute_fk_batch(model, state_tgt)
            target_R = np.stack([rot_tgt[:, aj.bone_idx] for aj in model.active_joints], axis=1)
            ref_root = state0.root_pos.copy()

            n_soles = len(model.sole_points)
            alpha_sole = np.ones((T, n_soles), dtype=np.float64) if with_segments else np.zeros((T, n_soles))
            from reachkit.ik_solver import _FootholdSegment
            segments = (
                [_FootholdSegment(seg_idx=i, sole_idx=i, f0=0, f1=T - 1, weights=np.ones(T)) for i in range(n_soles)]
                if with_segments
                else []
            )
            anchors = np.full((len(segments), 2), 0.05, dtype=np.float64) if segments else np.zeros((0, 2))
            ref_com = np.full((T, 2), 0.02, dtype=np.float64)
            alm = _init_alm_state(model, T, cfg)
            if with_alm_push:
                # Push floor above feet & activate box/ST ALM cleanly away from kink boundaries
                alm.lam_floor[:] = 50.0
                alm.lam_box[:] = 50.0
                alm.lam_st[:] = 50.0
            floor_z = 0.25 if with_alm_push else 0.0

            ev = _eval_and_assemble(
                model, state, anchors, state0, target_R, ref_root, ref_com,
                alpha_sole, segments, alm, cfg, 30.0, floor_z, gaze, None,
                need_hessian=True,
            )
            g_Q_ana = ev["g_Q"]
            g_Q_fd = np.zeros_like(g_Q_ana)
            # Check all frames and all DoFs
            for t in range(T):
                for j in range(model.nv):
                    dq = np.zeros((T, model.nv))
                    dq[t, j] = eps
                    cp = _eval_and_assemble(
                        model, _state_retract(model, state, dq.ravel()), anchors, state0, target_R,
                        ref_root, ref_com, alpha_sole, segments, alm, cfg, 30.0, floor_z, gaze, None,
                        need_hessian=False,
                    )["cost"]
                    cm = _eval_and_assemble(
                        model, _state_retract(model, state, (-dq).ravel()), anchors, state0, target_R,
                        ref_root, ref_com, alpha_sole, segments, alm, cfg, 30.0, floor_z, gaze, None,
                        need_hessian=False,
                    )["cost"]
                    g_Q_fd[t, j] = (cp - cm) / (2.0 * eps)

            err_q = float(np.max(np.abs(g_Q_ana - g_Q_fd)))
            scale_q = max(1.0, float(np.max(np.abs(g_Q_fd))))
            self.assertLess(err_q / scale_q, 1e-6, msg=f"[{label}] g_Q rel_err={err_q/scale_q:.2e} abs={err_q:.2e}")

            if segments:
                g_C_ana = ev["g_C"]
                g_C_fd = np.zeros_like(g_C_ana)
                for ci in range(len(g_C_ana)):
                    dc = np.zeros_like(anchors)
                    dc.ravel()[ci] = eps
                    cp = _eval_and_assemble(
                        model, state, anchors + dc, state0, target_R,
                        ref_root, ref_com, alpha_sole, segments, alm, cfg, 30.0, floor_z, gaze, None,
                        need_hessian=False,
                    )["cost"]
                    cm = _eval_and_assemble(
                        model, state, anchors - dc, state0, target_R,
                        ref_root, ref_com, alpha_sole, segments, alm, cfg, 30.0, floor_z, gaze, None,
                        need_hessian=False,
                    )["cost"]
                    g_C_fd[ci] = (cp - cm) / (2.0 * eps)
                err_c = float(np.max(np.abs(g_C_ana - g_C_fd)))
                self.assertLess(err_c / max(1.0, float(np.max(np.abs(g_C_fd)))), 1e-6, msg=f"[{label}] g_C err={err_c:.2e}")

        # 1. Link SO(3) orientation residuals
        _check_term("link_orient", _make_cfg(w_orient_hips=3.0, w_orient_chest=4.0, w_orient_head=5.0, w_orient_arm=3.0, w_orient_forearm=3.0, w_orient_hand=3.5, w_orient_leg=3.0, w_orient_foot_swing=3.5))
        # 2. LookAtTask + Horizon roll + Neck-Head coupling
        _check_term("gaze_lookat_horizon_nh", _make_cfg(w_gaze=5.0, w_horizon=2.5, enable_neck_head_coupling=True, w_neck_head=0.8), gaze=np.array([0.8, -1.8, 1.5]))
        # 3. Clavicle scapulohumeral elevation & protraction coupling
        _check_term("clavicle_coupling", _make_cfg(enable_clavicle_coupling=True, w_clavicle=3.5))
        # 4. Dual sole ground + floating footholds + flat-foot roll + CoM + root disp
        _check_term("contacts_footholds_com_root", _make_cfg(enable_contacts=True, enable_com_shift=True, w_ground=12.0, w_stick=15.0, w_foot_roll=3.0, w_com=2.0, w_root_disp=5.0, w_root_z=2.0, w_root_xy_anchor=0.5), with_segments=True)
        # 5. Floor ALM + Box & Swing-Twist ALM + Knee cushion + Posture
        _check_term("alm_limits_and_floor", _make_cfg(enable_floor_alm=True, enable_joint_limits=True, enable_knee_cushion=True, knee_soft_deg=45.0, w_knee_soft=3.0, w_posture_default=0.2, sigma_gaze_base=0.4), with_alm_push=True)
        # 6. Temporal Lie velocity + covariant geodesic acceleration + XRetarget correction acceleration
        _check_term("temporal_lie_vel_acc_corr", _make_cfg(w_vel=0.5, w_acc=0.4, w_root_vel=0.6, w_root_acc=0.5, w_corr_joint=0.9, w_corr_root_pos=1.5, w_corr_root_rot=0.8))


class TestBandedSchurLinearAlgebra(unittest.TestCase):
    """Verify exact equivalence between Banded-Cholesky + Schur and dense `np.linalg.solve` (< 1e-9)."""

    def test_coupled_banded_schur_matches_dense_kkt(self) -> None:
        rng = np.random.default_rng(1234)
        T, nv, K = 12, 18, 3  # 2*K = 6 floating foothold variables
        N = T * nv
        n_c = 2 * K
        mu = 1.5e-2

        # Construct guaranteed SPD block-pentadiagonal B + coupling U + diagonal D
        H_diag = np.zeros((T, nv, nv), dtype=np.float64)
        H_off1 = np.zeros((T - 1, nv, nv), dtype=np.float64)
        H_off2 = np.zeros((T - 2, nv, nv), dtype=np.float64)

        # Build from random least-squares factors so full KKT matrix is strictly SPD!
        J_diag = rng.normal(size=(T, nv + 6, nv))
        H_diag += np.matmul(J_diag.transpose(0, 2, 1), J_diag)

        # Random 3-frame joint-local factors (sizes 1, 2, 3) coupling (t-1, t, t+1)
        joint_slices = [(0, 3), (3, 6), (6, 9), (9, 11), (11, 12), (12, 15), (15, 18)]
        for a, b in joint_slices:
            d = b - a
            for t in range(T - 2):
                M0 = rng.normal(size=(d, d)) * 0.4
                M1 = rng.normal(size=(d, d)) * 0.4
                M2 = rng.normal(size=(d, d)) * 0.4
                H_diag[t, a:b, a:b] += M0.T @ M0
                H_diag[t + 1, a:b, a:b] += M1.T @ M1
                H_diag[t + 2, a:b, a:b] += M2.T @ M2
                H_off1[t, a:b, a:b] += M0.T @ M1
                H_off1[t + 1, a:b, a:b] += M1.T @ M2
                H_off2[t, a:b, a:b] += M0.T @ M2

        # Floating foothold coupling U and D_diag
        U = np.zeros((N, n_c), dtype=np.float64)
        D_diag = np.zeros(n_c, dtype=np.float64)
        for seg in range(K):
            f0, f1 = seg * 3, min(T - 1, seg * 3 + 4)
            for t in range(f0, f1 + 1):
                w = 4.0
                J_xy = rng.normal(size=(2, nv)) * w
                H_diag[t] += J_xy.T @ J_xy
                U[t * nv : (t + 1) * nv, 2 * seg : 2 * seg + 2] += -w * J_xy.T
                D_diag[2 * seg : 2 * seg + 2] += w * w

        g_Q = rng.normal(size=(T, nv))
        g_C = rng.normal(size=(n_c,))

        dQ_band, dC_band = solve_banded_schur_step(H_diag, H_off1, H_off2, U, D_diag, g_Q, g_C, mu)

        # Build explicit dense (N + 2K) x (N + 2K) KKT matrix
        M_dense = np.zeros((N + n_c, N + n_c), dtype=np.float64)
        for t in range(T):
            s = slice(t * nv, (t + 1) * nv)
            M_dense[s, s] = H_diag[t] + mu * np.eye(nv)
        for t in range(T - 1):
            s0 = slice(t * nv, (t + 1) * nv)
            s1 = slice((t + 1) * nv, (t + 2) * nv)
            M_dense[s0, s1] = H_off1[t]
            M_dense[s1, s0] = H_off1[t].T
        for t in range(T - 2):
            s0 = slice(t * nv, (t + 1) * nv)
            s2 = slice((t + 2) * nv, (t + 3) * nv)
            M_dense[s0, s2] = H_off2[t]
            M_dense[s2, s0] = H_off2[t].T
        M_dense[:N, N:] = U
        M_dense[N:, :N] = U.T
        M_dense[N:, N:] = np.diag(D_diag + mu)

        rhs = -np.concatenate([g_Q.ravel(), g_C])
        sol_dense = np.linalg.solve(M_dense, rhs)
        dQ_dense, dC_dense = sol_dense[:N], sol_dense[N:]

        self.assertLess(float(np.max(np.abs(dQ_band - dQ_dense))), 1e-9)
        self.assertLess(float(np.max(np.abs(dC_band - dC_dense))), 1e-9)

        # Verify Marquardt diag_damping=True: mu * max(diag(B), 1.0) on Q and tiny min(mu, 1e-3) on C (NEVER mu*D_diag!)
        mu_m = 0.25
        dQ_mq, dC_mq = solve_banded_schur_step(
            H_diag, H_off1, H_off2, U, D_diag, g_Q, g_C, mu_m, diag_damping=True
        )
        M_mq = M_dense.copy()
        for t in range(T):
            s = slice(t * nv, (t + 1) * nv)
            d_b = np.maximum(np.diag(H_diag[t]), 1.0)
            M_mq[s, s] = H_diag[t] + mu_m * np.diag(d_b)
        M_mq[N:, N:] = np.diag(D_diag + min(mu_m, 1e-3))
        sol_mq_dense = np.linalg.solve(M_mq, rhs)
        self.assertLess(float(np.max(np.abs(dQ_mq - sol_mq_dense[:N]))), 1e-9)
        self.assertLess(float(np.max(np.abs(dC_mq - sol_mq_dense[N:]))), 1e-9)

        # Also test K=0 (no anchors) and T=1
        dQ_no_c, dC_no_c = solve_banded_schur_step(H_diag, H_off1, H_off2, None, None, g_Q, None, mu)
        dQ_no_c_dense = np.linalg.solve(M_dense[:N, :N], -g_Q.ravel())
        self.assertEqual(len(dC_no_c), 0)
        self.assertLess(float(np.max(np.abs(dQ_no_c - dQ_no_c_dense))), 1e-9)

        dQ_t1, _ = solve_banded_schur_step(H_diag[:1], np.zeros((0, nv, nv)), np.zeros((0, nv, nv)), None, None, g_Q[:1], None, mu)
        dQ_t1_dense = np.linalg.solve(H_diag[0] + mu * np.eye(nv), -g_Q[0])
        self.assertLess(float(np.max(np.abs(dQ_t1 - dQ_t1_dense))), 1e-9)

        # Verify H_off2 with off-band coupling (delta > 2) dynamically widens bw instead of dropping nonzeros!
        H_off2_wide = H_off2.copy()
        H_diag_wide = H_diag.copy()
        for t in range(T - 2):
            v0 = np.zeros(nv); v0[0] = 0.5
            v2 = np.zeros(nv); v2[7] = 0.5  # delta = 7 > 2!
            H_diag_wide[t] += np.outer(v0, v0)
            H_diag_wide[t + 2] += np.outer(v2, v2)
            H_off2_wide[t] += np.outer(v0, v2)
        dQ_w, _ = solve_banded_schur_step(H_diag_wide, H_off1, H_off2_wide, None, None, g_Q, None, mu)
        M_w = M_dense[:N, :N].copy()
        for t in range(T):
            s = slice(t * nv, (t + 1) * nv)
            M_w[s, s] = H_diag_wide[t] + mu * np.eye(nv)
        for t in range(T - 2):
            s0, s2 = slice(t * nv, (t + 1) * nv), slice((t + 2) * nv, (t + 3) * nv)
            M_w[s0, s2] = H_off2_wide[t]
            M_w[s2, s0] = H_off2_wide[t].T
        self.assertLess(float(np.max(np.abs(dQ_w - np.linalg.solve(M_w, -g_Q.ravel())))), 1e-9)


class TestBiomechanicalLaws(unittest.TestCase):
    """Verify rest-pose identity, axis signs, zero-skate lock, clavicle rhythm, gaze split, pronation, and hook seam."""

    def test_anatomical_axis_signs_all_coordinate_conventions(self) -> None:
        """Positive knee bends shin BACK, elbow bends forearm FWD, clavicle lifts UP, toe curls UP on all 3 rigs."""
        rigs = [
            ("minus_y_apose", build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=40.0, naming="plain")),
            ("plus_x_tpose", build_diverse_rig(scale=0.60, facing="+X", a_pose_deg=0.0, naming="mixamo")),
            ("y_up_vrm", _build_y_up_two_spine_vrm_rig()),
        ]
        cfg = WholeBodyIKConfig()
        for tag, (names, parents, rest) in rigs:
            model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
            st0 = _project_world_to_state(model, rest[None], clamp_limits=False)
            p0, _, _ = _compute_fk_batch(model, st0)

            # 1. Positive knee angle (+0.4 rad) bends foot BACKWARD (-tgt_fwd)
            for side in ("Left", "Right"):
                aj_k = model.active_joints[model.role_to_active[f"{side}Leg"]]
                dq = np.zeros(model.nv)
                dq[aj_k.q_start] = 0.4
                p1, _, _ = _compute_fk_batch(model, _state_retract(model, st0, dq))
                dp = p1[0, model.bidx[f"{side}Foot"]] - p0[0, model.bidx[f"{side}Foot"]]
                self.assertLess(float(dp @ model.tgt_fwd), -0.02, msg=f"{tag}/{side} knee bent wrong way: {dp @ model.tgt_fwd}")

            # 2. Positive elbow flexion (+0.4 rad) bends hand FORWARD (+tgt_fwd)
            for side in ("Left", "Right"):
                aj_e = model.active_joints[model.role_to_active[f"{side}ForeArm"]]
                dq = np.zeros(model.nv)
                dq[aj_e.q_start] = 0.4
                p1, _, _ = _compute_fk_batch(model, _state_retract(model, st0, dq))
                dp = p1[0, model.bidx[f"{side}Hand"]] - p0[0, model.bidx[f"{side}Hand"]]
                self.assertGreater(float(dp @ model.tgt_fwd), 0.02, msg=f"{tag}/{side} elbow bent wrong way: {dp @ model.tgt_fwd}")

            # 3. Positive clavicle elevation (+0.25 rad) lifts arm/hand UP (+tgt_up)
            for side in ("Left", "Right"):
                aj_c = model.active_joints[model.role_to_active[f"{side}Shoulder"]]
                dq = np.zeros(model.nv)
                dq[aj_c.q_start] = 0.25
                p1, _, _ = _compute_fk_batch(model, _state_retract(model, st0, dq))
                dp = p1[0, model.bidx[f"{side}Hand"]] - p0[0, model.bidx[f"{side}Hand"]]
                self.assertGreater(float(dp @ model.tgt_up), 0.02, msg=f"{tag}/{side} clavicle elevated wrong way")

            # 4. Positive toe angle (+0.4 rad) curls toe forward vector UP (+tgt_up)
            for side in ("Left", "Right"):
                aj_t = model.active_joints[model.role_to_active[f"{side}ToeBase"]]
                dq = np.zeros(model.nv)
                dq[aj_t.q_start] = 0.4
                _, r0, _ = _compute_fk_batch(model, st0)
                _, r1, _ = _compute_fk_batch(model, _state_retract(model, st0, dq))
                fwd_loc = rest[aj_t.bone_idx, :3, :3].T @ model.tgt_fwd
                v0 = r0[0, aj_t.bone_idx] @ fwd_loc
                v1 = r1[0, aj_t.bone_idx] @ fwd_loc
                self.assertGreater(float((v1 - v0) @ model.tgt_up), 0.2, msg=f"{tag}/{side} toe curled wrong way")

    def test_rest_pose_identity_three_rigs(self) -> None:
        """Rest-target zero-motion preserves exact rest pose (< 1e-6 rad/m) on chibi -Y, adult A-pose, and +Y-up 2-spine VRM."""
        rigs = [
            ("chibi_minus_y", build_diverse_rig(scale=0.58, facing="-Y", a_pose_deg=0.0, naming="mixamo")),
            ("adult_apose", build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=40.0, naming="plain")),
            ("y_up_2spine_vrm", _build_y_up_two_spine_vrm_rig()),
        ]
        T = 8
        zero_clip = {
            "poses": np.zeros((T, 52, 3), dtype=np.float32),
            "trans": np.zeros((T, 3), dtype=np.float32),
            "mocap_framerate": np.float32(30.0),
        }
        for tag, (names, parents, rest) in rigs:
            # 1) Exact rest-target identity test (< 1e-6 rad/m)
            id_cfg = WholeBodyIKConfig(
                enable_contacts=False,
                enable_floor_alm=False,
                enable_clavicle_coupling=False,
                enable_knee_cushion=False,
                enable_joint_limits=False,
                enable_com_shift=False,
                enable_neck_head_coupling=False,
                w_root_xy_anchor=2.0,
                w_root_z=2.0,
            )
            model = _build_anatomical_rig_model(names, parents, rest, config=id_cfg)
            rest_clip = np.repeat(rest[None], T, axis=0)
            target_R_rest = np.stack([rest_clip[:, aj.bone_idx, :3, :3] for aj in model.active_joints], axis=1)
            id_cfg.override_warm_world = rest_clip
            id_cfg.override_target_world_rot = target_R_rest

            world_id, payload_id = solve_wholebody_ik(zero_clip, names, parents, rest, config=id_cfg)
            pos_err = float(np.max(np.abs(world_id[:, :, :3, 3] - rest_clip[:, :, :3, 3])))
            rot_err = float(np.max(np.abs(world_id[:, :, :3, :3] - rest_clip[:, :, :3, :3])))
            self.assertLess(pos_err, 1e-6, msg=f"{tag} rest pos err={pos_err:.2e}")
            self.assertLess(rot_err, 1e-6, msg=f"{tag} rest rot err={rot_err:.2e}")
            self.assertLess(payload_id["report"]["initial_cost"], 1e-12, msg=f"{tag} non-zero identity residual!")
            dets = np.linalg.det(world_id[:, :, :3, :3])
            np.testing.assert_allclose(dets, 1.0, atol=1e-9)

            # 2) Full default solve on zero SMPL-H clip: static across time, zero floor pen, pure SE(3)
            world_def, payload_def = solve_wholebody_ik(zero_clip, names, parents, rest, floor_z=0.0)
            self.assertTrue(np.isfinite(world_def).all())
            self.assertLess(payload_def["report"]["max_floor_penetration_mm"], 2.0)
            self.assertLess(payload_def["report"]["max_joint_limit_violation_deg"], 1e-3)
            frame_diff = float(np.max(np.abs(np.diff(world_def[:, :, :3, 3], axis=0))))
            self.assertLess(frame_diff, 1e-3, msg=f"{tag} zero-motion clip drifted by {frame_diff:.4f} m")

    def test_zero_skate_stance_lock_and_no_knee_hyperextension(self) -> None:
        """On a walking clip with noisy/drifting feet, locked skate < 5 mm, floor pen < 2 mm, knee >= 2 deg."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=35.0, naming="plain")
        T, fps = 60, 30.0
        t = np.arange(T, dtype=np.float64) / fps
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        trans = np.zeros((T, 3), dtype=np.float64)
        # Forward walk with deliberate sinusoidal skating noise on trans X/Z + knee straight attempts
        trans[:, 2] = 0.65 * t + 0.025 * np.sin(2.0 * math.pi * 3.5 * t)
        trans[:, 0] = 0.022 * np.sin(2.0 * math.pi * 2.5 * t)
        trans[:, 1] = 0.90 + 0.015 * np.cos(2.0 * math.pi * 2.0 * t)
        phase = 2.0 * math.pi * 1.0 * t
        # Alternating leg swing & stance
        poses[:, 1, 0] = -0.32 * np.sin(phase)  # Left hip flex/ext
        poses[:, 2, 0] = +0.32 * np.sin(phase)  # Right hip flex/ext
        poses[:, 4, 0] = 0.55 * np.maximum(0.0, np.sin(phase)) - 0.08 * np.maximum(0.0, -np.sin(phase))  # Left knee (attempts -4.5 deg hyperext!)
        poses[:, 5, 0] = 0.55 * np.maximum(0.0, -np.sin(phase)) - 0.08 * np.maximum(0.0, np.sin(phase))  # Right knee

        # Explicit alternating FlowHMR foot_contacts [L_heel, L_toe, R_heel, R_toe]
        fc = np.zeros((T, 4), dtype=np.float32)
        l_stance = np.sin(phase) <= 0.15
        r_stance = np.sin(phase) >= -0.15
        fc[l_stance, 0] = 1.0
        fc[l_stance, 1] = 1.0
        fc[r_stance, 2] = 1.0
        fc[r_stance, 3] = 1.0

        clip = {"poses": poses.astype(np.float32), "trans": trans.astype(np.float32), "foot_contacts": fc, "mocap_framerate": np.float32(fps)}
        world, payload = solve_wholebody_ik(clip, names, parents, rest, floor_z=0.0)
        rep = payload["report"]

        self.assertGreater(rep["stance_segments"], 0)
        self.assertLess(rep["max_locked_foot_skate_mm"], 5.0, msg=f"Foot skate too high: {rep}")
        self.assertLess(rep["max_floor_penetration_mm"], 2.0, msg=f"Floor penetration too high: {rep}")
        self.assertLess(rep["max_joint_limit_violation_deg"], 1e-3, msg=f"Joint limit violation: {rep}")

        # Verify physical knee flexion >= 2.0 deg on every frame
        model = _build_anatomical_rig_model(names, parents, rest, config=WholeBodyIKConfig())
        st = _project_world_to_state(model, world, clamp_limits=False)
        for r in ("LeftLeg", "RightLeg"):
            aj = model.active_joints[model.role_to_active[r]]
            knee_deg = np.degrees(aj.pre_bend + st.scalar_q[:, aj.scalar_start])
            self.assertGreaterEqual(float(np.min(knee_deg)), 1.95, msg=f"{r} hyperextended to {np.min(knee_deg):.2f} deg")

    def test_scapulohumeral_clavicle_elevation_overhead_vs_down(self) -> None:
        """Overhead arm raise (~165 deg) elevates clavicles 15-26 deg; arms hanging down (~0 deg) keep clavicles < 2 deg."""
        for a_pose in (0.0, 40.0):
            names, parents, rest = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=a_pose, naming="plain")
            T = 24
            poses = np.zeros((T, 52, 3), dtype=np.float64)
            # In SMPL-H (+X Left, +Y Up, +Z Fwd):
            # LeftArm extends along +X. Rotating around +Z by +theta lifts +X toward +Y (UP!).
            # Hanging straight down: -90 deg around +Z (Left), +90 deg around +Z (Right).
            # 165 deg from down = +75 deg above horizontal T-pose (+75 deg around +Z Left, -75 deg Right).
            ang_l = np.concatenate([np.full(10, -math.radians(88.0)), np.linspace(-math.radians(88.0), math.radians(78.0), 4), np.full(10, math.radians(78.0))])
            poses[:, 16, 2] = ang_l
            poses[:, 17, 2] = -ang_l
            clip = {"poses": poses.astype(np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}

            world, payload = solve_wholebody_ik(clip, names, parents, rest, floor_z=0.0)
            model = _build_anatomical_rig_model(names, parents, rest, config=WholeBodyIKConfig())
            st = _project_world_to_state(model, world, clamp_limits=False)

            for r in ("LeftShoulder", "RightShoulder"):
                aj = model.active_joints[model.role_to_active[r]]
                elev_deg = np.degrees(st.scalar_q[:, aj.scalar_start])
                down_med = float(np.median(elev_deg[:8]))
                up_med = float(np.median(elev_deg[-8:]))
                self.assertLess(abs(down_med), 2.0, msg=f"a_pose={a_pose} {r} hanging down elev={down_med:.2f} deg")
                self.assertGreaterEqual(up_med, 15.0, msg=f"a_pose={a_pose} {r} overhead elev={up_med:.2f} deg (<15)")
                self.assertLessEqual(up_med, 26.0, msg=f"a_pose={a_pose} {r} overhead elev={up_med:.2f} deg (>26)")

            # Also verify A-pose arm actually reached overhead cleanly without being clipped by T-pose cone!
            bidx = model.bidx
            u_arm_up = world[-2, bidx["LeftForeArm"], :3, 3] - world[-2, bidx["LeftArm"], :3, 3]
            u_arm_up /= np.linalg.norm(u_arm_up)
            self.assertGreater(float(u_arm_up @ model.tgt_up), 0.90, msg=f"a_pose={a_pose} overhead arm was falsely clipped!")

    def test_head_neck_gaze_split_across_1_2_3_spine_rigs(self) -> None:
        """Turning world Head target 60 deg yaw distributes yaw smoothly Head > Neck > Spine2 > Spine on 1/2/3-spine rigs."""
        rigs = [
            ("3_spine", build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=0.0, naming="plain", include_fingers=False)),
            ("2_spine_vrm", _build_y_up_two_spine_vrm_rig()),
            ("1_spine", _build_one_spine_rig()),
        ]
        T = 10
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        # Turn Head +60 deg yaw around SMPL-H +Y (Up) while keeping torso rest-forward
        poses[:, 15, 1] = math.radians(60.0)
        clip = {"poses": poses.astype(np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}

        # Disable Spine/Spine1/Spine2/Neck orientation targets so gaze split is purely driven by Head + compliance!
        cfg = WholeBodyIKConfig(
            w_orient_spine=0.0,
            w_orient_chest=0.0,
            w_orient_neck=0.0,
            w_orient_head=6.0,
            enable_contacts=False,
            enable_clavicle_coupling=False,
        )
        for tag, (names, parents, rest) in rigs:
            world, payload = solve_wholebody_ik(clip, names, parents, rest, config=cfg)
            self.assertLess(payload["report"]["max_joint_limit_violation_deg"], 1e-3)
            self.assertLess(payload["report"]["mean_head_orient_err_deg"], 5.0, msg=f"{tag} head err too high")

            model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
            st = _project_world_to_state(model, world, clamp_limits=False)
            yaws = {}
            for r in ("Spine", "Spine1", "Spine2", "Neck", "Head"):
                if r in model.role_to_active:
                    aj = model.active_joints[model.role_to_active[r]]
                    phi = so3_log(st.ball_R[T // 2, aj.ball_slot])
                    yaws[r] = math.degrees(float(phi[0]))  # e1 is axial yaw!

            # Verify strictly positive distributed yaw and monotonic hierarchy Head >= Neck > Spine
            self.assertGreater(yaws["Head"], 15.0, msg=f"{tag}: {yaws}")
            self.assertGreater(yaws["Neck"], 12.0, msg=f"{tag}: {yaws}")
            self.assertGreater(yaws["Head"], yaws["Neck"] * 0.9, msg=f"{tag}: {yaws}")
            self.assertGreater(yaws["Neck"], yaws["Spine"], msg=f"{tag}: {yaws}")
            if "Spine2" in yaws:
                self.assertGreater(yaws["Spine2"], yaws["Spine"], msg=f"{tag}: {yaws}")
            self.assertGreater(sum(yaws.values()), 52.0, msg=f"{tag}: total yaw too small {yaws}")

        # Also test active 3D gaze_target LookAtTask mode
        names, parents, rest = rigs[0][1]
        bidx = resolve_humanoid_bones(names)
        head_p = rest[bidx["Head"], :3, 3]
        # Target 2 m forward (-Y) and 1.5 m left (+X) -> ~37 deg left yaw
        gaze_pt = head_p + np.array([1.5, -2.0, 0.2], dtype=np.float64)
        clip0 = {"poses": np.zeros((T, 52, 3), dtype=np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}
        world_g, _ = solve_wholebody_ik(clip0, names, parents, rest, gaze_target=gaze_pt)
        h_pos = world_g[T // 2, bidx["Head"], :3, 3]
        h_fwd_loc = rest[bidx["Head"], :3, :3].T @ np.array([0.0, -1.0, 0.0])
        h_fwd_w = world_g[T // 2, bidx["Head"], :3, :3] @ h_fwd_loc
        des_dir = (gaze_pt - h_pos) / np.linalg.norm(gaze_pt - h_pos)
        gaze_err_deg = math.degrees(math.acos(float(np.clip(np.dot(h_fwd_w, des_dir), -1.0, 1.0))))
        self.assertLess(gaze_err_deg, 6.0, msg=f"LookAtTask gaze err={gaze_err_deg:.2f} deg")

    def test_elbow_varus_strictly_zero_and_forearm_carries_pronation(self) -> None:
        """Elbow varus/valgus is identically 0.000 deg, and forearm carries majority of hand pronation."""
        names, parents, rest = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=0.0, naming="plain")
        T = 12
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        # Apply illegal elbow varus (Z-axis on LeftForeArm) + strong 80-deg hand pronation (X-axis on LeftHand)
        poses[:, 18, 2] = math.radians(35.0)  # illegal elbow varus!
        poses[:, 18, 1] = -math.radians(40.0)  # valid elbow flexion
        poses[:, 20, 0] = math.radians(80.0)  # strong axial hand twist (80 deg)
        clip = {"poses": poses.astype(np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}

        cfg = WholeBodyIKConfig(w_orient_forearm=0.5, w_orient_hand=5.0, enable_contacts=False)
        world, _ = solve_wholebody_ik(clip, names, parents, rest, config=cfg)

        model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
        loc = world_to_local_batch(world, parents)
        aj_fa = model.active_joints[model.role_to_active["LeftForeArm"]]
        aj_h = model.active_joints[model.role_to_active["LeftHand"]]

        # Verify elbow local rotation lies strictly in Rx(th1) @ Ry(th2) manifold => R_anat[0, 1] == 0 identically!
        R_anat_fa = np.einsum("ij,jk,tkl,lm->tim", aj_fa.A.T, model.rest_local_rot[aj_fa.bone_idx].T, loc[:, aj_fa.bone_idx, :3, :3], aj_fa.A)
        # In Rx(th1) @ Ry(th2), entry (0, 1) is strictly 0.0 (zero Z/varus rotation!)
        varus_sin = float(np.max(np.abs(R_anat_fa[:, 0, 1])))
        self.assertLess(math.degrees(math.asin(min(1.0, varus_sin))), 1e-6, msg=f"Non-zero elbow varus: {varus_sin}")

        # Verify forearm pronation carries majority (> 55%) of total 80-deg twist & wrist twist stays within +/-30 deg
        st = _project_world_to_state(model, world, clamp_limits=False)
        fa_pron_deg = abs(math.degrees(float(st.scalar_q[T // 2, aj_fa.scalar_start + 1])))
        tau_h, _, _, _ = swing_twist_and_jac(st.ball_R[T // 2, aj_h.ball_slot])
        hand_twist_deg = abs(math.degrees(float(tau_h)))
        self.assertLessEqual(hand_twist_deg, 30.05, msg=f"Wrist twist exceeded 30 deg: {hand_twist_deg:.2f}")
        self.assertGreater(fa_pron_deg, hand_twist_deg * 1.5, msg=f"Forearm ({fa_pron_deg:.1f}) should carry majority over wrist ({hand_twist_deg:.1f})")

    def test_pluggable_geometry_hook_seam(self) -> None:
        """Mock Stage-3 GeometryHook callbacks all execute and cleanly pull hand toward target / reduce hook energy."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=35.0, naming="plain")
        T = 10
        clip = {"poses": np.zeros((T, 52, 3), dtype=np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}
        bidx = resolve_humanoid_bones(names)
        bi_lh = bidx["LeftHand"]
        # Target LeftHand shifted 15 cm forward (-Y) and 10 cm up (+Z) from T-pose
        target_pt = rest[bi_lh, :3, 3] + np.array([0.0, -0.15, 0.25], dtype=np.float64)

        class _DummyGeometryHook:
            def __init__(self) -> None:
                self.pre_calls: list[int] = []
                self.energies: list[float] = []

            def axial_stiffness_scale(self) -> dict[str, float]:
                return {"Spine2": 4.0, "Head": 4.0}

            def pre_outer_pass(self, world_pos_all: np.ndarray, world_rot_all: np.ndarray, outer_iter: int) -> None:
                self.pre_calls.append(outer_iter)
                d = world_pos_all[:, bi_lh] - target_pt[None, :]
                self.energies.append(float(0.5 * np.mean(np.sum(d * d, axis=-1))))

            def frame_residuals(self, state: FKFrameState) -> list[tuple[np.ndarray, np.ndarray]]:
                w = 8.0
                r = w * (state.pos[bi_lh] - target_pt)
                J = w * state.point_jacobian(bi_lh, state.pos[bi_lh])
                return [(r, J)]

            def frame_penalties(self, state: FKFrameState) -> tuple[float, np.ndarray, np.ndarray] | None:
                # Quadratic barrier penalty pulling LeftHand toward target_pt
                w = 6.0
                diff = state.pos[bi_lh] - target_pt
                J = state.point_jacobian(bi_lh, state.pos[bi_lh])
                e = 0.5 * (w * w) * float(np.dot(diff, diff))
                g = (w * w) * (J.T @ diff)
                H = (w * w) * (J.T @ J)
                return e, g, H

            def frame_inequalities(self, state: FKFrameState) -> list[tuple[float, np.ndarray]]:
                # Require LeftHand Z >= target_pt[2] - 0.05
                z_min = target_pt[2] - 0.05
                g_val = z_min - float(state.pos[bi_lh, 2])
                J = state.point_jacobian(bi_lh, state.pos[bi_lh])
                return [(g_val, -J[2])]

        hook = _DummyGeometryHook()
        world_no_hook, _ = solve_wholebody_ik(clip, names, parents, rest, config=WholeBodyIKConfig(enable_contacts=False))
        world_hook, _ = solve_wholebody_ik(
            clip, names, parents, rest,
            geometry_hook=hook,
            config=WholeBodyIKConfig(enable_contacts=False, max_outer=3, max_inner=4),
        )
        self.assertGreaterEqual(len(hook.pre_calls), 1)
        err_no_hook = float(np.mean(np.linalg.norm(world_no_hook[:, bi_lh, :3, 3] - target_pt[None, :], axis=-1)))
        err_hook = float(np.mean(np.linalg.norm(world_hook[:, bi_lh, :3, 3] - target_pt[None, :], axis=-1)))
        self.assertLess(err_hook, err_no_hook * 0.35, msg=f"Hook failed to reduce hand error: {err_hook:.4f} vs {err_no_hook:.4f}")
        self.assertGreaterEqual(float(np.min(world_hook[:, bi_lh, 2, 3])), target_pt[2] - 0.06)

    def test_overlapping_window_stitching(self) -> None:
        """Clips longer than window_trigger stitch smoothly with zero seam pop and valid SE(3)."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=35.0, naming="plain")
        clip = make_synthetic_flowhmr_clip(frames=64, fps=30.0)
        cfg = WholeBodyIKConfig(window_trigger=40, window_size=36, window_overlap=12)
        world, payload = solve_wholebody_ik(clip, names, parents, rest, config=cfg)
        self.assertEqual(world.shape, (64, len(names), 4, 4))
        self.assertGreaterEqual(payload["report"]["windows_used"], 2)
        sm = check_smoothness(world, names)
        self.assertLess(sm["max_limb_jump_deg"], 25.0, msg=f"Seam jump detected: {sm}")
        np.testing.assert_allclose(np.linalg.det(world[:, :, :3, :3]), 1.0, atol=1e-7)

    def test_fingers_and_unmapped_secondary_bones_replay_cleanly(self) -> None:
        """All 30 calibrated finger bones (raw & SG5-smoothed) and unmapped secondary chains replay onto solved parents."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=30.0, naming="plain", include_fingers=True)
        head_idx = names.index("Head")
        hair_rest = rest[head_idx].copy()
        hair_rest[:3, 3] += np.array([0.0, 0.08, 0.12], dtype=np.float64)
        names.append("HairPonytail_01")
        parents.append(head_idx)
        rest = np.concatenate([rest, hair_rest[None]], axis=0)
        hair_idx = len(names) - 1

        clip = make_synthetic_flowhmr_clip(frames=20, fps=30.0)
        from reachkit.retarget import retarget_smplh_to_rig

        # 1) Unsmoothed finger mode matches smooth_window=0 FK verbatim
        world_ik_raw, _ = solve_wholebody_ik(
            clip, names, parents, rest, include_hands=True, config=WholeBodyIKConfig(smooth_fingers=False)
        )
        world_fk_raw, _ = retarget_smplh_to_rig(clip, names, parents, rest, include_hands=True, smooth_window=0)
        loc_ik_raw = world_to_local_batch(world_ik_raw, parents)
        loc_fk_raw = world_to_local_batch(world_fk_raw, parents)
        for f_name in ("LeftHandIndex1", "LeftHandMiddle2", "RightHandIndex1", "RightHandThumb2"):
            fi = names.index(f_name)
            np.testing.assert_allclose(loc_ik_raw[:, fi, :3, :3], loc_fk_raw[:, fi, :3, :3], atol=1e-6)

        # 2) Default smooth_fingers=True matches Stage-1 smooth_window=5 SG5 finger smoothing verbatim
        world_ik_sm, _ = solve_wholebody_ik(clip, names, parents, rest, include_hands=True)
        world_fk_sm, _ = retarget_smplh_to_rig(clip, names, parents, rest, include_hands=True, smooth_window=5)
        loc_ik_sm = world_to_local_batch(world_ik_sm, parents)
        loc_fk_sm = world_to_local_batch(world_fk_sm, parents)
        rest_loc = world_to_local_batch(rest[None], parents)[0]
        for f_name in ("LeftHandIndex1", "LeftHandMiddle2", "RightHandIndex1", "RightHandThumb2"):
            fi = names.index(f_name)
            np.testing.assert_allclose(loc_ik_sm[:, fi, :3, :3], loc_fk_sm[:, fi, :3, :3], atol=1e-6)

        # Unmapped secondary hair bone preserves exact rest-relative local transform on top of solved Head!
        np.testing.assert_allclose(loc_ik_sm[:, hair_idx], np.repeat(rest_loc[None, hair_idx], len(world_ik_sm), axis=0), atol=1e-9)

    def test_palm_forward_rig_zero_wrist_saturation_default_config(self) -> None:
        """On a palm-forward rig (`build_chibi_humanoid_rig()`) under default config, wrists do NOT saturate at 30 deg."""
        names, parents, rest = build_chibi_humanoid_rig()
        T = 20
        t = np.linspace(0.0, 1.0, T, dtype=np.float64)
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        # Include zero pose at start + gentle arm lift & elbow bend + mild hand turn
        poses[:, 16, 2] = 0.25 * np.sin(math.pi * t)
        poses[:, 17, 2] = -0.25 * np.sin(math.pi * t)
        poses[:, 18, 1] = -0.45 * np.sin(math.pi * t)
        poses[:, 19, 1] = +0.45 * np.sin(math.pi * t)
        poses[:, 20, 0] = 0.20 * np.sin(2.0 * math.pi * t)
        poses[:, 21, 0] = -0.20 * np.sin(2.0 * math.pi * t)
        clip = {
            "poses": poses.astype(np.float32),
            "trans": np.zeros((T, 3), dtype=np.float32),
            "mocap_framerate": np.float32(30.0),
        }

        cfg = WholeBodyIKConfig()  # Default config!
        world, payload = solve_wholebody_ik(clip, names, parents, rest, config=cfg)
        model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
        prep = _compute_smplh_targets_and_warmstart(
            clip, model, bone_map=None, keep_global_xy=True, include_hands=True,
            smooth_fingers=True, floor_z=0.0, ground_mode="flat", smplh_model_path=None, rest_tails=None,
        )
        st = _project_world_to_state(model, world, clamp_limits=False)
        loc = world_to_local_batch(world, parents)

        for side in ("Left", "Right"):
            aj_fa = model.active_joints[model.role_to_active[f"{side}ForeArm"]]
            aj_h = model.active_joints[model.role_to_active[f"{side}Hand"]]
            tau_h, _, _, _ = swing_twist_and_jac(st.ball_R[:, aj_h.ball_slot])
            max_twist_deg = float(np.max(np.abs(np.degrees(tau_h))))
            self.assertLess(max_twist_deg, 15.0, msg=f"{side}Hand wrist twist saturated: {max_twist_deg:.2f} deg")

            # ForeArm & Hand world orientation errors < 3 deg
            for role, aj in ((f"{side}ForeArm", aj_fa), (f"{side}Hand", aj_h)):
                phi = so3_log(np.einsum("tij,tkj->tik", world[:, aj.bone_idx, :3, :3], prep["target_R"][:, aj.active_idx]))
                mean_err = float(np.mean(np.degrees(np.linalg.norm(phi, axis=-1))))
                self.assertLess(mean_err, 3.0, msg=f"{role} orient err={mean_err:.2f} deg (>= 3 deg)")

            # Elbow varus strictly 0.000 deg
            R_anat_fa = np.einsum(
                "ij,jk,tkl,lm->tim",
                aj_fa.A.T,
                model.rest_local_rot[aj_fa.bone_idx].T,
                loc[:, aj_fa.bone_idx, :3, :3],
                aj_fa.A,
            )
            varus_deg = math.degrees(math.asin(min(1.0, float(np.max(np.abs(R_anat_fa[:, 0, 1]))))))
            self.assertLess(varus_deg, 1e-6, msg=f"{side}ForeArm varus={varus_deg:.6f} deg")

    def test_windowed_geometry_hook_global_frame_indices(self) -> None:
        """Windowed solves pass exact global frame indices (0..T-1) into FKFrameState.t and frame_offset into pre_outer_pass."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=30.0, naming="plain", include_fingers=False)
        T = 140
        clip = make_synthetic_flowhmr_clip(frames=T, fps=30.0)

        class _IndexRecorderHook:
            def __init__(self) -> None:
                self.seen_frames: set[int] = set()
                self.pre_offsets: list[int] = []

            def pre_outer_pass(self, world_pos_all: np.ndarray, world_rot_all: np.ndarray, outer_iter: int, frame_offset: int = 0) -> None:
                if outer_iter == 0:
                    self.pre_offsets.append(frame_offset)

            def frame_residuals(self, state: FKFrameState) -> list[tuple[np.ndarray, np.ndarray]]:
                self.seen_frames.add(state.t)
                return []

        hook = _IndexRecorderHook()
        cfg = WholeBodyIKConfig(
            window_trigger=80, window_size=60, window_overlap=20,
            max_outer=1, max_inner=1, enable_contacts=False,
        )
        world, payload = solve_wholebody_ik(clip, names, parents, rest, geometry_hook=hook, config=cfg)
        self.assertEqual(len(world), T)
        self.assertEqual(payload["report"]["windows_used"], 3)
        self.assertEqual(hook.pre_offsets, [0, 40, 80])
        self.assertEqual(hook.seen_frames, set(range(T)))

    def test_fps_consistent_dt_scaling(self) -> None:
        """Velocity/acceleration temporal smoothing scales cleanly with fps (fps=60 differs appropriately from fps=30)."""
        names, parents, rest = build_diverse_rig(scale=1.0, facing="-Y", a_pose_deg=0.0, naming="plain", include_fingers=False)
        T = 20
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        # Sharp 1-frame arm impulse in the middle
        poses[T // 2, 16, 2] = 0.60
        clip30 = {"poses": poses.astype(np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}
        clip60 = {"poses": poses.astype(np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(60.0)}

        cfg = WholeBodyIKConfig(enable_contacts=False, enable_clavicle_coupling=False, w_acc=0.25, w_vel=0.20)
        w30, _ = solve_wholebody_ik(clip30, names, parents, rest, config=cfg)
        w60, _ = solve_wholebody_ik(clip60, names, parents, rest, config=cfg)

        bi_la = names.index("LeftArm")
        # At 60 fps, the same 1-frame discrete impulse implies 2x velocity & 4x acceleration => stronger damping!
        peak30 = float(np.linalg.norm(so3_log(w30[T // 2, bi_la, :3, :3] @ w30[0, bi_la, :3, :3].T)))
        peak60 = float(np.linalg.norm(so3_log(w60[T // 2, bi_la, :3, :3] @ w60[0, bi_la, :3, :3].T)))
        self.assertLess(peak60, peak30 - 0.02, msg=f"fps=60 ({peak60:.4f}) did not damp impulse more than fps=30 ({peak30:.4f})")

    def test_resampled_24fps_preserves_zero_elbow_varus_and_accurate_telemetry(self) -> None:
        """Resampling 30 -> 24 fps preserves 0.000 deg elbow varus, 0.0 deg limit violation, and accurate final telemetry."""
        names, parents, rest = build_chibi_humanoid_rig()
        clip = make_synthetic_flowhmr_clip(frames=45, fps=30.0)
        world24, payload24 = solve_wholebody_ik(clip, names, parents, rest, target_fps=24.0, floor_z=0.0)
        rep = payload24["report"]
        self.assertEqual(rep["out_fps"], 24.0)
        self.assertLess(rep["max_joint_limit_violation_deg"], 1e-3)

        model = _build_anatomical_rig_model(names, parents, rest, config=WholeBodyIKConfig())
        loc24 = world_to_local_batch(world24, parents)
        for side in ("Left", "Right"):
            aj_fa = model.active_joints[model.role_to_active[f"{side}ForeArm"]]
            R_anat_fa = np.einsum(
                "ij,jk,tkl,lm->tim",
                aj_fa.A.T,
                model.rest_local_rot[aj_fa.bone_idx].T,
                loc24[:, aj_fa.bone_idx, :3, :3],
                aj_fa.A,
            )
            varus_deg = math.degrees(math.asin(min(1.0, float(np.max(np.abs(R_anat_fa[:, 0, 1]))))))
            self.assertLess(varus_deg, 1e-6, msg=f"24fps {side}ForeArm varus={varus_deg:.6f} deg")

        # Verify reported max_floor_penetration_mm matches exact measured floor penetration on returned 24fps world!
        pen_meas = 0.0
        for sp in model.sole_points:
            p_s = world24[:, sp.bone_idx, :3, 3] + np.einsum("tij,j->ti", world24[:, sp.bone_idx, :3, :3], sp.local_offset)
            pen_meas = max(pen_meas, float(np.max(np.maximum(0.0, -(p_s @ model.tgt_up)))) * 1000.0)
        self.assertAlmostEqual(rep["max_floor_penetration_mm"], round(pen_meas, 3), delta=0.01)

    def test_geometry_hook_full_skeleton_se3_and_finger_jacobian(self) -> None:
        """When GeometryHook is active, ALL J bones (including fingers & secondary hair/skirt) are valid SE(3) with exact finger point_jacobian."""
        names, parents, rest = build_chibi_humanoid_rig()
        # Add 36 extra synthetic secondary bones (hair, ears, skirt) to match an 88-bone production rig!
        head_idx = names.index("mixamorig:Head")
        hips_idx = names.index("mixamorig:Hips")
        extra_rest = []
        for k in range(36):
            parent_b = head_idx if k < 18 else hips_idx
            m = rest[parent_b].copy()
            m[:3, 3] += np.array([0.02 * (k % 3), 0.03 * ((k % 5) - 2), 0.04 * (1 if k < 18 else -1)], dtype=np.float64)
            names.append(f"SecondaryChain_{k:02d}")
            parents.append(parent_b)
            extra_rest.append(m)
        rest = np.concatenate([rest, np.stack(extra_rest, axis=0)], axis=0)
        self.assertEqual(len(names), 88)

        T = 8
        clip = make_synthetic_flowhmr_clip(frames=T, fps=30.0)
        finger_bi = names.index("mixamorig:LeftHandIndex3")
        hair_bi = names.index("SecondaryChain_05")
        checked = {"pre": 0, "res": 0}

        class _FullSkeletonAuditHook:
            def pre_outer_pass(self, world_pos_all: np.ndarray, world_rot_all: np.ndarray, outer_iter: int, frame_offset: int = 0) -> None:
                _ = (outer_iter, frame_offset)
                assert world_pos_all.shape == (T, 88, 3)
                assert world_rot_all.shape == (T, 88, 3, 3)
                assert np.isfinite(world_pos_all).all()
                assert np.isfinite(world_rot_all).all()
                dets = np.linalg.det(world_rot_all)
                np.testing.assert_allclose(dets, 1.0, atol=1e-9)
                rtr = np.matmul(world_rot_all.transpose(0, 1, 3, 2), world_rot_all)
                np.testing.assert_allclose(rtr, np.broadcast_to(np.eye(3), rtr.shape), atol=1e-9)
                checked["pre"] += 1

            def frame_residuals(self, state: FKFrameState) -> list[tuple[np.ndarray, np.ndarray]]:
                assert state.pos.shape == (88, 3)
                assert state.rot.shape == (88, 3, 3)
                assert np.isfinite(state.pos).all()
                assert np.isfinite(state.rot).all()
                np.testing.assert_allclose(np.linalg.det(state.rot), 1.0, atol=1e-9)
                # Finger & secondary bone positions are finite and distinct from parent origin
                assert float(np.linalg.norm(state.pos[finger_bi] - state.pos[state.bidx["LeftHand"]])) > 0.03
                assert float(np.linalg.norm(state.pos[hair_bi] - state.pos[head_idx])) > 0.01
                checked["res"] += 1
                return []

        cfg = WholeBodyIKConfig(max_outer=1, max_inner=1, enable_contacts=False)
        solve_wholebody_ik(clip, names, parents, rest, geometry_hook=_FullSkeletonAuditHook(), config=cfg)
        self.assertGreaterEqual(checked["pre"], 1)
        self.assertGreaterEqual(checked["res"], T)

        # Verify finger point_jacobian matches central FD to < 1e-6!
        model = _build_anatomical_rig_model(names, parents, rest, config=cfg)
        prep = _compute_smplh_targets_and_warmstart(
            clip, model, bone_map=None, keep_global_xy=True, include_hands=True,
            smooth_fingers=True, floor_z=0.0, ground_mode="flat", smplh_model_path=None, rest_tails=None,
        )
        wloc = prep["warm_local"][:2].copy()
        st = _make_perturbed_state(model, T=2, seed=71)
        pos, rot, S_w = _compute_fk_batch(model, st, warm_local=wloc)
        fstate = FKFrameState(t=0, pos=pos[0], rot=rot[0], bidx=model.bidx, nv=model.nv, _model=model, _S_w=S_w[0])
        Jp_ana = fstate.point_jacobian(finger_bi, pos[0, finger_bi])
        eps = 1e-7
        Jp_fd = np.zeros((3, model.nv))
        for col in range(model.nv):
            dq = np.zeros((2, model.nv))
            dq[0, col] = eps
            pp, _, _ = _compute_fk_batch(model, _state_retract(model, st, dq.ravel()), warm_local=wloc)
            pm, _, _ = _compute_fk_batch(model, _state_retract(model, st, (-dq).ravel()), warm_local=wloc)
            Jp_fd[:, col] = (pp[0, finger_bi] - pm[0, finger_bi]) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(Jp_ana - Jp_fd))), 1e-6)

    def test_palm_forward_forearm_pronation_sweep_no_branch_flip(self) -> None:
        """Sweeping SMPL-H forearm axial twist 0 -> +115 deg on a palm-forward rig crosses +180 deg bind angle with zero branch flip."""
        names, parents, rest = build_chibi_humanoid_rig()
        T = 30
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        # In SMPL-H (+X Left, +Y Up, +Z Fwd): LeftForeArm extends along +X, RightForeArm along -X.
        # Sweep axial pronation smoothly from 0 deg -> +115 deg (crosses +180 deg relative to +90 deg palm-forward bind!).
        sweep = np.linspace(0.0, math.radians(115.0), T)
        poses[:, 18, 0] = sweep
        poses[:, 19, 0] = -sweep
        poses[:, 20, 0] = 0.0
        poses[:, 21, 0] = 0.0
        clip = {"poses": poses.astype(np.float32), "trans": np.zeros((T, 3), dtype=np.float32), "mocap_framerate": np.float32(30.0)}

        world, payload = solve_wholebody_ik(clip, names, parents, rest, config=WholeBodyIKConfig(enable_contacts=False))
        self.assertLess(payload["report"]["max_joint_limit_violation_deg"], 1e-3)

        model = _build_anatomical_rig_model(names, parents, rest, config=WholeBodyIKConfig())
        st = _project_world_to_state(model, world, clamp_limits=False)
        for side in ("Left", "Right"):
            aj_fa = model.active_joints[model.role_to_active[f"{side}ForeArm"]]
            th2_deg = np.degrees(st.scalar_q[:, aj_fa.scalar_start + 1])
            max_step = float(np.max(np.abs(np.diff(th2_deg))))
            self.assertLess(max_step, 10.0, msg=f"{side}ForeArm branch-cut flip detected: max_step={max_step:.2f} deg, th2={np.round(th2_deg, 1)}")
            # Verify world bone single-frame angular step is smooth too (no 210 deg jump!)
            Rs = world[:, aj_fa.bone_idx, :3, :3]
            w_steps = [math.degrees(float(np.linalg.norm(so3_log(Rs[f] @ Rs[f - 1].T)))) for f in range(1, T)]
            self.assertLess(max(w_steps), 10.0, msg=f"{side}ForeArm world jump={max(w_steps):.2f} deg")

    def test_windowed_overlap_zero_skate_and_deduplicated_segments(self) -> None:
        """Overlapping windows pin overlap-spanning foothold anchors (<2.5 mm skate, <1.5 mm floor pen) and zero duplicate segments."""
        names, parents, rest = build_chibi_humanoid_rig()
        T, fps = 140, 30.0
        t = np.arange(T, dtype=np.float64) / fps
        # Slow stride period (~2.0 s) so stances explicitly span the window overlaps [36..60] and [72..96]!
        phase = 2.0 * math.pi * 0.55 * t
        poses = np.zeros((T, 52, 3), dtype=np.float64)
        trans = np.zeros((T, 3), dtype=np.float64)
        trans[:, 2] = 0.45 * t + 0.018 * np.sin(3.0 * phase)
        trans[:, 0] = 0.025 * np.sin(phase)
        trans[:, 1] = 0.90 + 0.015 * np.abs(np.cos(phase))
        poses[:, 1, 0] = -0.28 * np.sin(phase)
        poses[:, 2, 0] = +0.28 * np.sin(phase)
        poses[:, 4, 0] = 0.50 * np.maximum(0.0, np.sin(phase))
        poses[:, 5, 0] = 0.50 * np.maximum(0.0, -np.sin(phase))
        fc = np.zeros((T, 4), dtype=np.float32)
        l_st = np.sin(phase) <= 0.15
        r_st = np.sin(phase) >= -0.15
        fc[l_st, 0] = 1.0
        fc[l_st, 1] = 1.0
        fc[r_st, 2] = 1.0
        fc[r_st, 3] = 1.0
        clip = {"poses": poses.astype(np.float32), "trans": trans.astype(np.float32), "foot_contacts": fc, "mocap_framerate": np.float32(fps)}

        _, payload_single = solve_wholebody_ik(clip, names, parents, rest, config=WholeBodyIKConfig(window_trigger=200))
        cfg_win = WholeBodyIKConfig(window_trigger=80, window_size=60, window_overlap=24)
        world_win, payload_win = solve_wholebody_ik(clip, names, parents, rest, config=cfg_win)
        rep_win = payload_win["report"]

        self.assertGreaterEqual(rep_win["windows_used"], 3)
        self.assertEqual(
            rep_win["stance_segments"],
            payload_single["report"]["stance_segments"],
            msg=f"Duplicate stance segments: windowed={rep_win['stance_segments']} vs single={payload_single['report']['stance_segments']}",
        )
        self.assertLess(rep_win["max_locked_foot_skate_mm"], 2.5, msg=f"Window overlap skate too high: {rep_win}")
        self.assertLess(rep_win["max_floor_penetration_mm"], 1.5, msg=f"Window overlap floor pen too high: {rep_win}")
        self.assertLess(rep_win["max_joint_limit_violation_deg"], 1e-3)
        np.testing.assert_allclose(np.linalg.det(world_win[:, :, :3, :3]), 1.0, atol=1e-7)

    def test_pre_outer_pass_internal_typeerror_invoked_once(self) -> None:
        """Internal TypeError inside pre_outer_pass propagates immediately without double-invocation; legacy 3-arg hooks still work."""
        names, parents, rest = build_diverse_rig(scale=0.95, facing="-Y", a_pose_deg=0.0, naming="plain", include_fingers=False)
        clip = make_synthetic_flowhmr_clip(frames=10, fps=30.0)
        cfg = WholeBodyIKConfig(max_outer=1, max_inner=1, enable_contacts=False)

        class _BuggyHook:
            def __init__(self) -> None:
                self.calls = 0

            def pre_outer_pass(self, pos: np.ndarray, rot: np.ndarray, outer_iter: int, frame_offset: int = 0) -> None:
                _ = (pos, rot, outer_iter, frame_offset)
                self.calls += 1
                raise TypeError("deliberate internal hook bug")

        buggy = _BuggyHook()
        with self.assertRaisesRegex(TypeError, "deliberate internal hook bug"):
            solve_wholebody_ik(clip, names, parents, rest, geometry_hook=buggy, config=cfg)
        self.assertEqual(buggy.calls, 1, msg="Buggy pre_outer_pass was invoked more than once!")

        class _LegacyThreeArgHook:
            def __init__(self) -> None:
                self.calls = 0

            def pre_outer_pass(self, pos: np.ndarray, rot: np.ndarray, outer_iter: int) -> None:
                _ = (pos, rot, outer_iter)
                self.calls += 1

        legacy = _LegacyThreeArgHook()
        solve_wholebody_ik(clip, names, parents, rest, geometry_hook=legacy, config=cfg)
        self.assertEqual(legacy.calls, 1)


class TestPerformanceBenchmark(unittest.TestCase):
    """Self-contained 200-frame CPU benchmark on `build_chibi_humanoid_rig()` (zero external files)."""

    def test_benchmark_200_frames_synthetic_chibi(self) -> None:
        names, parents, rest = build_chibi_humanoid_rig()
        T_bench, fps = 200, 30.0
        t = np.arange(T_bench, dtype=np.float64) / fps
        phase = 2.0 * math.pi * 1.1 * t

        poses = np.zeros((T_bench, 52, 3), dtype=np.float64)
        trans = np.zeros((T_bench, 3), dtype=np.float64)
        # Forward walk + gentle sway + noise on trans to exercise floating foothold locks
        trans[:, 2] = 0.55 * t + 0.015 * np.sin(2.0 * phase)
        trans[:, 0] = 0.03 * np.sin(phase)
        trans[:, 1] = 0.90 + 0.018 * np.abs(np.cos(phase))

        # Torso groove, head yaw turns, overhead arm raises, elbows, and walking legs
        poses[:, 0, 1] = 0.14 * np.sin(0.5 * phase)
        poses[:, 9, 1] = 0.12 * np.sin(0.75 * phase)
        poses[:, 15, 1] = 0.45 * np.sin(0.5 * phase)
        poses[:, 16, 2] = -0.55 + 1.55 * (0.5 + 0.5 * np.sin(0.45 * phase))
        poses[:, 17, 2] = +0.55 - 1.55 * (0.5 + 0.5 * np.cos(0.45 * phase))
        poses[:, 18, 1] = -0.55 * (0.5 + 0.5 * np.sin(0.8 * phase))
        poses[:, 19, 1] = +0.55 * (0.5 + 0.5 * np.cos(0.8 * phase))
        poses[:, 1, 0] = -0.30 * np.sin(phase)
        poses[:, 2, 0] = +0.30 * np.sin(phase)
        poses[:, 4, 0] = 0.55 * np.maximum(0.0, np.sin(phase))
        poses[:, 5, 0] = 0.55 * np.maximum(0.0, -np.sin(phase))
        poses[:, 22, 2] = -0.45 * (0.5 + 0.5 * np.sin(phase))
        poses[:, 37, 2] = +0.45 * (0.5 + 0.5 * np.cos(phase))

        # Alternating FlowHMR foot_contacts [L_heel, L_toe, R_heel, R_toe]
        fc = np.zeros((T_bench, 4), dtype=np.float32)
        l_stance = np.sin(phase) <= 0.12
        r_stance = np.sin(phase) >= -0.12
        fc[l_stance, 0] = 1.0
        fc[l_stance, 1] = 1.0
        fc[r_stance, 2] = 1.0
        fc[r_stance, 3] = 1.0

        flowhmr_200 = {
            "poses": poses.astype(np.float32),
            "trans": trans.astype(np.float32),
            "foot_contacts": fc,
            "mocap_framerate": np.float32(fps),
        }

        t0 = time.perf_counter()
        world, payload = solve_wholebody_ik(
            flowhmr_200,
            names,
            parents,
            rest,
            floor_z=0.0,
        )
        elapsed = time.perf_counter() - t0
        rep = payload["report"]
        sm = check_smoothness(world, names)

        print(
            f"\n[BENCHMARK 200f synthetic chibi]\n"
            f"  wall_time_s                : {elapsed:.3f} s (report: {rep['wall_time_s']} s)\n"
            f"  outer / total LM iters     : {rep['outer_iterations']} / {rep['iterations']} (nv={rep['nv']})\n"
            f"  initial -> final cost      : {rep['initial_cost']} -> {rep['final_cost']}\n"
            f"  max_joint_limit_viol_deg   : {rep['max_joint_limit_violation_deg']} deg\n"
            f"  max_floor_penetration_mm   : {rep['max_floor_penetration_mm']} mm\n"
            f"  max_locked_foot_skate_mm   : {rep['max_locked_foot_skate_mm']} mm ({rep['stance_segments']} segments)\n"
            f"  clavicle_elev_range_deg    : {rep['clavicle_elevation_range_deg']} deg\n"
            f"  mean_head_orient_err_deg   : {rep['mean_head_orient_err_deg']} deg\n"
            f"  smoothness                 : {sm}"
        )

        self.assertEqual(world.shape, (T_bench, len(names), 4, 4))
        self.assertTrue(np.isfinite(world).all())
        np.testing.assert_allclose(np.linalg.det(world[:, :, :3, :3]), 1.0, atol=1e-7)
        self.assertLess(elapsed, 4.0, msg=f"Benchmark exceeded 4.0 s CPU budget: {elapsed:.3f} s")
        self.assertGreater(rep["stance_segments"], 4)
        self.assertLess(rep["max_joint_limit_violation_deg"], 0.01)
        self.assertLess(rep["max_floor_penetration_mm"], 2.0)
        self.assertLess(rep["max_locked_foot_skate_mm"], 5.0)
        self.assertGreater(rep["clavicle_elevation_range_deg"][1], 12.0)
        self.assertLess(rep["mean_head_orient_err_deg"], 3.0)


if __name__ == "__main__":
    unittest.main()
