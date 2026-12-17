# Whole-Body Differential IK & Humanoid Retargeting: Source-Level Audit & Unified Solver Design for REACH

**Target context:** `projects/REACH` (`reachkit/retarget.py`, `reachkit/kinematics.py`, `reachkit/contacts.py`, `reachkit/intent.py`, `reachkit/skeleton.py`), canonical representation `(T, J, 4, 4)` world/local `SE(3)` transforms, pure `numpy>=1.26` + `scipy>=1.11` core (`pyproject.toml:13`), operating on arbitrary `.glb`/`.fbx` humanoid rigs (22–65 bones, any rest facing, T-pose or A-pose, 1–3 spine bones, arbitrary bone rest roll) **without** MuJoCo XML or URDF conversion.

---

## 1. Source-Code Audit of Reference Systems

### 1.1 Comparative Summary

| System | Primary Source Inspected | Variables & Parameterization | Posture Reference | Contact / Foot Locking | Temporal Smoothness | Joint & Geom Limits | Backend & Measured/Reported Cost |
|---|---|---|---|---|---|---|---|
| **GMR** (`YanjieZe/GMR`) | `general_motion_retargeting/motion_retarget.py`, `neck_retarget.py`, `ik_configs/*.json`, `utils/smpl.py` | MuJoCo `qpos` (7D free root + 1-DoF hinges); frame-by-frame sequential warm-start | **2-stage `FrameTask`**: Stage 1 = orient on all 14 links + pos on pelvis/feet; Stage 2 = adds pos on limbs, raises foot rot to 50 | **None** (optional naive per-frame vertical shift `offset_human_data_to_ground` with `0.1 m` offset) | **None** (implicit warm-start; optional `VelocityLimit(3π)` off by default) | `mink.ConfigurationLimit` (1-DoF box); no self-collision | `mink` + `daqp` QP, `damping=0.5`, up to 10 iter/stage/frame; ~30–60 fps but high skate (`29%`) & jitter (`361 m/s³`) |
| **mink** (`kevinzakka/mink`) | `src/mink/solve_ik.py`, `configuration.py`, `tasks/*.py`, `limits/*.py`, `lie/{base,so3,se3}.py`, `elastic.py` | MuJoCo `MjModel`/`MjData`; tangent velocity $\Delta q = v\,\Delta t \in \mathbb{R}^{n_v}$ | `FrameTask` (body-frame `SE(3)` right-minus $\log(T^{-1}T^*)$), `RelativeFrameTask`, `LookAtTask`, `ComTask`, `PostureTask`, `DampingTask` | Via `FrameTask` or `Elastic` L1 equality constraints on foot frames | Single-step differential only (`DampingTask` $\frac{1}{2}\Delta q^T\Lambda^2\Delta q$, `VelocityLimit`) | `ConfigurationLimit` (hinge box + linearized isotropic ball cone), `CollisionAvoidanceLimit` (velocity damper) | `qpsolvers` (e.g. `daqp` / `proxqp`); sub-ms per single-frame step; tightly coupled to MuJoCo |
| **PyRoKi** (`chungmin99/pyroki`) | `examples/{09,10,11,12}_*_retargeting*.py`, `src/pyroki/costs.py`, `_residuals/{_residuals,_pose_residual_analytic_jac}.py`, `_robot.py` | Whole-clip URDF `var_joints` ($T\times n_{\text{act}}$), `SE3Var` root ($T$), shared $N_r\times N_r$ scale matrix, `OffsetVar` ($\mathbb{R}^3$) | **Keypoint-only** in retargeting examples: pairwise connected relative vectors + cosine direction + global keypoint align (no link `SO(3)`!) | Soft `floor_contact_cost` (heightmap projection + `R[2,2]-1`) + `skating_cost` ($c_t(p_t - p_{t-1})$) | First-order `q_t - q_{t-1}` (`w=0.2` body / `2.0` hand) + root `SE(3)` log diff (`w=1.0`); 5/7-pt stencils exist in core | Augmented Lagrangian (`kind="constraint_leq_zero"`) for 1-DoF joint limits; soft SDF capsule self/world collision | `jaxls` sparse LM + ALM over all $T$ frames jointly; requires URDF + JAX/XLA |
| **XRetarget** (`arXiv:2612.23821v1`, `SakuBorder/XRetarget`) | Full paper HTML/PDF `arxiv.org/html/2612.23821v1` §3–§4, `SakuBorder/XRetarget` (`assets/js/method.js`) | MuJoCo `q` over 180-frame windows (30-frame smoothstep/SLERP overlap) + boundary-fixed repair | **Calibration-relative link orientations only** ($\log(\bar{R}_i^T R_i(q)^T)$ on 14 links) + height-scaled root displacements | Transferred binary contact timing: ground height $p_j^z - g_T$ + **floating mean-centered sticking** $p_j^{xy}(t) - \bar{c}_{j,\mathcal{J}}$ | **Correction 2nd-difference** $\delta q_{t+1}-2\delta q_t+\delta q_{t-1}$ around per-frame IK init $q^{T,0}$ (preserves sharp motion!) | **Hard** SQP constraints with $\ell_1$ slacks: ground clearance, convex self-collision SDF, joint pos bounds, joint vel limits | MuJoCo + Clarabel conic SQP; **77.8 s median / 180-frame window** (single Xeon core); `1017/1020` valid transfers |

---

### 1.2 Exact Findings from Inspected Source Code

#### A. `YanjieZe/GMR` (branch `master`)
Inspected:
- `https://raw.githubusercontent.com/YanjieZe/GMR/master/general_motion_retargeting/motion_retarget.py`
- `https://raw.githubusercontent.com/YanjieZe/GMR/master/general_motion_retargeting/neck_retarget.py`
- `https://raw.githubusercontent.com/YanjieZe/GMR/master/general_motion_retargeting/kinematics_model.py`
- `https://raw.githubusercontent.com/YanjieZe/GMR/master/general_motion_retargeting/utils/smpl.py`
- `https://raw.githubusercontent.com/YanjieZe/GMR/master/general_motion_retargeting/ik_configs/{smplx_to_g1,smplx_to_h1_2,smplx_to_gr3,smplx_to_adam,smplx_to_hi,smplx_to_k1,smplx_to_tienkung}.json`

Key exact mechanisms:
1. **Non-uniform root-relative human scaling (`motion_retarget.py:66-75, 272-300`)**:
   Height ratio $r = h_{\text{actual}} / h_{\text{assumed}}$ (`1.8 m` default; SMPL-X height estimated as `1.66 + 0.1 * betas[0]` in `utils/smpl.py:45`). Each body $i$ gets a scaled ratio $s_i = r \cdot \text{human\_scale\_table}[i]$ (e.g., G1: `0.9` pelvis/spine3/legs, `0.8` arms):
   $$p_i^{\text{scaled}} = s_{\text{root}}\, p_{\text{root}} + s_i\,(p_i - p_{\text{root}})$$
   Offsets (`motion_retarget.py:302-322`) rotate first in body frame $R_i' = R_i R_{\text{off},i}$, then translate in the rotated frame $p_i' = p_i^{\text{scaled}} + R_i'(o_i - g)$. *(Code bug found at lines 159–161: `update_targets` applies only `pos_offsets1`/`rot_offsets1` to `human_data` before setting both `tasks1` and `tasks2` targets, silently ignoring `pos_offsets2`/`rot_offsets2`.)*
2. **Two-stage sequential differential IK (`motion_retarget.py:183-248`, `smplx_to_g1.json:27-469`)**:
   Runs `mink.solve_ik(..., solver="daqp", damping=0.5, limits=[ConfigurationLimit])` with `lm_damping=1.0` per `FrameTask`, `max_iter=10`, stopping when $\|e^{(k)}\|_2 - \|e^{(k+1)}\|_2 \le 0.001$:
   - **Stage 1 (`ik_match_table1`)**: Pure orientation (`rot=10`, `pos=0`) on all 11 non-anchor links (`hip`, `knee`, `torso_link`, `shoulder`, `elbow`, `wrist`), and strong position+orientation (`pos=100, rot=10`) ONLY on `pelvis` and `left_toe_link`/`right_toe_link` (`gr3` sets `torso_link` `rot=100` and feet `rot=50`).
   - **Stage 2 (`ik_match_table2`)**: Warm-started from Stage 1 `qpos`. Keeps `pelvis` `(100, 5)`, raises foot lock to `(pos=100, rot=50)`, and turns on limb positions `(pos=10, rot=5)` for hips/knees/shoulders/elbows/wrists while keeping `torso_link` orientation-only `(0, 10)`.
3. **Spine / Neck / Clavicle gaps**:
   - Across all 28 `ik_configs/*.json` scanned: **zero** configs map clavicles (`LeftShoulder`/`RightShoulder` in SMPL-H) or multi-segment spine (`Spine`/`Spine1`/`Spine2` collapse into one `spine3 -> torso_link`). Only 3 configs (`smplx_to_hi`, `smplx_to_k1`, `smplx_to_tienkung`) include a `head` frame (`pos=0, rot=10` in Stage 1).
   - `neck_retarget.py:22-62` computes `R_spine3.inv() * R_head`, converts to `xyz` Euler angles, and hard-maps `neck_yaw = -pitch`, `neck_pitch = roll` outside the IK loop.
4. **Foot locking & temporal failure mode**:
   No contact schedule, no foot sticking, no temporal objective. `offset_human_data_to_ground` (`motion_retarget.py:324-344`) simply shifts the lowest foot `z` to `0.1 m` every frame independently. In XRetarget Table 4 (`arXiv:2612.23821v1`), GMR on SMPL-X LAFAN1 exhibits `29.0%` foot skating duration (`122.4 cm/s` max speed), `0.56` contact F1, `9.1%` self-collision, and `361 m/s³` jitter.

#### B. `kevinzakka/mink` (branch `main`)
Inspected:
- `https://raw.githubusercontent.com/kevinzakka/mink/main/src/mink/{solve_ik,configuration,elastic}.py`
- `https://raw.githubusercontent.com/kevinzakka/mink/main/src/mink/tasks/{task,frame_task,relative_frame_task,posture_task,damping_task,look_at_task,com_task}.py`
- `https://raw.githubusercontent.com/kevinzakka/mink/main/src/mink/limits/{configuration_limit,velocity_limit,collision_avoidance_limit}.py`
- `https://raw.githubusercontent.com/kevinzakka/mink/main/src/mink/lie/{base,so3,se3}.py`

Key exact equations:
1. **QP Differential IK (`solve_ik.py:15-61, 187-305`)**:
   $$\min_{\Delta q \in \mathbb{R}^{n_v}} \; \frac{1}{2}\Delta q^T H \Delta q + c^T \Delta q \quad \text{s.t.} \quad G\Delta q \le h,\;\; A\Delta q = b, \qquad v = \frac{\Delta q}{\Delta t}$$
   Fused residual assembly (`solve_ik.py:46-55`, `tasks/task.py:141-148`): for each task $i$ with error $e_i(q)$, Jacobian $J_i(q)$, diagonal cost $W_i = \mathrm{diag}(w_i)$, gain $\alpha_i \in [0,1]$, and LM parameter $\lambda_{\text{LM},i} \ge 0$:
   $$\tilde{J}_i = W_i J_i, \quad \tilde{e}_i = -\alpha_i W_i e_i, \quad \mu_i = \lambda_{\text{LM},i}\,\|\tilde{e}_i\|_2^2$$
   $$H = \sum_i \tilde{J}_i^T \tilde{J}_i + \left(\lambda_{\text{global}} + \sum_i \mu_i\right) I_{n_v}, \qquad c = -\sum_i \tilde{J}_i^T \tilde{e}_i$$
   *(Smart detail: $\mu_i \propto \|\tilde{e}_i\|^2$ acts as adaptive error-proportional Levenberg-Marquardt damping that vanishes quadratically near feasible convergence and stabilizes infeasible targets.)*
2. **Exact $\ell_1$ Elastic Constraints (`elastic.py:11-95`, `solve_ik.py:135-185, 291-300`)**:
   For soft-hard equality rows $r_i = J_i\Delta q + \alpha e_i$ with penalty $\rho_i > 0$, `solve_ik` first solves with $r_i = 0$ as a hard equality. If all Lagrange multipliers satisfy $|\lambda_i| < \rho_i$, that solution is exact (1 QP). Otherwise it solves the slack-augmented QP over $x = [\Delta q; s]$ with split $p = 0.5$:
   $$\min_{\Delta q, s} \; \frac{1}{2}\Delta q^T\big(H + \rho_{\max} I_{n_v}\big)\Delta q + c^T\Delta q + \sum_i \rho_i^{1/2} s_i \quad \text{s.t.} \quad -s_i \le \rho_i^{1/2}(J_i\Delta q + \alpha e_i) \le s_i$$
   The extra trust region $\frac{1}{2}\rho_{\max}\|\Delta q\|^2$ prevents chatter at singularities when a component yields.
3. **`FrameTask` & `RelativeFrameTask` on $SE(3)$ (`frame_task.py:121-225`, `relative_frame_task.py:113-256`, `lie/base.py:124-171`)**:
   - Right-minus body twist error: $e(q) = T_{0f}^* \ominus T_{0f} = \log(T_{0f}^{-1} T_{0f}^*) \in \mathbb{R}^6$ (ordering `[v_x, v_y, v_z, ω_x, ω_y, ω_z]`).
   - Exact Jacobian: $J(q) = -\mathrm{Jlog}_6(E_f^{-1})\,{}_f J_{0f}$, where $E_f^{-1} = (T_{0f}^*)^{-1} T_{0f}$, $\mathrm{Jlog}(X) \equiv J_r^{-1}(\log X) = J_\ell^{-1}(-\log X)$, and body Jacobian ${}_f J_{0f} = \mathrm{Ad}(R_{0f}^T)\, J_{\text{world-aligned}}$ (`configuration.py:220-234`).
   - `RelativeFrameTask` (`relative_frame_task.py:155, 205-208`): $J(q) = -\mathrm{Jlog}_6(E_{rf}^{-1})\big({}_f J_{0f} - \mathrm{Ad}(T_{rf}^{-1})\,{}_r J_{0r}\big)$.
   - `SO3.ljacinv(phi)` (`lie/so3.py:237-268`): $J_\ell^{-1}(\phi) = I - \tfrac{1}{2}[\phi]_\times + \beta([\phi]_\times)^2$, with 4-term Taylor series $\beta = \tfrac{1}{12}(1 + \tfrac{\theta^2}{60}(1 + \tfrac{\theta^2}{42}(1 + \tfrac{\theta^2}{40})))$ for $\theta^2 < 10^{-2}$, and exact $\beta = (1 - \tfrac{\theta}{2}\cot\tfrac{\theta}{2})/\theta^2$ otherwise.
4. **`PostureTask`, `DampingTask`, `LookAtTask`, `ComTask`**:
   - `PostureTask` (`posture_task.py:107-160`): $e(q) = q \ominus q^*$ via `mj_differentiatePos` (free-joint dims zeroed); $J = I$ on hinges/slides and $J_r^{-1}(\phi)$ on ball joints (`SO3.rjacinv`).
   - `DampingTask` (`damping_task.py:11-67`): $e = 0$, $J = I$ on non-root DoFs $\Rightarrow \frac{1}{2}\Delta q^T \Lambda^2 \Delta q$.
   - `LookAtTask` (`look_at_task.py:14-195`): rank-2 gaze alignment $r = R^T(p^* - p)$, $\hat{d} = r/\|r\|$, $e = a - \hat{d}$, $J = \frac{1}{\|r\|}(I - \hat{d}\hat{d}^T)(J_v - [r]_\times J_\omega)$.
   - `ComTask` (`com_task.py:90-157`): $e = c(q) - c^*$, $J = \frac{1}{M}\sum_i m_i J_{p,i}$.
5. **`ConfigurationLimit` & `CollisionAvoidanceLimit`**:
   - `ConfigurationLimit` (`configuration_limit.py:134-183`): hinge/slide $\gamma(q_{\min} - q) \le \Delta q \le \gamma(q_{\max} - q)$ (`gain=0.95`); ball joint first-order isotropic angle bound $\hat{\phi}^T \Delta q_{\text{ball}} \le \gamma(\theta_{\max} - \|\phi\|)$ (cannot separate asymmetric swing vs twist!).
   - `CollisionAvoidanceLimit` (`collision_avoidance_limit.py:270-335`): for pairs with $d < d_{\text{detect}}$ (`0.05 m`), normal Jacobian $J_n = n^T(J_{p,2} - J_{p,1})$, inequality $-\operatorname{sgn}(d) J_n \Delta q \le \xi\max(0, d - d_{\min}) + \epsilon$ (`gain=0.85, d_min=0.005 m`).
6. **Tangent integration (`configuration.py:326-348`)**: MuJoCo `mj_integratePos` updates free-joint position in **world** $\mathbb{R}^3$ ($p \leftarrow p + \Delta p_w$) and orientation on **body** $SO(3)$ ($R \leftarrow R\exp([\Delta\omega_b]_\times)$) — i.e., direct product $\mathbb{R}^3 \times SO(3)$, NOT coupled $SE(3)$ exponential.

#### C. `chungmin99/pyroki` (branch `main`)
Inspected:
- `https://raw.githubusercontent.com/chungmin99/pyroki/main/examples/{09_hand_retargeting,10_humanoid_retargeting,11_hand_retargeting_fancy,12_humanoid_retargeting_fancy}.py`
- `https://raw.githubusercontent.com/chungmin99/pyroki/main/examples/retarget_helpers/_utils.py`
- `https://raw.githubusercontent.com/chungmin99/pyroki/main/src/pyroki/{costs,_robot}.py`
- `https://raw.githubusercontent.com/chungmin99/pyroki/main/src/pyroki/_residuals/{_residuals,_pose_residual_analytic_jac}.py`

Key exact mechanisms:
1. **Whole-trajectory sparse LM + Augmented Lagrangian (`12_humanoid_retargeting_fancy.py:424-511`, `costs.py:58-66`)**:
   Solves ALL $T$ timesteps jointly via `jaxls.LeastSquaresProblem(costs, variables).analyze().solve()`. Inequality limits (`limit_constraint`, `limit_velocity_constraint`, `world_collision_constraint`) are wrapped with `Cost.factory(kind="constraint_leq_zero")`, which `jaxls` enforces via Powell-Hestenes-Rockafellar **Augmented Lagrangian** iterations around sparse trust-region Levenberg-Marquardt.
2. **Exact residuals & tuned weights (`12_humanoid_retargeting_fancy.py:97-105, 199-493`)**:
   - `retargeting_cost` (`local_alignment=2.0`, hand: `10.0`): over direct kinematic chain pairs $M_{ij}$ (`create_conn_tree`), concatenates scaled vector difference $(\Delta p_{ij}^{\text{src}} - s_{ij} \Delta p_{ij}^{\text{tgt}})$ and cosine angle $1 - \langle \hat{\Delta p}_{ij}^{\text{src}}, \hat{\Delta p}_{ij}^{\text{tgt}} \rangle$, with shared scale matrix $S \in \mathbb{R}^{N_r\times N_r}$ regularized by `(S-1)*1.0`, `(S-S^T)*100.0`, `clip(-S, 0)*100.0`. **No link orientation residuals** in humanoid retargeting!
   - `pc_alignment_cost` (`global_alignment=1.0`): `(p_link - p_kp)`.
   - `floor_contact_cost` (`floor_contact=1.0`): `is_contact * (p_foot - p_proj)^2` + flat-foot `R_foot[2,2] - 1`. *(Note: squaring inside a least-squares residual produces a quartic cost with flat gradient near zero!)*
   - `skating_cost` (`foot_skating=1.0`): `is_contact[:-1] * (p_foot(t) - p_foot(t-1))`.
   - `root_smoothness` (`1.0` body / `2.0` hand): `log(T_t^{-1} T_{t-1})` on $SE(3)$ for humanoid, `p_t - p_{t-1}` for hand.
   - `smoothness_cost` (`0.2` body / `2.0` hand): `q_t - q_{t-1}`. (Core `_residuals.py:219-350` also provides 5-point central-difference velocity/acceleration and 7-point jerk stencils.)
   - `rest_cost`: `0.2` default, elevated $10\times$ to `2.0` on `left_hip_yaw`, `right_hip_yaw`, `waist_yaw` (`lines 174-179, 438-444`).
   - `self_collision_cost` (`margin=0.05, weight=2.0`) and `world_collision_cost` (`activation_dist=0.005, weight=1.0`).
   - `hand_retargeting_fancy.py:344-379`: object contact with deadzone margin `max(|p_obj - p_link| - 0.01, 0) * 5.0`.
3. **Analytic pose Jacobian (`_pose_residual_analytic_jac.py:157-258`)**:
   Computes $E = (T^*)^{-1} T_{\text{ee}}$, residual $\log(E)$, body Jacobian $J_{\text{body}} = [R_{\text{ee}}^T(\omega_j \times (p_{\text{ee}} - p_j) + v_j);\; R_{\text{ee}}^T \omega_j]$, and applies `pose_error.jlog() @ jac` directly (avoiding JAX autodiff overhead).

#### D. `XRetarget` (Du et al., Dec 2026, `arXiv:2612.23821v1`)
Inspected:
- Full LaTeX/HTML paper `https://arxiv.org/html/2612.23821v1` (and 10-page PDF `https://arxiv.org/pdf/2612.23821v1`)
- Project page & repo `https://github.com/SakuBorder/XRetarget` (`assets/js/method.js`, `index.html`)

Key exact equations & empirical ablations:
1. **Calibration-Relative Link Orientation Transfer (Eq. 1 & 5)**:
   Calibrate source $S$ and target $T$ in standing T-pose with world link orientations $C_i^S, C_i^T$ across 14 semantic links (pelvis, torso, head, upper/lower arms, hands, thighs, shins, feet):
   $$D_i(t) = R_i^S(t)(C_i^S)^T, \qquad \bar{R}_i^T(t) = D_i(t)\, C_i^T, \qquad r_i^{\text{rot}}(t) = \log\!\big(\bar{R}_i^T(t)\, R_i^T(q_t^T)^T\big)$$
   **Crucial empirical result (Table 2, 204 transfers across G1/H1-2/K1):**
   - Full XRetarget (orientations + contact timing, NO keypoint positions): **177/204 violation-free**, `4.26°` orient err, `9.3%` skate, `0.919` contact F1.
   - Variant (c) Positions only (under identical hard constraints): **0/204 violation-free**, `12.80°` orient err, `1.32%` ground pen, `0.99%` self-collision!
   - Variant (d) Orientations + Positions: drops to **18/204 violation-free**, worse orient err (`6.36°`), worse skate (`13.2%`).
   - Variant (e) Without foot support term: skate explodes `4.3×` (`9.3% -> 39.7%`), contact F1 collapses (`0.919 -> 0.690`).
   - **Takeaway for REACH:** Never put rigid scaled source keypoint positions on intermediate limbs into the trajectory objective! Use calibration-relative link orientations for posture, and use position targets ONLY where spatially grounded (feet on ground/props, explicit intent anchors, or root displacements).
2. **Height-Scaled Root Displacements (Eq. 3, §3.3)**:
   $$\bar{d}^T(t) = \frac{h_T}{h_S}\big(p_{\text{root}}^S(t+1) - p_{\text{root}}^S(t)\big)$$
   $E_{\text{root}}$ tracks frame-to-frame displacements $\bar{d}^T(t)$, penalizes root-translation second differences, and tracks absolute $\bar{p}_{\text{root}}^T(t)$ at **$10^{-6}\times$** displacement weight solely to prevent nullspace drift.
3. **Contact-Timing Transfer with Floating-Foothold Sticking (Eq. 6–7)**:
   Detect source sole contact frames $\mathcal{F}_j$ (from height + speed) and stationary sub-segments $\mathcal{J} \subseteq \mathcal{F}_j$. For target sole point $p_j(q_t)$ and ground height $g_T$:
   $$r_j^{\text{height}}(t) = p_j^z(q_t) - g_T \;\; (t \in \mathcal{F}_j), \qquad r_{j,\mathcal{J}}^{\text{stick}}(t) = p_j^{xy}(q_t) - \frac{1}{|\mathcal{J}|}\sum_{u\in\mathcal{J}} p_j^{xy}(q_u) \;\; (t \in \mathcal{J})$$
   Because the centroid depends on the optimized trajectory, footholds adapt naturally to the target's leg length while suppressing horizontal skating!
4. **Correction Smoothness Regularization (Eq. 8)**:
   With per-frame IK initialization $q^{T,0}_{1:N}$ and correction $\delta q_t = q_t^T \ominus q_t^{T,0}$ (root translation normalized by $h_T$, root orientation via $\log$):
   $$r^{\text{reg}}(t) = \delta q_{t+1} - 2\delta q_t + \delta q_{t-1}$$
   This forces constraint-driven corrections to be $C^2$-smooth without blurring authentic sharp source dynamics.
5. **Windowed SQP + Repair (§3.4, §4.1)**:
   180-frame windows with 30-frame smoothstep/SLERP overlaps, solved via MuJoCo + Clarabel conic SQP with $\ell_1$ slacks on linearized ground/self-collision/velocity constraints, plus local boundary-fixed repair (`55 -> 177` violation-free). **Bottleneck:** `77.8 s` median per 180-frame window on a single Xeon core.

---

## 2. Unified Whole-Body Solver Architecture for Arbitrary `.glb`/`.fbx` Rigs (Zero MuJoCo / Zero URDF)

### 2.1 Alignment with REACH's Canonical Representation
REACH represents any character rig with just `(names, parents, rest, rest_tails)` (`reachkit/retarget.py:152-168`, `reachkit/skeleton.py:129-248`):
- `rest: (J, 4, 4)` world bind poses $T_{j,0} = \begin{bmatrix} R_{j,0} & p_{j,0} \\ 0^T & 1 \end{bmatrix}$ and `rest_local = world_to_local_batch(rest[None], parents)[0]` giving $T_{p(j),j}^0 = (R_{p(j),j}^0, b_j)$.
- `detect_rest_basis(rest, bidx)` gives the exact right-handed orthonormal world rest triad $(\hat{l}_0, \hat{u}_0, \hat{f}_0)$ satisfying $\hat{l}_0 \times \hat{u}_0 = \hat{f}_0$, $\hat{u}_0 \times \hat{f}_0 = \hat{l}_0$, $\hat{f}_0 \times \hat{l}_0 = \hat{u}_0$ (works identically on `-Y`-facing Mixamo/Blender, `+X`-facing rigs, and `+Y`-up VRM/glTF rigs).
- **Decouple fingers from the body solve:** Only the $J_{\text{body}} \le 22$ active body bones (plus any unmapped intermediate bones along the root-to-end-effector chain treated as fixed/frozen offsets) enter the whole-body IK state. All 30 finger bones and secondary chains (hair, cape, accessories) replay cleanly on top of solved `LeftHand`/`RightHand`/parent transforms exactly as in `reachkit/kinref_bridge.py` and `reachkit/hands.py`.

### 2.2 Automatic Anatomical Joint Parameterization from `rest` Alone
Arbitrary `.glb`/`.fbx` rigs have arbitrary bone local rolls $R_{j,0}$. Rather than optimizing Euler angles in arbitrary bone space, we auto-construct an **anatomical local basis** $A_j \in SO(3)$ for every active body bone $j$ **once** from `rest` + $(\hat{l}_0, \hat{u}_0, \hat{f}_0)$:
$$A_j = R_{j,0}^T \, B_j^{\text{world}}, \qquad B_j^{\text{world}} = \begin{bmatrix} \hat{e}_{j,1}^w & \hat{e}_{j,2}^w & \hat{e}_{j,3}^w \end{bmatrix} \in SO(3)$$
Then bone $j$'s local rotation matrix relative to its parent is parameterized via its **anatomical deviation rotation** $R_j^{\text{anat}}(q_j) \in SO(3)$:
$$R_{p(j),j}^{\text{loc}}(q_j) = R_{p(j),j}^0 \, A_j \, R_j^{\text{anat}}(q_j) \, A_j^T$$
**Critical invariants:**
1. At $q_j = 0 \Leftrightarrow R_j^{\text{anat}} = I_3$, we recover $R_{p(j),j}^{\text{loc}} = R_{p(j),j}^0$ **identically** to machine precision (`1e-16`), independent of bone roll or bind pose (T-pose or A-pose).
2. All joint limits, hinge axes, swing-twist cones, and stiffness priors are expressed in **universal anatomical coordinates** $B_j^{\text{world}}$, so a single parameter table works across Mixamo, VRM, Rigify, UE5, and stylized chibi rigs!

#### Joint Type Table ($n_v \in [49, 55]$ for standard 22-bone body)

| Canonical Role(s) | Manifold $\mathcal{G}_j$ | $d_j$ | Anatomical Axes $(\hat{e}_1^w, \hat{e}_2^w, \hat{e}_3^w)$ Built From `rest` | State Update $q_j \oplus \delta q_j$ |
|---|---|---|---|---|
| `Hips` (root) | $\mathbb{R}^3 \times SO(3)$ | **6** | World $\mathbb{R}^3$ pos + body $SO(3)$ rot (`A_0 = R_{0,0}^T [l_0, u_0, f_0]`) | $p_0 \leftarrow p_0 + \delta p_0,\; R_0^{\text{anat}} \leftarrow R_0^{\text{anat}}\exp([\delta\omega_0]_\times)$ |
| `Spine`, `Spine1`, `Spine2`, `Neck`, `Head` | $SO(3)$ (ball) | **3** ea. (9–15) | $\hat{e}_1^w = \hat{u}_j$ (bone shaft twist/yaw), $\hat{e}_2^w = \text{orth}(\hat{l}_0, \hat{e}_1^w)$ (pitch), $\hat{e}_3^w = \hat{e}_1^w \times \hat{e}_2^w$ (roll) | $R_j^{\text{anat}} \leftarrow R_j^{\text{anat}}\exp([\delta\phi_j]_\times)$ |
| `LeftShoulder`, `RightShoulder` (clavicle) | $\mathbb{R}^2$ (2-DoF Euler) | **2** ea. (4) | $\hat{e}_1^w = s\,\hat{f}_0$ (elevation/shrug), $\hat{e}_2^w = -s\,\hat{u}_0$ (protraction), $s=+1$ L / $-1$ R; axial roll locked (`0` DoF) | $\theta \leftarrow \theta + \delta\theta$; $R^{\text{anat}} = \exp(\theta_1[\hat{e}_1]_\times)\exp(\theta_2[\hat{e}_2]_\times)$ |
| `LeftArm`, `RightArm` | $SO(3)$ (ball) | **3** ea. (6) | $\hat{e}_1^w = \text{unit}(p_{\text{elbow}} - p_{\text{arm}})$ (humeral twist), $\hat{e}_2^w = \text{orth}(\hat{u}_0, \hat{e}_1^w)$, $\hat{e}_3^w = \hat{e}_1^w \times \hat{e}_2^w$ | $R_j^{\text{anat}} \leftarrow R_j^{\text{anat}}\exp([\delta\phi_j]_\times)$ |
| `LeftForeArm`, `RightForeArm` | $\mathbb{R}^2$ (hinge + pronation) | **2** ea. (4) | $\hat{e}_1^w$: anatomical flexion hinge (from pre-bend cross product if $>0.03$, else coronal $\text{orth}(\hat{u}_0, \hat{u}_{\text{fa}})$ signed to flex wrist forward/medially); $\hat{e}_2^w = \text{unit}(p_{\text{hand}} - p_{\text{elbow}})$ (radioulnar twist). **Varus/valgus strictly locked (0 DoF)!** | $\theta \leftarrow \theta + \delta\theta$; $R^{\text{anat}} = \exp(\theta_1[\hat{e}_1]_\times)\exp(\theta_2[\hat{e}_2]_\times)$ |
| `LeftHand`, `RightHand` | $\mathbb{R}^2$ (2-DoF wrist) | **2** ea. (4) | $\hat{e}_1^w$: palmar flexion axis (from palm triad in `retarget.py:304-322`); $\hat{e}_2^w$: radial/ulnar deviation axis ($\pm$ palm normal) | $\theta \leftarrow \theta + \delta\theta$; $R^{\text{anat}} = \exp(\theta_1[\hat{e}_1]_\times)\exp(\theta_2[\hat{e}_2]_\times)$ |
| `LeftUpLeg`, `RightUpLeg` | $SO(3)$ (ball) | **3** ea. (6) | $\hat{e}_1^w = \text{unit}(p_{\text{knee}} - p_{\text{hip}})$ (femoral twist), $\hat{e}_2^w = \text{orth}(\hat{l}_0, \hat{e}_1^w)$ (flex/ext), $\hat{e}_3^w = \hat{e}_1^w \times \hat{e}_2^w$ (abd/add) | $R_j^{\text{anat}} \leftarrow R_j^{\text{anat}}\exp([\delta\phi_j]_\times)$ |
| `LeftLeg`, `RightLeg` | $\mathbb{R}^1$ (1-DoF hinge) | **1** ea. (2) | $\hat{e}_1^w = +\hat{l}_0$ (flexion backward: $\hat{l}_0 \times (-\hat{u}_0) = -\hat{f}_0$, so $\theta > 0$ bends knee posteriorly!) | $\theta \leftarrow \theta + \delta\theta$; $R^{\text{anat}} = \exp(\theta[\hat{e}_1]_\times)$ |
| `LeftFoot`, `RightFoot` | $SO(3)$ (ball) | **3** ea. (6) | $\hat{e}_1^w = \text{unit}(p_{\text{toe}} - p_{\text{foot}})$ (inversion/eversion), $\hat{e}_2^w = \text{orth}(\hat{l}_0, \hat{e}_1^w)$ (dorsi/plantarflex), $\hat{e}_3^w = \hat{e}_1^w \times \hat{e}_2^w$ (yaw) | $R_j^{\text{anat}} \leftarrow R_j^{\text{anat}}\exp([\delta\phi_j]_\times)$ |
| `LeftToeBase`, `RightToeBase` | $\mathbb{R}^1$ (1-DoF hinge) | **1** ea. (2) | $\hat{e}_1^w = -\hat{l}_0$ ($\theta > 0$ curls toes upward in dorsiflexion during toe-off!) | $\theta \leftarrow \theta + \delta\theta$; $R^{\text{anat}} = \exp(\theta[\hat{e}_1]_\times)$ |

*(Total for full 22-bone body: $6 + 15 + 4 + 6 + 4 + 4 + 6 + 2 + 6 + 2 = 55$ DoF; on 2-spine rigs `Spine1==Spine2`: $52$ DoF; on rigs without clavicles/toes: $49$ DoF. All sign conventions verified under $(\hat{l}_0, \hat{u}_0, \hat{f}_0)$ right-handedness.)*

### 2.3 Universal Forward Kinematics & Exact Analytic World Jacobian
Traverse `order = topological_order(parents)`:
$$R_j^w = R_{p(j)}^w \, R_{p(j),j}^0 \, A_j \, R_j^{\text{anat}} \, A_j^T, \qquad p_j^w = p_{p(j)}^w + R_{p(j)}^w \, b_j$$
For every active joint $j$, its **world-space instantaneous angular axis matrix** $S_j^w(q) \in \mathbb{R}^{3 \times d_j}$ is closed-form:
- **1-DoF hinge ($d_j=1$):** $S_j^w = \big[\, R_j^w A_j \hat{e}_1 \,\big] \in \mathbb{R}^{3 \times 1}$ (invariant under $\exp(\theta_1[\hat{e}_1]_\times)$).
- **2-DoF intrinsic Euler ($d_j=2$):**
  $$S_j^w = \Big[\, R_{p(j)}^w R_{p(j),j}^0 A_j \hat{e}_1 \;\Big|\; R_j^w A_j \hat{e}_2 \,\Big] \in \mathbb{R}^{3 \times 2}$$
- **3-DoF ball ($d_j=3$):** Because $R_j^w(\delta\phi_j) = R_j^w A_j \exp([\delta\phi_j]_\times) A_j^T = \exp([R_j^w A_j \delta\phi_j]_\times) R_j^w$:
  $$S_j^w = R_j^w A_j \in \mathbb{R}^{3 \times 3}$$
- **6-DoF root ($d_0=6$):** Translation columns (`0:3`): $J_{p,k}^{(0,\text{pos})} = I_3$, $J_{\omega,k}^{(0,\text{pos})} = 0_{3\times 3}$; rotation columns (`3:6`): $S_0^w = R_0^w A_0$.

Then for **any** rigid point $p_k^w(q) = p_{b(k)}^w + R_{b(k)}^w o_k$ attached to link $b(k)$ and **any** rotational ancestor joint $j \in \mathcal{A}(b(k))$ (inclusive), the exact world-frame linear and angular Jacobian blocks are:
$$J_{\omega, k}^{(j)}(q) = S_j^w(q), \qquad J_{p, k}^{(j)}(q) = \big[p_j^w(q) - p_k^w(q)\big]_\times \, S_j^w(q)$$
and $0$ for $j \notin \mathcal{A}(b(k))$. **Zero autograd, zero MuJoCo, exact to $10^{-15}$, and fully vectorized over $T=200$ frames in NumPy (`12.7 ms` for 10 FK passes).**

---

## 3. Exact Mathematical Formulations for All Six Core Sub-Problems

All six sub-problems unify inside a single nonlinear least-squares + Powell-Hestenes-Rockafellar Augmented Lagrangian (PHR-ALM) objective over the full trajectory $Q = (q_0, \dots, q_{T-1})$ and optional floating foothold anchors $C = \{c_{k,\mathcal{J}} \in \mathbb{R}^2\}$:
$$\min_{Q,\, C} \; \frac{1}{2} \sum_{t=0}^{T-1} \Big( \|r_t^{\text{rot}}\|^2 + \|r_t^{\text{head/gaze}}\|^2 + \|r_t^{\text{clav}}\|^2 + \|r_t^{\text{root}}\|^2 + \|r_t^{\text{foot}}\|^2 + \|r_t^{\text{post}}\|^2 + \|r_t^{\text{knee}}\|^2 \Big) + \frac{1}{2}\sum_t \Big(\|r_t^{\text{vel}}\|^2 + \|r_t^{\text{acc}}\|^2 + \|r_t^{\text{corr}}\|^2\Big) + \sum_m \Phi_{\text{ALM}}(g_m(Q); \lambda_m, \rho_m)$$

Every analytic Jacobian below was numerically verified against central finite differences ($\epsilon = 10^{-7}$) to **$< 1.7 \times 10^{-9}$ max error**.

---

### (a) Link-Orientation Residuals (`SO(3)` Log-Map)

1. **Calibration-relative target orientation** (unifying XRetarget Eq. 1 and `reachkit/retarget.py:284-376`):
   Given target-world mapped source rotation $R_{k,\text{src}}^w(t) = C_{\text{src}\to\text{tgt}} R_k^S(t) C_{\text{src}\to\text{tgt}}^T$ and REACH's exact 3D rest shaft/hand-triad alignment $O_{\text{align},k}$:
   $$\bar{R}_k(t) = R_{k,\text{src}}^w(t)\, O_{\text{align},k}\, R_{k,0}^T$$
2. **World-frame left-error residual (`SO(3)` log-map)**:
   $$r_k^{\text{rot}}(q_t) = W_k^{\text{rot}} \, \phi_k(q_t), \qquad \phi_k(q_t) = \log\!\big(R_k^w(q_t)\, \bar{R}_k(t)^T\big) \in \mathbb{R}^3$$
   where $W_k^{\text{rot}} = \mathrm{diag}(w_{k,x}, w_{k,y}, w_{k,z})$ (typically isotropic $w_k I_3$, or anisotropic in world/local axes).
3. **Exact analytic Jacobian** (verified err `1.23e-9`):
   Since $R_k^w(q_t \oplus \delta q_t) = \exp([\delta\omega_k^w]_\times) R_k^w(q_t)$, the Baker-Campbell-Hausdorff derivative yields:
   $$\frac{\partial r_k^{\text{rot}}}{\partial q_t} = W_k^{\text{rot}} \, J_\ell^{-1}(\phi_k) \, J_{\omega, k}(q_t)$$
   where (matching `mink/lie/so3.py:237-268`):
   $$J_\ell^{-1}(\phi) = I_3 - \frac{1}{2}[\phi]_\times + \beta(\|\phi\|)\,[\phi]_\times^2, \qquad \beta(\theta) = \begin{cases} \frac{1}{12}\!\left(1 + \frac{\theta^2}{60}\left(1 + \frac{\theta^2}{42}\left(1 + \frac{\theta^2}{40}\right)\right)\right), & \theta^2 < 10^{-2} \\ \frac{1 - \frac{\theta}{2}\cot(\theta/2)}{\theta^2}, & \theta^2 \ge 10^{-2} \end{cases}$$
4. **Why decoupled $\mathbb{R}^3 \times SO(3)$ beats `mink`'s coupled $SE(3)$ `FrameTask` for retargeting**:
   `mink`'s `SE3.log()` maps translation through $J_\ell^{-1}(\omega)\,t$, coupling large orientation errors ($\ge 60^\circ$) into curved helical translation steps. Decoupling $r^{\text{pos}} = p_k - \bar{p}_k$ and $r^{\text{rot}} = \log(R_k \bar{R}_k^T)$ eliminates screw-coupling distortion, halves Jacobian FLOPs (no $6\times 6$ `_getQ(c)` matrix), and allows pure world-Z ground contact or pure orientation tracking cleanly.
5. **Recommended orientation weights $w_k$ (unit: $\text{rad}^{-1}$)** (inspired by XRetarget + GMR Stage 1):
   - `Hips`: `3.5`, `Spine2` (chest): `4.0`, `Head`: `4.5` (world-frame!), `Spine`/`Spine1`: `1.5` (lower so spine distributes curvature cleanly), `LeftUpLeg`/`RightUpLeg`/`LeftLeg`/`RightLeg`: `3.0`, `LeftFoot`/`RightFoot`: `3.5` (swing) / `1.5` (stance — let dual sole contacts dominate!), `LeftArm`/`RightArm`/`LeftForeArm`/`RightForeArm`: `3.0`, `LeftHand`/`RightHand`: `3.5`, `LeftShoulder`/`RightShoulder`: `0.5` (defer to scapulohumeral coupling in (c)!).

---

### (b) World-Frame Head/Neck Orientation + Gaze Split Across `Spine -> Neck -> Head`

Naive local copying (`R_spine3^{-1} R_head` in `GMR/neck_retarget.py`) fails whenever proportion retargeting or foot locking changes torso lean, causing the character's head to drift off target. Conversely, a stiff head-only world task causes owl-neck twisting. The unified solver combines three terms:

1. **Primary World-Frame Head Task (two modes)**:
   - **Mode 1 — Mocap world orientation tracking**:
     $$r_{\text{head}}^{\text{world}}(q_t) = w_{\text{head}} \, \log\!\big(R_{\text{Head}}^w(q_t)\, \bar{R}_{\text{Head}}(t)^T\big), \qquad w_{\text{head}} \approx 4.5\text{–}6.0$$
   - **Mode 2 — Active 3D Gaze Target $p_{\text{gaze}}^*(t) \in \mathbb{R}^3$ (rank-2 `LookAtTask` + 1D Horizon Roll Stabilizer)**:
     Let $a_{\text{gaze}}, a_{\text{left}} \in \mathbb{R}^3$ be the Head bone's local forward gaze and leftward inter-ocular unit axes (from bind pose `rest[Head]^T @ [tgt_fwd, tgt_left]`). With body-frame target vector $r = (R_{\text{Head}}^w)^T(p_{\text{gaze}}^* - p_{\text{Head}}^w)$, $n = \max(\|r\|, 10^{-4})$, $\hat{d} = r/n$ (verified err `1.43e-9`, matching `mink/tasks/look_at_task.py:187-195`):
     $$r_{\text{gaze}}(q_t) = w_{\text{gaze}}\,(a_{\text{gaze}} - \hat{d}), \qquad J_{\text{gaze}} = \frac{w_{\text{gaze}}}{n}(I_3 - \hat{d}\hat{d}^T)\Big((R_{\text{Head}}^w)^T J_{p,\text{Head}} - [r]_\times (R_{\text{Head}}^w)^T J_{\omega,\text{Head}}\Big)$$
     Paired with a 1D roll-horizon residual keeping the head upright (or matching source head roll $\bar{s}_{\text{roll}}(t) = \hat{u}_0^T \bar{R}_{\text{Head}}(t) a_{\text{left}}$):
     $$r_{\text{horizon}}(q_t) = w_{\text{roll}}\Big(\hat{u}_0^T (R_{\text{Head}}^w a_{\text{left}}) - \bar{s}_{\text{roll}}(t)\Big), \qquad J_{\text{horizon}} = w_{\text{roll}}\,\big((R_{\text{Head}}^w a_{\text{left}}) \times \hat{u}_0\big)^T J_{\omega,\text{Head}}$$
     *(Note: $(R a_{\text{left}}) \times \hat{u}_0$ uses $\delta(\hat{u}_0^T R a) = \hat{u}_0^T (\delta\omega_w \times R a) = (R a \times \hat{u}_0)^T \delta\omega_w$.)*

2. **Exact Closed-Form Gaze Split via Anisotropic Inverse-Stiffness Compliance**:
   In a serial chain $\mathcal{C} = (\text{Spine}, \text{Spine1}, \text{Spine2}, \text{Neck}, \text{Head})$ under posture regularizer $\frac{1}{2}\sum_{k\in\mathcal{C}} \|\Lambda_k \log(R_k^{\text{anat}})\|^2$ with per-axis stiffness $\Lambda_k = \mathrm{diag}(\sigma_{k,\text{yaw}}, \sigma_{k,\text{pitch}}, \sigma_{k,\text{roll}})$, Lagrange optimality splits any required world head rotation $\Delta \theta_{\text{total}}$ across chain joints strictly in proportion to **compliance** $c_{k,a} = 1/\sigma_{k,a}^2$:
   $$\frac{\Delta\phi_{k,a}^*}{\Delta\theta_{\text{total},a}} = \frac{\sigma_{k,a}^{-2}}{\sum_{m \in \mathcal{C}} \sigma_{m,a}^{-2}}$$
   Setting $\sigma_{k,a} = \sigma_0 / \sqrt{\eta_{k,a}}$ directly dials exact biomechanical gaze-sharing fractions $\eta_{k,a}$ (normalized automatically over whichever spine bones exist on 1-, 2-, or 3-spine rigs!):

   | Joint in Chain | Yaw Share $\eta_{\text{yaw}}$ | Pitch Share $\eta_{\text{pitch}}$ | Roll Share $\eta_{\text{roll}}$ | Biomechanical Basis |
   |---|---:|---:|---:|---|
   | `Spine` (lumbar) | `0.05` | `0.12` | `0.06` | Lumbar facets block axial twist; allows sag. pitch |
   | `Spine1` (lower thoracic) | `0.10` | `0.15` | `0.08` | Moderate thoracic flexion/rotation |
   | `Spine2` (upper thoracic) | `0.15` | `0.15` | `0.08` | Upper chest follows large gaze turns |
   | `Neck` (lower cervical C3–C7) | `0.32` | `0.26` | `0.36` | Smooth cervical sweep |
   | `Head` (upper cervical C0–C2) | `0.38` | `0.32` | `0.42` | Atlanto-axial joint carries ~50% of cervical yaw |

3. **Inter-Vertebral Curvature Coupling** (prevents kinked necks when `Spine2` also has a world orientation task):
   $$r_{\text{nh}}(q_t) = w_{\text{nh}}\Big(\log(R_{\text{Neck}}^{\text{anat}}) - \gamma_{\text{nh}}\log(R_{\text{Head}}^{\text{anat}})\Big), \qquad \gamma_{\text{nh}} = 0.85,\;\; w_{\text{nh}} \approx 0.6$$
   with exact Jacobians $w_{\text{nh}} J_r^{-1}(\phi_{\text{Neck}})$ and $-w_{\text{nh}}\gamma_{\text{nh}} J_r^{-1}(\phi_{\text{Head}})$ on `Neck` and `Head`. When a joint approaches its anatomical limit (Sec. 3e), the active ALM limit automatically shifts remaining turn smoothly down into `Neck` and `Spine2` with zero kink!

---

### (c) Cooperative Clavicle Elevation & Protraction Coupled to Arm Elevation

Monocular HMR (FlowHMR) rarely recovers clean scapular elevation; keeping clavicles static makes overhead reaches look wooden and collapses shoulder silhouettes on stylized rigs. Rather than a brittle post-hoc pre-pass (`reachkit/intent.py:478-486`), couple clavicle elevation/protraction directly inside the whole-body solve following **Codman/Inman scapulohumeral rhythm** (flat below $30^\circ$ setting phase; smooth ~1:4 clavicle-to-arm elevation up to $22^\circ$–$26^\circ$ at $180^\circ$ overhead):

1. **Singularity-Free Elevation & Protraction Projection**:
   Let $\hat{u}_{\text{arm},s}^{\text{loc}}$ be bone `Arm`'s unit shaft vector in its own local frame, and let $\hat{u}_{c,w} = R_{\text{chest}}^w \hat{u}_{c}^{\text{loc}}$, $\hat{f}_{c,w} = R_{\text{chest}}^w \hat{f}_{c}^{\text{loc}}$ be the live world up and forward axes of the parent chest (`Spine2`). Define the live world humeral shaft $\hat{u}_{\text{arm},s}^w = R_{\text{Arm},s}^w \hat{u}_{\text{arm},s}^{\text{loc}}$ and dot-product projections:
   $$s_{\text{elev},s}(q) = \hat{u}_{c,w}^T \hat{u}_{\text{arm},s}^w \in [-1, 1], \qquad s_{\text{fwd},s}(q) = \hat{f}_{c,w}^T \hat{u}_{\text{arm},s}^w \in [-1, 1]$$
   *(Crucial numerical advantage: using the dot product $s_{\text{elev}} = -\cos\alpha$ directly avoids $\arccos'(x) = -1/\sqrt{1-x^2} \to \infty$ when the arm hangs straight down at $\alpha=0$ or straight overhead at $\alpha=\pi$!)*

2. **Smooth Scapulohumeral Coupling Target**:
   With setting-phase cutoff $s_0 = -\cos(30^\circ) = -0.866$, max elevation $\theta_{\text{elev}}^{\max} = 24^\circ$ ($0.419\text{ rad}$), max protraction $\theta_{\text{prot}}^{\max} = 14^\circ$ ($0.244\text{ rad}$):
   $$x_s = \mathrm{clip}\!\left(\frac{s_{\text{elev},s} - s_0}{1 - s_0},\; 0,\; 1\right), \qquad \theta_{\text{elev},s}^{\text{des}}(q) = \theta_{\text{elev}}^{\max} \cdot x_s^2(3 - 2x_s)$$
   $$\theta_{\text{prot},s}^{\text{des}}(q) = \theta_{\text{prot}}^{\max} \cdot \tanh\!\big(1.5\, s_{\text{fwd},s}\big)$$
   *(Check physical values: hanging down $s_{\text{elev}} = -1 \Rightarrow 0^\circ$; $30^\circ$ abduction $\Rightarrow 0^\circ$; $90^\circ$ T-pose $s_{\text{elev}} = 0 \Rightarrow x=0.464 \Rightarrow 10.7^\circ$; $180^\circ$ overhead $s_{\text{elev}} = +1 \Rightarrow 24^\circ$.)*

3. **Coupled Residual & Exact 5-Column Analytic Jacobian** (verified err `6.48e-10`):
   $$r_{\text{clav},s}(q_t) = w_{\text{clav}}(t) \begin{bmatrix} \theta_{\text{elev},s} - \theta_{\text{elev},s}^{\text{des}}(q_t) \\ \theta_{\text{prot},s} - \theta_{\text{prot},s}^{\text{des}}(q_t) \end{bmatrix}$$
   Because $\delta(\hat{u}_{c,w}^T \hat{u}_{\text{arm},s}^w) = (\hat{u}_{\text{arm},s}^w \times \hat{u}_{c,w})^T (\delta\omega_{\text{Arm},s}^w - \delta\omega_{\text{chest}}^w)$, **every ancestor above `Spine2` cancels out identically!** Only the 2 clavicle DoFs and 3 arm DoFs are non-zero:
   $$\frac{\partial \theta_{\text{elev},s}^{\text{des}}}{\partial [\theta_{\text{clav},s},\; \phi_{\text{Arm},s}]} = \left[\frac{6\,\theta_{\text{elev}}^{\max}\,x_s(1-x_s)}{1 - s_0}\,\mathbf{1}_{0 < x_s < 1}\right] (\hat{u}_{\text{arm},s}^w \times \hat{u}_{c,w})^T \begin{bmatrix} S_{\text{clav},s}^w & S_{\text{Arm},s}^w \end{bmatrix}$$
   $$\frac{\partial \theta_{\text{prot},s}^{\text{des}}}{\partial [\theta_{\text{clav},s},\; \phi_{\text{Arm},s}]} = \Big[1.5\,\theta_{\text{prot}}^{\max}\,\operatorname{sech}^2(1.5\, s_{\text{fwd},s})\Big] (\hat{u}_{\text{arm},s}^w \times \hat{f}_{c,w})^T \begin{bmatrix} S_{\text{clav},s}^w & S_{\text{Arm},s}^w \end{bmatrix}$$
   And $\frac{\partial r_{\text{clav},s}}{\partial q} = w_{\text{clav}}\big(E_{\text{clav},s} - \frac{\partial \theta^{\text{des}}}{\partial q}\big)$.
   - **Stability check:** Since $\max \frac{\partial \theta_{\text{elev}}^{\text{des}}}{\partial \theta_{\text{elev}}} \le \frac{1.5 \times 0.419}{1.866} = 0.337 < 1$, the diagonal entry $1 - 0.337 \ge 0.663 > 0$ guarantees strict well-conditioning with zero positive-feedback instability!
   - **Reach-assist relaxation:** When an explicit hand position target (intent anchor or climbing hold) demands reach $> 0.85\, L_{\text{arm}}$, soften $w_{\text{clav}}$ from `3.0` down to `0.8` so the clavicle smoothly adds extra shoulder reach to avoid elbow lock.

---

### (d) Joint Foot-Contact Locks + Pelvis Weight Shift Without Knee Pops

Knee pops happen when (i) pelvis height/XY is frozen independently of leg IK, or (ii) a stance leg approaches straight-leg singularity ($\theta_{\text{knee}} \to 0 \Rightarrow \frac{\partial \theta_{\text{knee}}}{\partial d} = -\frac{d}{L_1 L_2 \sin\theta_{\text{knee}}} \to -\infty$). Solving pelvis, legs, and floating footholds **jointly** eliminates both foot skate and knee pops:

1. **Dual Heel + Toe Virtual Sole Contact Points** (directly matching FlowHMR's 4-channel `foot_contacts` `[L_ankle, R_ankle, L_toe, R_toe]` already passed by `reachkit/retarget.py:470-482`):
   From `rest` and `_safe_sole_heights(rest, bidx)` (`reachkit/contacts.py:82-109`), attach 4 rigid sole contact points $k \in \{L_{\text{heel}}, L_{\text{toe}}, R_{\text{heel}}, R_{\text{toe}}\}$ in bone-local coordinates:
   $$p_k^w(q_t) = p_{b(k)}^w(q_t) + R_{b(k)}^w(q_t)\, o_k^{\text{loc}}, \qquad o_k^{\text{loc}} = -R_{b(k),0}^T \, (h_{\text{sole},k}\, \hat{u}_0)$$
   Using separate heel and toe contacts preserves natural **heel-strike $\to$ flat-foot $\to$ toe-off** roll (unlike single-point ankle locking or flat-foot constraints that cause robotic stomping!).
2. **Contact Timing Extraction**:
   Fuse FlowHMR's 4-channel `foot_contacts` ($c_k(t) \ge 0.5$) with source sole height/speed hysteresis (`extract_intervals` + smooth cubic-Hermite ramp envelope $\alpha_k(t) \in [0, 1]$ over 2–3 transition frames so contact forces turn on/off $C^1$-smoothly, preventing contact-onset snaps). Partition contiguous stance frames into stationary segments $\mathcal{J}$ (splitting if the source foot pivots/slides deliberately).
3. **Exact Schur-Complement Floating-Foothold Locking (XRetarget Eq. 6–7 without dense Hessian fill-in!)**:
   Observe the exact algebraic equivalence for XRetarget's mean-centered sticking term (Eq. 7):
   $$\min_{Q} \sum_{t\in\mathcal{J}} \alpha_k(t) \left\| p_k^{xy}(q_t) - \frac{\sum_{u\in\mathcal{J}} \alpha_k(u)\, p_k^{xy}(q_u)}{\sum_{u\in\mathcal{J}} \alpha_k(u)} \right\|^2 \;\equiv\; \min_{Q,\; c_{k,\mathcal{J}} \in \mathbb{R}^2} \sum_{t\in\mathcal{J}} \alpha_k(t) \left\| p_k^{xy}(q_t) - c_{k,\mathcal{J}} \right\|^2$$
   Introducing one tiny explicit 2D variable $c_{k,\mathcal{J}} \in \mathbb{R}^2$ per stance segment ($\approx 8$–$14$ segments $\Rightarrow 16$–$28$ scalar variables for a 200-frame clip!) achieves **identical** floating-foothold adaptation to XRetarget while keeping the trajectory Hessian **strictly banded** (eliminated in microseconds via exact Schur complement, Sec. 4)!
   - **Ground height lock** ($t \in \mathcal{J}$):
     $$r_k^{\text{gnd}}(t) = w_{\text{gnd}}\sqrt{\alpha_k(t)}\,\big(\hat{u}_0^T p_k^w(q_t) - z_{\text{floor}}\big), \qquad w_{\text{gnd}} \approx 25\text{–}40\;\text{m}^{-1}$$
   - **Horizontal floating-foothold lock** ($t \in \mathcal{J}$):
     $$r_{k,\mathcal{J}}^{\text{stick}}(t) = w_{\text{stick}}\sqrt{\alpha_k(t)}\,\big(\Pi_{\perp \hat{u}_0}\, p_k^w(q_t) - c_{k,\mathcal{J}}\big), \qquad w_{\text{stick}} \approx 25\text{–}40\;\text{m}^{-1}$$
   - **Unilateral floor non-penetration (ALL frames $t=0\dots T-1$, including swing!)**:
     $$g_k^{\text{floor}}(q_t) = z_{\text{floor}} - \hat{u}_0^T p_k^w(q_t) \le 0$$
     Enforced via PHR Augmented Lagrangian (Sec. 3e). Guarantees zero heel/toe burial during swing and landing!
   - **Foot roll leveling during flat-foot stance** (when $\alpha_{\text{heel}}\alpha_{\text{toe}} > 0.5$):
     $$r_{j}^{\text{froll}}(t) = w_{\text{froll}}\sqrt{\alpha_{\text{heel}}(t)\alpha_{\text{toe}}(t)}\,\big(\hat{u}_0^T (R_{\text{Foot},j}^w \hat{l}_{\text{foot}}^{\text{loc}})\big), \qquad w_{\text{froll}} \approx 4.0$$
4. **Root-Displacement Tracking + Pelvis Weight Shift + Anti-Knee-Pop Cushion**:
   - **Leg-scaled root displacement tracking** (XRetarget Eq. 3, using REACH's rotation-invariant $s_{\text{leg}} = L_{\text{leg}}^{\text{tgt}} / L_{\text{leg}}^{\text{src}}$):
     $$r_t^{\text{root-disp}} = w_{\text{disp}}\,\Big((p_0(t+1) - p_0(t)) - s_{\text{leg}}\big(\bar{p}_0(t+1) - \bar{p}_0(t)\big)\Big), \qquad w_{\text{disp}} \approx 6.0\;\text{m}^{-1}$$
     plus vertical standing-height reference $w_{\text{root-z}} (p_0^z(t) - \bar{p}_0^z(t))$ ($w_{\text{root-z}} \approx 1.5\text{–}2.5$ — intentionally **soft** so the pelvis freely drops 1–3 cm on wide strides to prevent leg overstretch!) and ultra-weak horizontal anchor $w_{\text{drift}} (p_0^{xy}(t) - \bar{p}_0^{xy}(t))$ ($w_{\text{drift}} = 0.02$) to kill global drift on airborne jumps.
   - **Anti-Knee-Pop Singularity Cushion** (the exact cure for straight-leg pops!):
     In addition to the hard hinge floor $\theta_{\text{knee}} \ge \theta_{\min} = 2^\circ$ ($0.035\text{ rad}$), add a smooth one-sided minimum-flexion cushion starting at $\theta_{\text{soft}} = 7^\circ$ ($0.122\text{ rad}$):
     $$r_{\text{knee-soft}, s}(t) = w_{\text{ks}} \, \max\!\big(0,\; \theta_{\text{soft}} - \theta_{\text{knee}, s}(t)\big), \qquad w_{\text{ks}} \approx 3.0\text{ rad}^{-1}$$
     When a stance leg stretches toward straight, $r_{\text{knee-soft}}$ smoothly trades 4–8 mm of soft pelvis drop (`w_root-z = 2.0`) BEFORE $\sin\theta_{\text{knee}} \to 0$ becomes ill-conditioned — completely eliminating 1-frame hyperextension snaps!
   - **Anthropometric CoM Weight-Shift Term** (optional, zero XML needed — uses Winter's standard human segment mass fractions `Pelvis 0.142, Torso 0.355, Head 0.081, Thigh 0.100×2, Shin 0.0465×2, Foot 0.0145×2, UpperArm 0.028×2, ForeArm+Hand 0.022×2`, adjusted automatically if stylized head is enlarged):
     $$p_{\text{CoM}}(q_t) = \sum_i m_i\, p_{i,\text{mid}}(q_t), \qquad J_{\text{CoM}}(q_t) = \sum_i m_i\, J_{p,i,\text{mid}}(q_t)$$
     During quasi-static/single-stance frames, softly track the source's dimensionless CoM offset relative to the active support centroid $\bar{\delta}_{\text{CoM}}^{xy}(t) = s_{\text{leg}}(p_{\text{CoM}}^{S,xy}(t) - p_{\text{sup}}^{S,xy}(t))$:
     $$r_t^{\text{CoM}} = w_{\text{CoM}}\,\Big(\big(p_{\text{CoM}}^{xy}(q_t) - p_{\text{sup}}^{xy}(q_t)\big) - \bar{\delta}_{\text{CoM}}^{xy}(t)\Big), \qquad w_{\text{CoM}} \approx 1.5\text{–}3.0$$
     This induces authentic lateral pelvis weight shift over the stance foot on stylized characters whose leg-width/hip-width ratios differ from SMPL-H!

---

### (e) Anatomical Joint Limits (Hinge Knees/Elbows, Swing-Twist Shoulders/Neck/Hips)

1. **1-DoF & 2-DoF Box Constraints** (`LeftLeg`, `RightLeg`, `LeftForeArm`, `RightForeArm`, `LeftShoulder`, `RightShoulder`, `LeftHand`, `RightHand`, `LeftToeBase`, `RightToeBase`):
   $$g_{j,k}^+(q) = \theta_{j,k} - \theta_{j,k}^{\max} \le 0, \qquad g_{j,k}^-(q) = \theta_{j,k}^{\min} - \theta_{j,k} \le 0$$
   Recommended anatomical bounds (radians / degrees):
   - Knee (`LeftLeg`/`RightLeg`): $\theta_1 \in [2^\circ, 146^\circ]$
   - Elbow (`LeftForeArm`/`RightForeArm`): flexion $\theta_1 \in [1^\circ, 148^\circ]$, forearm pronation/supination $\theta_2 \in [-85^\circ, +85^\circ]$ (varus/valgus strictly $0^\circ$)
   - Clavicle (`LeftShoulder`/`RightShoulder`): elevation $\theta_1 \in [-7^\circ, +28^\circ]$, protraction $\theta_2 \in [-15^\circ, +20^\circ]$
   - Wrist (`LeftHand`/`RightHand`): flex/ext $\theta_1 \in [-70^\circ, +70^\circ]$, radial/ulnar dev $\theta_2 \in [-25^\circ, +35^\circ]$
   - Toe (`LeftToeBase`/`RightToeBase`): dorsiflexion $\theta_1 \in [-15^\circ, +65^\circ]$

2. **3-DoF Ball Joints — Exact Closed-Form Swing-Twist Factorization + Globally-$C^1$ Asymmetric Elliptical Cone**:
   Convert $R_j^{\text{anat}} \in SO(3)$ to unit quaternion $q = (w, x, y, z)$ with $w \ge 0$ (twist axis = anatomical $\hat{e}_1 = (1,0,0)^T$). Let $a = \sqrt{w^2 + x^2} = \cos(\theta_s/2)$ and $b = \sqrt{y^2 + z^2} = \sin(\theta_s/2)$. The exact swing-twist factorization $q = q_{\text{swing}} \otimes q_{\text{twist}}$ gives:
   $$q_{\text{twist}} = \frac{(w, x, 0, 0)}{a}, \qquad q_{\text{swing}} = \left(a,\; 0,\; \frac{wy - xz}{a},\; \frac{wz + xy}{a}\right) \equiv (a, 0, y_s, z_s)$$
   $$\tau = 2\operatorname{atan2}(x, w), \qquad s = \begin{bmatrix} s_y \\ s_z \end{bmatrix} = \sigma(a, b)\begin{bmatrix} y_s \\ z_s \end{bmatrix}, \qquad \sigma(a, b) = \begin{cases} \frac{2\operatorname{atan2}(b, a)}{b}, & b > 10^{-6} \\ \frac{2}{a}\!\left(1 + \frac{b^2}{6a^2}\right), & b \le 10^{-6} \end{cases}$$
   Define the **globally-$C^1$ squared 4-quadrant asymmetric elliptical swing cone** with quadrant semi-axes $(a_+, a_-, b_+, b_-)$:
   $$a(s_y) = \begin{cases} a_+ & s_y \ge 0 \\ a_- & s_y < 0 \end{cases}, \quad b(s_z) = \begin{cases} b_+ & s_z \ge 0 \\ b_- & s_z < 0 \end{cases}, \qquad g_{\text{swing}}(s) = \frac{1}{2}\!\left[\left(\frac{s_y}{a(s_y)}\right)^2 + \left(\frac{s_z}{b(s_z)}\right)^2 - 1\right] \le 0$$
   $$g_{\text{twist}}^+(\tau) = \tau - \tau_{\max} \le 0, \qquad g_{\text{twist}}^-(\tau) = \tau_{\min} - \tau \le 0$$
   *(Why squared $g_{\text{swing}}$ matters: at $s_y=0$, $\lim_{s_y\to 0^\pm} \frac{s_y}{a(s_y)^2} = 0$, so $g_{\text{swing}}$ is $C^1$ smooth across ALL quadrant boundaries AND at the origin $s=0$, never divides by $\|s\|$, and defines the exact same feasible ellipse!)*

   **Exact Analytic $3\times 3$ Swing-Twist Jacobian** w.r.t. body tangent update $R_j^{\text{anat}} \leftarrow R_j^{\text{anat}}\exp([\delta\phi_j]_\times)$ (verified err `1.64e-9`):
   Since $\delta q = \frac{1}{2} q \otimes (0, \delta\phi_j) = Q_R(q)\,\delta\phi_j$ with
   $$Q_R(q) = \frac{1}{2}\begin{bmatrix} -x & -y & -z \\ w & -z & y \\ z & w & -x \\ -y & x & w \end{bmatrix}, \qquad J_{\text{st},q} = \frac{\partial (\tau, s_y, s_z)}{\partial (w, x, y, z)} \in \mathbb{R}^{3\times 4}$$
   where (with $\nabla a = [w/a, x/a, 0, 0]$, $\nabla b = [0, 0, y/b, z/b]$):
   $$\nabla_q \tau = \frac{2}{a^2}[-x,\; w,\; 0,\; 0], \quad \nabla_q y_s = \frac{[y, -z, w, -x] - y_s\nabla a}{a}, \quad \nabla_q z_s = \frac{[z, y, x, w] - z_s\nabla a}{a}$$
   $$\nabla_q \sigma = \begin{cases} \frac{2(a\nabla b - b\nabla a)\, b - \theta_s \nabla b}{b^2}, & b > 10^{-6} \\ -\frac{2}{a^2}\nabla a, & b \le 10^{-6} \end{cases}, \qquad \nabla_q s_y = y_s \nabla_q \sigma + \sigma \nabla_q y_s, \quad \nabla_q s_z = z_s \nabla_q \sigma + \sigma \nabla_q z_s$$
   Then:
   $$\frac{\partial (\tau, s_y, s_z)}{\partial \delta\phi_j} = J_{\text{st},q}\, Q_R(q) \in \mathbb{R}^{3\times 3}, \qquad \nabla_{\delta\phi_j} g_{\text{swing}} = \begin{bmatrix} 0 & \frac{s_y}{a(s_y)^2} & \frac{s_z}{b(s_z)^2} \end{bmatrix} J_{\text{st},q}\, Q_R(q)$$

   **Recommended Ball-Joint Swing-Twist Limits** (degrees, relative to standing T/A-pose rest):
   - `LeftArm`/`RightArm` (glenohumeral): swing cone $(a_+, a_-, b_+, b_-) = (125^\circ\text{ flex},\, 55^\circ\text{ ext},\, 130^\circ\text{ abd},\, 45^\circ\text{ add})$ *(adjusted by bind A-pose drop!)*, twist $\tau \in [-85^\circ, +90^\circ]$.
   - `LeftUpLeg`/`RightUpLeg` (hip): swing cone $(125^\circ\text{ flex},\, 35^\circ\text{ ext},\, 60^\circ\text{ abd},\, 30^\circ\text{ add})$, twist $\tau \in [-45^\circ, +45^\circ]$.
   - `Spine` / `Spine1` / `Spine2`: per-segment swing $(25^\circ\text{ flex},\, 18^\circ\text{ ext},\, 20^\circ\text{ lat},\, 20^\circ\text{ lat})$, twist $\tau \in [-15^\circ, +15^\circ]$ (scaled $\times 1.4$ on 2-spine rigs!).
   - `Neck` / `Head`: per-segment swing $(35^\circ\text{ flex},\, 35^\circ\text{ ext},\, 28^\circ\text{ lat},\, 28^\circ\text{ lat})$, twist $\tau \in [-45^\circ, +45^\circ]$ (combined cervical yaw $\pm 90^\circ$ across `Neck+Head`!).
   - `LeftFoot`/`RightFoot` (ankle): swing $(35^\circ\text{ dorsi},\, 55^\circ\text{ plantar},\, 25^\circ\text{ inv},\, 20^\circ\text{ ev})$, twist $\tau \in [-20^\circ, +20^\circ]$.

3. **PHR Augmented Lagrangian Enforcement (Zero QP Solver Needed!)**:
   For EVERY scalar inequality $g_m(Q) \le 0$ (all hinge boxes, swing cones, twist bounds, floor non-penetration $z_{\text{floor}} - p_k^z \le 0$, and skull/torso/palm self-collision ellipsoids!), the Powell-Hestenes-Rockafellar Augmented Lagrangian term is:
   $$\Phi_{\text{ALM}}(g_m; \lambda_m, \rho_m) = \frac{1}{2\rho_m}\Big(\max(0, \lambda_m + \rho_m g_m(Q))^2 - \lambda_m^2\Big)$$
   This enters the Gauss-Newton / LM solver as a **standard scalar least-squares residual**:
   $$r_m^{\text{ALM}}(Q) = \frac{1}{\sqrt{\rho_m}}\max\!\big(0,\; \lambda_m + \rho_m g_m(Q)\big), \qquad J_m^{\text{ALM}}(Q) = \begin{cases} \sqrt{\rho_m}\,\nabla_Q g_m(Q), & \lambda_m + \rho_m g_m(Q) > 0 \\ 0, & \text{otherwise} \end{cases}$$
   Outer loop (3–5 iterations): $\lambda_m \leftarrow \max(0, \lambda_m + \rho_m g_m(Q))$; if $\max_m \max(0, g_m)$ fails to drop by $0.25\times$, scale $\rho_m \leftarrow \min(\rho_{\max}, 4\rho_m)$ (starting $\rho_0 = 200$, $\rho_{\max} = 2\times 10^4$). On final export, apply one exact closed-form projection onto hinge boxes and swing-twist ellipses ($s \leftarrow s / \sqrt{(s_y/a)^2 + (s_z/b)^2}$ when $>1$, $\tau \leftarrow \mathrm{clip}(\tau, \tau_{\min}, \tau_{\max})$) for guaranteed `0.00°` limit violation.

---

### (f) Temporal Smoothness (Velocity + Acceleration in Lie Tangent Space)

For scalar DoFs ($\theta_t \in \mathbb{R}^{1,2}$) and root position ($p_{0,t} \in \mathbb{R}^3$), use standard finite differences $(\theta_{t+1} - \theta_t)/\Delta t$ and $(\theta_{t+1} - 2\theta_t + \theta_{t-1})/\Delta t^2$. For every $SO(3)$ joint $R_t = R_{j,t}^{\text{anat}}$ (including root orientation $R_{0,t}$):

1. **Body-frame Lie angular velocity** ($t = 0, \dots, T-2$):
   $$\xi_t = \log\!\big(R_t^T R_{t+1}\big) \in \mathbb{R}^3, \qquad r_t^{\text{vel}} = \frac{w_v}{\Delta t}\,\xi_t$$
   Exact Jacobians w.r.t. right perturbations $R_t \leftarrow R_t\exp([\delta\phi_t]_\times)$, $R_{t+1} \leftarrow R_{t+1}\exp([\delta\phi_{t+1}]_\times)$:
   $$\frac{\partial \xi_t}{\partial \delta\phi_t} = -J_\ell^{-1}(\xi_t), \qquad \frac{\partial \xi_t}{\partial \delta\phi_{t+1}} = +J_r^{-1}(\xi_t) = +J_\ell^{-1}(-\xi_t)$$

2. **Discrete covariant geodesic acceleration on $SO(3)$** ($t = 1, \dots, T-2$):
   $$a_t = \frac{\xi_t - \xi_{t-1}}{\Delta t^2} = \frac{\log(R_t^T R_{t+1}) - \log(R_{t-1}^T R_t)}{\Delta t^2}, \qquad r_t^{\text{acc}} = w_a\, a_t$$
   *(Vanishes iff $R_{t-1}, R_t, R_{t+1}$ lie on a constant-speed $SO(3)$ geodesic — exact SLERP!)*
   Exact Jacobians (verified err `5.7e-10` to `1.1e-9`):
   $$\frac{\partial (\xi_t - \xi_{t-1})}{\partial \delta\phi_{t-1}} = +J_\ell^{-1}(\xi_{t-1}), \quad \frac{\partial (\xi_t - \xi_{t-1})}{\partial \delta\phi_t} = -\big(J_\ell^{-1}(\xi_t) + J_r^{-1}(\xi_{t-1})\big), \quad \frac{\partial (\xi_t - \xi_{t-1})}{\partial \delta\phi_{t+1}} = +J_r^{-1}(\xi_t)$$

3. **XRetarget-Style Correction Acceleration** (Eq. 8 — essential for preserving snappy punches/jumps/dance beats!):
   Let $R_t^{(0)}$ be the initial calibrated retarget pose (`retarget_smplh_to_rig`) and $\delta\phi_t^{\text{corr}} = \log((R_t^{(0)})^T R_t)$:
   $$r_t^{\text{corr}} = w_{\text{corr}}\,\big(\delta\phi_{t+1}^{\text{corr}} - 2\delta\phi_t^{\text{corr}} + \delta\phi_{t-1}^{\text{corr}}\big), \qquad \frac{\partial \delta\phi_t^{\text{corr}}}{\partial \delta\phi_t} = J_r^{-1}(\delta\phi_t^{\text{corr}})$$
   - Keep raw $w_v, w_a$ **light** (e.g., $w_v = 0.08\,\Delta t$, $w_a = 0.05\,\Delta t^2$ on body joints; $0.25\,\Delta t^2$ on root translation/orientation) solely to scrub monocular jitter.
   - Set $w_{\text{corr}}$ **stronger** (`0.5–1.0` rad$^{-1}$ on joints, `3.0 / h_T` on root translation): authentic source accelerations pass through unblurred, while constraint corrections (foot pinning, skull clearance, joint-limit clamping) automatically blend with $C^2$ smoothness across time!

---

## 4. Solver Architecture, Exact Linear Algebra & Empirical Runtime Benchmarks

### 4.1 Exact Banded-Cholesky + Schur-Complement Solver (100% Pure NumPy/SciPy!)

Look at the exact Hessian structure of the full-clip ($T=200$, $n_v=54$, $N = T n_v = 10{,}800$) nonlinear least-squares + PHR-ALM subproblem at every Levenberg-Marquardt step:
$$\begin{bmatrix} B + \mu I_N & U \\ U^T & D + \mu I_{2K} \end{bmatrix} \begin{bmatrix} \Delta Q \\ \Delta C \end{bmatrix} = -\begin{bmatrix} g_Q \\ g_C \end{bmatrix}$$
where:
- **$B \in \mathbb{R}^{N \times N}$ is symmetric positive definite and strictly block-pentadiagonal** with half-bandwidth $b_w = 2 n_v$ (`108` for $n_v = 54$):
  - Diagonal $n_v \times n_v$ blocks $(t, t)$: assembled in one vectorized BLAS call `np.matmul(J.transpose(0,2,1), J)` across all $T=200$ frames simultaneously (`4.4 ms`!), plus temporal diagonal contributions and LM damping $\mu$.
  - Off-diagonal blocks $(t, t+1)$ and $(t, t+2)$: strictly **block-diagonal** ($3\times 3$ / $2\times 2$ / $1\times 1$ per joint!) from temporal velocity, acceleration, correction-acceleration, and root-displacement terms!
- **$D \in \mathbb{R}^{2K \times 2K}$ is diagonal** ($D_{2a:2a+2} = w_{\text{stick}}^2 (\sum_{t\in\mathcal{J}_a} \alpha_t) I_2$), where $K \approx 6$–$14$ stance segments ($2K \le 28$).
- **$U \in \mathbb{R}^{N \times 2K}$ is tall-skinny** with nonzeros only on leg+root DoFs during active stance frames.

**Exact 4-line Schur-Complement Step using `scipy.linalg.cholesky_banded`:**
1. Factor $B_\mu = L L^T$ via `cb = scipy.linalg.cholesky_banded(ab, lower=False, check_finite=False)`.
2. Multi-RHS banded solve `[Y, z] = scipy.linalg.cho_solve_banded((cb, False), np.column_stack([U, -g_Q]), check_finite=False)`.
3. Tiny $2K \times 2K$ Schur solve: `S = D_mu - U.T @ Y`, `dC = scipy.linalg.solve(S, -g_C - U.T @ z, assume_a='pos')`.
4. Back-substitute: `dQ = z - Y @ dC`.

*(Note: For clips longer than $T > 300$, adopt XRetarget's overlapping windows — e.g. $W=200$ frames with $30$-frame smoothstep/SLERP overlap — so runtime scales strictly linearly $O(T)$!)*

### 4.2 Empirical Benchmarks on Target Machine (Windows 11, i5-12400F, NumPy 2.5.3, SciPy 1.16.2, PyTorch 2.9.1 CPU)

Measured directly on this host (`T = 200`, `nv = 54`, `J = 22`, `m = 90` residuals/frame, `K = 12` stance segments = `24` floating foothold anchors):

| Solver / Operation | Measured Time (Warm) | Est. Full 200-Frame Solve | Deps Needed Beyond REACH Core | Verdict |
|---|---:|---:|---|---|
| **Pure NumPy/SciPy Full-Clip Banded-Cholesky + Schur LM** (`bw = 2*nv = 108`, vel + acc + 24 anchors) | **36.8 ms** factor + **31.4 ms** Schur + **~8 ms** FK/Jac/JtJ = **~76 ms / LM iter** | **~0.9 – 1.5 s** (3–4 ALM outer $\times$ 4–5 LM inner iters) | **ZERO** (`numpy` + `scipy` only!) | **RECOMMENDED PRIMARY SOLVER** |
| Pure NumPy/SciPy Banded-Cholesky (`bw = nv = 54`, vel-only) | **124.2 ms** factor (`139.6 ms` w/ Schur) — **3.4× SLOWER than `bw=108`!** *(see Pitfall #1 below!)* | ~2.2 s | ZERO | **TRAP!** Avoid `bw <= 64` in OpenBLAS `dpbtrf`! |
| Pure NumPy/SciPy General Sparse LU (`scipy.sparse.linalg.splu`, `nnz=635k`) | 389 ms / iter | ~5.8 s | ZERO | 5× slower than Schur-Banded Cholesky |
| Pure NumPy/SciPy Per-Frame Dense Cholesky (Mode: fast live preview / no temporal coupling) | **4.2 ms** solve + **5.7 ms** FK/JtJ = **~10 ms / iter** across all 200 frames | **~80 – 120 ms** (8 iters, all 200 frames!) | ZERO | **RECOMMENDED FAST/PREVIEW MODE** |
| PyTorch CPU Batched Cholesky (per-frame only, no banded Cholesky op) | 2.3 ms solve/iter (but Python/autograd FK graph overhead is ~40–90 ms/iter) | ~0.5 – 1.2 s (per-frame); no native banded Cholesky for full-clip | `torch` (~2 GB wheel) | Worse ergonomics; no native LAPACK `dpbtrf` |
| JAX + `jaxls` (`pyroki` stack) | First-call XLA JIT compile: **8–25 s** on CPU; steady-state fast (~0.3–0.8 s) | 10–25 s cold (CLI run), ~0.5 s warm | `jax` (fragile on Windows), `jaxls`, `jaxlie`, `yourdfpy` | Bad fit for REACH Windows CLI + zero-URDF requirement |
| MuJoCo + Clarabel SQP (`XRetarget` stack) | **77.8 s** median / 180-frame window (paper §4.1, Xeon core) | **~86 s** / 200 frames | `mujoco`, `clarabel`, XML generator | ~60× slower + requires MuJoCo XML conversion |

### 4.3 Recommended Two-Tier Execution Pipeline in REACH
1. **Stage 0 — Analytical Calibrated Warm Start (`< 15 ms`)**:
   Run REACH's existing `retarget_smplh_to_rig` (`reachkit/retarget.py`) to compute $O_{\text{align},k}$, `s_leg`, target link orientations $\bar{R}_k(t)$, and initial joint states $q^{(0)}_{1:T}$, then project once onto anatomical 1/2/3-DoF manifolds (removing elbow varus/valgus & knee hyperextension at $t=0$). Because $q^{(0)}$ is already within $5^\circ$–$15^\circ$ of the optimum, LM converges in **12–18 total iterations** instead of 50+!
2. **Stage 1 — Coupled Spatio-Temporal PHR-ALM + Schur-Banded LM (`~1.0–1.5 s` / 200 frames)**:
   - Outer ALM loop: `max_outer = 4`, starting $\lambda = 0$, $\rho_0 = 200$, escalating $\rho \leftarrow \min(2\times 10^4, 4\rho)$ only on violated constraints; stop early when max joint-limit violation $< 0.005\text{ rad}$ ($0.3^\circ$) and max floor penetration $< 1.5\text{ mm}$.
   - Inner LM loop: `3–5` iterations per outer step with adaptive Nielsen trust-region damping ($\mu_0 = 10^{-3}$, step acceptance ratio $\rho_{\text{tr}} = \frac{\mathcal{L}(Q) - \mathcal{L}(Q \oplus \Delta Q)}{\mathcal{L}(Q) - m(\Delta Q)}$: accept if $\rho_{\text{tr}} > 0$, scale $\mu \leftarrow \mu \cdot \max(\tfrac{1}{3}, 1 - (2\rho_{\text{tr}}-1)^3)$; reject & $\mu \leftarrow 2\mu$ if $\rho_{\text{tr}} \le 0$).
   - **Single-pass self-collision integration**: REACH's skull ellipsoid, torso clearance boxes, and bilateral palm-center guard (`reachkit/intent.py:146-225, 578-608`) convert cleanly into smooth signed-distance inequalities $g_{\text{coll}}(q_t) \le 0$ inside the **same** PHR-ALM loop — eliminating the multi-pass hand/arm fighting in `intent.py`!
3. **Stage 2 — Exact Manifold Projection & Unmapped-Chain Replay (`< 5 ms`)**:
   Project final angles onto hinge/swing-twist bounds, rebuild `(T, J, 4, 4)` local & world transforms, and replay all 30 finger bones + secondary chains directly on solved parents.

---

## 5. Critical Numerical Stability Pitfalls & Exact Mitigations

1. **LAPACK `dpbtrf` OpenBLAS Blocking Cliff (`bw <= 64` is 3.4× slower than `bw = 108`!)**:
   Empirically observed on SciPy 1.16.2 / Windows OpenBLAS: `scipy.linalg.cholesky_banded` with `bw = 54` (`124 ms`) falls into the unblocked Level-2 BLAS routine `dpbtf2`, whereas `bw = 108` (`36.8 ms`) dispatches to blocked Level-3 BLAS (`dsyrk`/`dgemm`). Always include the acceleration term (`bw = 2*nv >= 96`) — you get $C^2$ temporal smoothness **and** 3.4× faster factorization! (If ever solving velocity-only with $n_v \le 64$, either pad bandwidth to 65 or use block-tridiagonal Thomas algorithm.)
2. **`SO(3)` Small-Angle Cancellation & Antipodal Singularity ($\theta \to 0$ and $\theta \to \pi$)**:
   - In `so3_exp`, `so3_log`, and $J_\ell^{-1}(\phi)$, switch to 4-term Taylor series for $\theta^2 < 10^{-2}$ (exact pattern in `mink/lie/so3.py:14, 202-268`), never $10^{-12}$ (subtractive cancellation in $1 - \frac{\theta}{2}\cot\frac{\theta}{2}$ starts losing digits around $\theta \approx 10^{-3}$).
   - At $\theta \to \pi$, $\cot(\theta/2) \to 0$ cleanly, **wait** — actually $\frac{\theta}{2}\cot(\frac{\theta}{2})$ is smooth at $\theta = \pi$, it blows up at $\theta \to 2\pi$! The singularity in `so3_log(R)` IS at $\theta \to \pi$ where $\sin\theta \to 0$ in $\frac{\theta}{2\sin\theta}(R - R^T)$: extract the axis via Shepperd's quaternion method (`2 * atan2(\|v\|, w) * v / \|v\|` with $w \ge 0$, exactly like `mink/lie/so3.py:181-189`) instead of `R - R^T`!
3. **Quaternion Double-Cover Discontinuity in Swing-Twist**:
   Always canonicalize $q \leftarrow -q$ if $w < 0$ before computing $\tau = 2\operatorname{atan2}(x, w)$ and $q_{\text{swing}}$, AND guard $a = \sqrt{w^2 + x^2} \ge 10^{-6}$ (only hit at $180^\circ$ swing, impossible inside human limits; if hit during a bad trial step, reject the LM step!).
4. **`arccos` Derivative Blowup in Clavicle / Angle Residuals**:
   Never differentiate $\arccos(\hat{u}^T \hat{v})$ directly (blows up as $(1 - x^2)^{-1/2}$ at rest or overhead). Use smooth functions of the dot product $\hat{u}^T \hat{v}$ directly (`smoothstep`/`tanh` in Sec. 3c) or `atan2(\|u \times v\|, u \cdot v)`.
5. **Knee-Lock Jacobian Singularity**:
   Without $\theta_{\text{soft}} = 7^\circ$ soft knee cushion + soft `w_root-z`, a 2-DoF/1-DoF leg locked to a floor anchor becomes rank-deficient at $\theta_{\text{knee}} = 0$. Pairing `r_knee-soft` with global LM damping $\mu$ + `w_root-z << w_gnd` guarantees smooth pelvis settling instead of explosive hip/knee velocities.
6. **Non-Symmetric / Non-PSD `B` Assembly Bugs**:
   Only fill the **upper** triangle of the banded storage array `ab` for `cholesky_banded(ab, lower=False)` (row `bw + i - j`, col `j` for $i \le j$), verify positive definiteness by keeping $\mu \ge 10^{-6}$ (never zero), and if `LinAlgError` ever triggers during a trial step, multiply $\mu \leftarrow 10\mu$ and retry.
7. **ALM Multiplier Windup on Conflicting Constraints**:
   If a user supplies an unreachable intent anchor colliding with a skull clearance zone, unconstrained $\lambda_m$ can wind up indefinitely. Cap $\lambda_m \le \lambda_{\max}$ (`1e4`) and $\rho_m \le 2\times 10^4$, which naturally implements an elastic L1 force ceiling (same physical behavior as `mink.Elastic`!) so infeasible targets yield smoothly without corrupting the rest of the body.
8. **Manifold Drift Over Iterations**:
   Accumulating $R \leftarrow R \exp([\delta\phi]_\times)$ over 20+ iterations accumulates `1e-15` orthogonality drift. Either store $SO(3)$ states as unit quaternions (renormalize $\|q\|=1$ after every update — cheaper and drift-free) or re-project $R$ via polar/SVD step every 5 iterations.
9. **Mixed-Unit Weight Scaling**:
   Position residuals have units of meters (`~0.01–0.1 m`) while rotation residuals have units of radians (`~0.05–0.5 rad`). Always normalize spatial length weights by target leg length $L_{\text{leg}}$ (e.g., $w_{\text{pos}}^{\text{eff}} = w_{\text{pos}} / L_{\text{leg}}$) so the exact same hyperparameter defaults work unchanged on a `1.15 m` stylized chibi and a `1.95 m` adult rig!

---

## 6. Inspected Sources & Exact References

1. **YanjieZe/GMR** (`master`):
   - `https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/motion_retarget.py` (L12–L353)
   - `https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/neck_retarget.py` (L1–L62)
   - `https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/kinematics_model.py` (L1–L306)
   - `https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/utils/smpl.py` (L16–L360)
   - `https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/ik_configs/smplx_to_g1.json` (+ `gr3`, `h1_2`, `adam`, `hi`, `k1`, `tienkung`, and full scan of all 28 configs)
2. **kevinzakka/mink** (`main`):
   - `https://github.com/kevinzakka/mink/blob/main/src/mink/solve_ik.py` (L15–L305)
   - `https://github.com/kevinzakka/mink/blob/main/src/mink/configuration.py` (L52–L385)
   - `https://github.com/kevinzakka/mink/blob/main/src/mink/elastic.py` (L11–L95)
   - `https://github.com/kevinzakka/mink/blob/main/src/mink/tasks/{task,frame_task,relative_frame_task,posture_task,damping_task,look_at_task,com_task}.py`
   - `https://github.com/kevinzakka/mink/blob/main/src/mink/limits/{configuration_limit,velocity_limit,collision_avoidance_limit}.py`
   - `https://github.com/kevinzakka/mink/blob/main/src/mink/lie/{base,so3,se3}.py`
3. **chungmin99/pyroki** (`main`):
   - `https://github.com/chungmin99/pyroki/blob/main/examples/{09_hand_retargeting,10_humanoid_retargeting,11_hand_retargeting_fancy,12_humanoid_retargeting_fancy}.py`
   - `https://github.com/chungmin99/pyroki/blob/main/examples/retarget_helpers/_utils.py` (L1–L216)
   - `https://github.com/chungmin99/pyroki/blob/main/src/pyroki/costs.py` (L1–L66)
   - `https://github.com/chungmin99/pyroki/blob/main/src/pyroki/_residuals/_residuals.py` (L1–L350)
   - `https://github.com/chungmin99/pyroki/blob/main/src/pyroki/_residuals/_pose_residual_analytic_jac.py` (L21–L258)
   - `https://github.com/chungmin99/pyroki/blob/main/src/pyroki/_robot.py` (L16–L178)
4. **XRetarget** (Yu Du, Huaijin Pi, Peng Zhang, Renjiao Yi, Ruizhen Hu, Shanshan Li, Kai Xu, Dec 2026):
   - Full paper: `https://arxiv.org/abs/2612.23821v1` (`https://arxiv.org/html/2612.23821v1`, `https://arxiv.org/pdf/2612.23821v1`, §3.1–§4.5, Eqs. 1–8, Tables 1–5)
   - Project page & repo: `https://sakuborder.github.io/XRetarget/`, `https://github.com/SakuBorder/XRetarget/blob/main/assets/js/method.js`
5. **Local REACH codebase**:
   - `pyproject.toml`
   - `reachkit/retarget.py` (L1–L516)
   - `reachkit/kinematics.py` (L1–L349)
   - `reachkit/contacts.py` (L1–L800)
   - `reachkit/intent.py` (L1–L655)
   - `reachkit/skeleton.py` (L1–L298)
   - `docs/METHODS.md` (L1–L68)
