<!-- Verbatim Cold Blind Critic Report (Stage 2 (Whole-Body IK) - Round 1) -->

## Stage 2 Whole-Body Differential IK — Cold Blind Critic Audit Verdict

### 1. Verdict & Score
- **Verdict**: **`FAIL`** (0 Blockers, **3 Majors**, 3 Minors — fails the zero-Major PASS gate).
- **Score**: **`6.5 / 10`** (scoped strictly to Stage 2 Whole-Body IK).

The underlying differential IK engine is **genuine, fast, and mathematically real** — NOT a pass-through or fake wrapper. Analytic SO(3)/Swing-Twist/FK/objective gradients match finite differences to `< 1e-6`, Banded-Cholesky + Schur matches dense KKT to `< 1e-9`, native 30 fps manifold purity is exact (`det(R)=1.0`, `0.000 deg` elbow varus & knee non-hinge, `0.000 deg` limit violation), Head orientation tracks to `0.13–0.19 deg`, clavicles behave physiologically, and OOD generalization on `07_springy_walk` and `mina_muslin` cleanly slashes raw foot skate by 6–9x in 1.3–1.7 s.

However, independent forensics + direct video inspection uncovered **3 concrete Majors** that explain EVERY quantitative regression (`48.58 deg` limb jump, `0.0377 m` hips step, `35.96 mm` 24 fps locked sole drift, visible stance-switch hips lurches) AND break the Stage-3 `GeometryHook` seam on clips > 240 frames.

---

### 2. Anti-Cheating & Code Purity Audit
- **Dependency purity (`reachkit/ik_solver.py`)**: **PASS**. AST import scan found only `['__future__', 'dataclasses', 'math', 'numpy', 'pathlib', 'reachkit', 'scipy', 'time', 'typing']`. Zero `torch`, `jax`, `mujoco`, `cv2`, `bpy`, `modal`, or external QP libraries.
- **Clip overfitting / hardcoded profiles / personal paths**: **PASS**. Regex scan found zero clip names, rig names, or personal paths (`mina` matched only `"elimination"` at L24; `ablation` matched only a comment at L482).
- **Test authenticity (`tests/test_ik_solver.py`)**: **PASS (with 1 coverage blind spot)**. All 15/15 unit tests passed in `10.08 s` (200-frame synthetic chibi benchmark: `1.329 s`, `0.278 mm` skate, `0.234 mm` floor pen, `0.251 deg` head err). All Jacobian FD checks, dense KKT checks, and biomechanical law tests are genuine. **Coverage blind spot**: `test_elbow_varus_strictly_zero_and_forearm_carries_pronation` (`tests/test_ik_solver.py:690,699`) only tested a palm-down rig AND overrode `w_orient_forearm=0.5, w_orient_hand=5.0` (10:1) instead of default `3.0 vs 3.5`, missing Major #1; and `test_pluggable_geometry_hook_seam` only tested `T=10` (single window), missing Major #3.
- **Reproducibility**: **PASS**. Fresh `solve_wholebody_ik` on `stage1_wilor_hands/flowhmr_wilor.npz` + `elf_rest_mesh.npz` reproduced saved `stage2_wholebody_ik/retargeted.npz` to **`max|diff| = 2.980e-08`** (exact float32 storage precision) in **`3.448 s`** (reported `3.4477 s`; native 30 fps `3.234 s`).
- **Real solver vs fake pass-through**: **PASS**. Cost drops `5483.06 -> 1411.75` over 4 outer / 11 inner LM steps on `12_tiktok_magnetic` (`2759.07 -> 958.34` on `07_springy_walk`, `4669.61 -> 1658.99` on `mina_muslin`), and even *before* final hard projection (`enable_final_projection=False`), PHR-ALM achieved `1.621 deg` max limit violation and `0.486 mm` floor penetration.

---

### 3. Findings (Exact `file:line`, Frames, & Empirical Evidence)

#### Blockers
None.

#### Majors (3)

1. **[MAJOR-1] Forearm-vs-Hand Rest-Pose Palm Calibration Conflict Permanently Pins Both Wrists at the `+/-30 deg` Limit Wall on Palm-Forward Rigs & Amplifies Peak Forearm Jumps (`36.99 -> 48.58 deg`)**
   - **Location**: `reachkit/ik_solver.py:1931-1966` (`o_align`), `reachkit/ik_solver.py:437-438` (`w_orient_forearm=3.0`, `w_orient_hand=3.5`), `reachkit/ik_solver.py:1055-1056` (`tau in [-30, +30] deg`).
   - **Mechanism**:
     - On palm-forward rigs — including BOTH `elf_rest_mesh.npz` (`dot(rest_palm_nrm, tgt_fwd) = 0.980`) AND REACH's own `build_chibi_humanoid_rig()` (`dot = 1.000`) — the bind pose has palms rotated **~90 deg axially** from SMPL-H's palm-down rest pose.
     - `o_align[LeftForeArm/RightForeArm]` uses shaft-only `minimal_arc_rot` (0 deg axial roll alignment), whereas `o_align[LeftHand/RightHand]` uses full palm-normal `_make_triad` (~90 deg axial roll alignment).
     - Consequently, even on a **zero SMPL-H pose (`poses = 0`)**, `target_R[Hand]` demands `+90.38 deg / -90.31 deg` twist relative to `target_R[ForeArm]`. Because `LeftHand`/`RightHand` are hard-capped at `+/-30 deg` while `w_orient_forearm=3.0` resists pronating the forearm away from 0 deg roll, the forearm and hand fight constantly on every single frame:
       - **Zero SMPL-H pose (`elf_rest_mesh`)**: `IK_wrist_twist = +30.00 / -30.00 deg`, `IK_fa_pron = +29.41 / -29.61 deg`, leaving **`34.6 deg` ForeArm error AND `25.7 deg` Hand error at rest** (`34.4 / 25.3 deg` on `synthetic_chibi`).
       - **`12_tiktok_magnetic` (30 fps)**: `LeftHand` twist = `[+27.50, +30.00] deg` (**`rms = 29.965 deg`**), `RightHand` = `[-30.00, -29.02] deg` (**`rms = 29.983 deg`**). Mean world orientation error is **`29.32 deg` (`LeftForeArm`, max `49.66 deg`)**, **`29.34 deg` (`RightForeArm`, max `45.12 deg`)**, **`21.46 deg` (`LeftHand`, max `37.73 deg`)**, **`20.38 deg` (`RightHand`, max `34.47 deg`)**.
       - **`07_springy_walk` (OOD)**: `LeftHand` twist = `[+29.82, +30.00]` (`rms = 29.987 deg`), `RightHand` = `[-30.00, -29.89]` (`rms = 29.992 deg`).
       - **`mina_muslin` (OOD)**: `LeftHand` twist = `[+29.84, +30.00]` (`rms = 29.941 deg`), `RightHand` = `[-30.00, -29.62]` (`rms = 29.929 deg`).
   - **Direct impact on peak limb jump regression (`36.99 -> 48.58 deg`)**:
     - ALL top-9 world limb jumps in Stage 2 are `LeftForeArm`/`RightForeArm` (NOT knees or hips).
     - At 30 fps vs unsmoothed warm-start (`WarmStart_30fps`):
       - `f028->029 RightForeArm`: `27.61 deg -> 43.22 deg` (`ik_pron` whips `-74.4 -> -32.0 deg` = `+42.4 deg` in 1 frame vs `+28.0 deg` warm-start, because the forearm is pre-wound ~40 deg past its target feeding the saturated wrist).
       - `f134->135 LeftForeArm`: `28.64 deg -> 42.19 deg` (`ik_pron` whips `+38.8 -> +76.1 deg` = `+37.3 deg` in 1 frame vs `+22.9 deg` warm-start; `42.15 deg` at 24 fps `f107->108`).
       - `f204->205 LeftForeArm` (**`f163->164` at 24 fps = `48.58 deg`** vs Stage 1 `36.99 deg`): warm-start has `32.30 deg` (`w_varus = -35.4 -> -25.2 deg`, `w_flex = 101.9 -> 71.0 deg`), while Stage 2 spikes to `41.21 deg` at 30 fps (`ik_flex = 118.8 -> 77.9 deg` = `-40.9 deg` in 1 frame, `LeftArm` jumping `22.3 deg` vs `6.5 deg` warm-start).
   - **Fix**: Give `o_align[LeftForeArm/RightForeArm]` the hand's rest palm-normal axial alignment (or remove/downweight the axial-roll component of the forearm orientation residual around `u_fa` so `LeftHand`/`RightHand` cleanly drives forearm pronation without fighting bind-pose forearm roll).

2. **[MAJOR-2] Over-Damped Schur Anchor Block (`mu * D_diag`) + Knee-Projection-Corrupted `state0` Anchor Init Freezes Footholds `+66/-54 mm` Too Wide, Causing Visible Hips Rubber-Banding (`0.0177 -> 0.0377 m`) & 24 fps Landing-Frame Foot Snaps (`22.1–36.0 mm`)**
   - **Location**: `reachkit/ik_solver.py:1710` (`d_eff = D_diag + (mu * np.maximum(D_diag, 1.0) if diag_damping else mu)`), `reachkit/ik_solver.py:3016-3026` (overwriting `anchors` with `state0` FK soles), and `reachkit/ik_solver.py:3077,3155` (early inner-LM exit at `rel_drop <= 1.5e-3`).
   - **Mechanism (proven to the exact millimeter)**:
     1. FlowHMR's 3-DoF knees carry `24–43 deg` illegal valgus/twist (`f091`: `LeftLeg = 25.95 deg`, `RightLeg = 24.49 deg`). When `_project_world_to_state` projects `warm_world` onto `hinge1` knees without compensating hips, `state0` flings `LeftFoot` **`+89.1 mm` left** (`+0.0337 -> +0.1228`) and `RightFoot` **`-76.3 mm` right** (`-0.1991 -> -0.2754`) — spreading the chibi's stance **165 mm wider** (42% of its `394 mm` leg length!).
     2. Line `3018` then **overwrites initial `anchors` with `state0`'s corrupted sole positions** (`seg#09 L_toe = +0.154` vs warm `+0.059`; `seg#27 R_toe = -0.376` vs warm `-0.299`).
     3. Line `1710` then adds Marquardt diagonal damping `mu * D_diag` to the Schur anchor block. For a 30-frame stance segment with `w_stick_eff = 32 / 0.394 = 81.2`, `D_diag ~ 200,000`. In the true undamped Schur complement `S_0 = D - U^T B^{-1} U`, `U^T B^{-1} U` cancels ~99.5% of `D_diag`, leaving eigenvalue `~10^2–10^3`. Adding `mu * D_diag ~ 10,000–30,000` **over-damps `dC` by 10x–300x**, mathematically freezing the floating anchors near `state0`'s flung-out positions (`Lt_y(91) = +0.125`, `+66 mm` left; `Rt_y(212) = -0.351`, `-52 mm` right; compare `enable_contacts=False`: `+0.085` and `-0.318` with `hips_step = 0.0144 m`!).
   - **Numerical & visual evidence**:
     - **Stance Switch #1 (`f87->89` at 30 fps / `f69->71` at 24 fps, `t = 2.833–3.000 s`)**: `hips` whips **`+0.0299 m/frame`** (`+0.0243 m` at 30 fps vs `0.0094 m` warm-start) as `L_toe` snaps to `+0.125`. **Visually confirmed** in `stage1_vs_stage2.mp4` (`00:02.833 -> 00:02.917 -> 00:03.000`): visible sudden rightward body lurch and abnormally wide stance vs Stage 1.
     - **Stance Switch #2 (`f206->210` at 30 fps / `f165->168` at 24 fps, `t = 6.750–7.000 s`)**: `hips` whips **`-0.0377 m/frame`** (`-0.0326 m` at 30 fps vs `0.0137 m` warm-start — **2.3x regression!**), lunging **`104 mm` in 4 frames** (`f206..210`: `21.5 + 32.6 + 29.6 + 20.5 mm`) from `L_toe` anchor (`+0.023`, `+47 mm` left) to `R_toe` anchor (`-0.351`, `-52 mm` right). **Visually confirmed** in `stage1_vs_stage2_34.mp4` (`00:06.750 -> 00:06.833 -> 00:06.917 -> 00:07.000`): visible wide-legged lunge and over-stretched back leg vs Stage 1.
     - **Explains `35.96 mm` (`22.09 mm` raw-FC diam) vs `0.938 mm` locked foot skate**: At native 30 fps, Stage 2 dropped **0** FlowHMR contact frames and held raw-FC drift to `6.12 mm` max (`0.938 mm` interior). At 24 fps, `np.interp` on `foot_contacts` (`ik_solver.py:3548-3554`) emits `fc_24 = 0.58–0.76 >= 0.50` right on the landing ramp frame (`f70`, `f166`), where the rubber-banding hips yank the landing sole **`18.4–19.7 mm` in ONE single frame** (`L_heel f70->71: 19.72 mm`, `L_toe f70->71: 18.48 mm`, `R_toe f166->167: 19.25 mm`, while interior locked drift is only `0.74–2.16 mm`!).
     - **Counterfactual verification**: Testing `d_eff = D_diag + mu` (isotropic `mu` on anchors instead of `mu * D_diag`) immediately cut `max_hips_step` by **~30%** (`0.0326 -> 0.0228 m` at 30 fps, `0.0377 -> 0.0267 m` at 24 fps), pulled `Lt91` `+0.125 -> +0.097` and `Rt212` `-0.351 -> -0.337`, and improved floor pen (`0.486 -> 0.36 mm`) while preserving `0.96 mm` skate — even *before* fixing `anchors` init from `warm_world`.
   - **Fix**: (a) Do NOT multiply anchor `D_diag` by `mu` in `solve_banded_schur_step` (use tiny isotropic damping `D_diag + min(mu, 1e-3)` on `C` and update `pred_red` consistently); (b) initialize `anchors` from `warm_world` (already computed on L1832) rather than overwriting with knee-projection-corrupted `state0` on L3018.

3. **[MAJOR-3] Stage-3 `GeometryHook` Seam Is Broken in Windowed Mode (`t_src > 240` frames): Passes Local `0..W-1` Frame Indices Instead of Global `f0 + t`**
   - **Location**: `reachkit/ik_solver.py:3493-3508`, `reachkit/ik_solver.py:3062-3064`, `reachkit/ik_solver.py:2844-2853`.
   - **Evidence**: Tested `solve_wholebody_ik` in windowed mode (`T=240, window_trigger=120, window_size=100, window_overlap=30`, `windows_used=3`) with an audit `GeometryHook`:
     - `pre_outer_pass(world_pos_all, world_rot_all, outer_iter)` received `(outer_iter, len) = [(0, 100), (1, 100), (2, 100), (3, 100), (0, 100), ...]` with **no window start / `frame_offset`**.
     - `FKFrameState.t` passed to `frame_residuals` / `frame_penalties` / `frame_inequalities` stayed strictly in **`[0, 99]`** across all 3 windows (never `100..239`).
   - **Impact**: Any Stage-3 Interaction Mesh or per-frame geometry hook indexing source pose targets by `state.t` (which is the whole point of Stage 3) will silently apply frames `0..W-1` onto every subsequent window on any clip longer than 8 seconds (240 frames at 30 fps).
   - **Fix**: Thread `frame_offset: int = 0` into `_solve_window` and `_eval_and_assemble`, set `FKFrameState(t=frame_offset + t, ...)`, and expose `frame_offset` / `(f0, f1)` in `pre_outer_pass` (plus add a windowed `GeometryHook` unit test).

#### Minors (3)

1. **[MINOR-1] Unused `dt` Variable — Temporal Smoothness Ignores Clip FPS Completely** (`reachkit/ik_solver.py:473,2097,2626-2832`):
   - Comment L473 claims `# Temporal smoothness (unit-scaled by dt / dt^2)` and L2097 computes `dt = 1.0 / max(fps, 1.0)`, but AST confirms `dt` has **0 loads** in `_eval_and_assemble`. Empirically, `max|solve(fps=30) - solve(fps=60)| == 0.000e+00` (with contacts disabled). A 60 fps clip gets 4x stiffer acceleration smoothing than 30 fps.
2. **[MINOR-2] Post-Solve `resample_world_slerp` & Window Blending Leak `euler2` Elbow Varus (`0.29–0.32 deg`) and Make Reported Telemetry Stale** (`reachkit/ik_solver.py:3234,3357-3367,3515-3547`):
   - Native 30 fps output has exact `0.000000 deg` elbow varus and `0.486 mm` floor pen. After `resample_world_slerp(..., dst_fps=24.0)` (SO(3) SLERP does not preserve `Rx @ Ry`), saved `retargeted.npz` leaks **`0.285 deg` (`LeftForeArm`) / `0.316 deg` (`RightForeArm`)** varus (`0.162 deg` on `mina_muslin`) and floor pen rises from reported **`0.486 mm`** to actual **`0.592 mm`**.
   - In 3-window stitched mode (`W=100, ov=30`), overlap-spanning segments blend two different window anchors, increasing actual locked foot skate from reported `0.922 mm` to **`2.55 mm`** (`seg#25 R_toe [141..186]`) and **`2.39 mm`** (`seg#03 L_heel [88..124]`). Telemetry should be recomputed on the final stitched/resampled output, and `euler2` joints should resample/blend in `(th1, th2)` angle space.
3. **[MINOR-3] Unsmoothed Finger Replay (`smooth_window=0`), Unmeasured Bind Elbow Pre-Bend, & Missing Package Exports**:
   - `ik_solver.py:1884` calls `retarget_smplh_to_rig(..., smooth_window=0)`, so Stage 2's 30 WiLoR finger bones match unsmoothed FK to `0.000008 deg` but differ up to **`10.73 deg`** from Stage 1's `smooth_window=5` fingers (reintroducing raw WiLoR finger jitter).
   - `elf_rest_mesh.npz` has `14.55 / 13.82 deg` bind-pose elbow bend, whereas `LeftForeArm`/`RightForeArm` (`ik_solver.py:998`) ignores elbow `pre_bend` (unlike knees at L1114–1127).
   - `solve_wholebody_ik` / `WholeBodyIKConfig` / `GeometryHook` are not yet exported in `reachkit/__init__.py` or exposed in `reachkit/cli.py`.

---

### 4. Exact Independent Numbers Verified

#### A. Primary Clip: `12_tiktok_magnetic` (`flowhmr_wilor.npz`, 240f @ 30 fps -> 192f @ 24 fps, `elf_rest_mesh.npz`)
| Metric | Stage 1 (24 fps saved) | Stage 2 (30 fps pre-proj) | Stage 2 (30 fps post-proj) | Stage 2 (24 fps saved) |
|---|---:|---:|---:|---:|
| Wall time (re-run) | — | 3.234 s | 3.234 s | 3.448 s (`max\|diff\|=2.98e-8`) |
| `det(R)` / ortho err | `[1-9.5e-8, 1+8.9e-8]` | `1.0` / `6.66e-15` | `1.0` / `6.66e-15` | `[1-1.0e-7, 1+9.6e-8]` |
| Max joint limit viol | `87.05 deg` | `1.621 deg` | **`0.000 deg`** | **`0.000 deg`** |
| Knee min flex (L / R) | `3.05 / 17.49 deg` | `5.55 / 17.36 deg` | `5.55 / 17.36 deg` | `5.56 / 17.37 deg` |
| Knee non-hinge (L / R) | `43.54 / 32.54 deg` | **`0.000 / 0.000 deg`** | **`0.000 / 0.000 deg`** | `0.000002 deg` |
| Elbow varus max (L / R) | `40.16 / 47.64 deg` | **`0.000 / 0.000 deg`** | **`0.000 / 0.000 deg`** | `0.285 / 0.316 deg` |
| Wrist twist RMS (L / R) | `81.14 / 80.23 deg` | `30.09 / 30.04 deg` | **`29.97 / 29.98 deg`** (pinned!) | **`29.96 / 29.98 deg`** |
| Forearm pron RMS (L / R) | `20.20 / 18.51 deg` | `48.01 / 45.33 deg` | `48.01 / 45.33 deg` | `47.97 / 45.31 deg` |
| Clavicle elev range | `[-25.03, +13.36] deg` | `[-1.05, +19.97] deg` | `[-1.05, +19.97] deg` | `[-1.04, +19.64] deg` |
| Head / Neck orient err | — | `0.127 / 2.343 deg` | **`0.127 / 2.343 deg`** | — |
| ForeArm / Hand orient err | — | `29.3 / 20.8 deg` | **`29.3 / 20.9 deg`** | — |
| Floor penetration max | `0.286 mm` | `0.486 mm` | `0.486 mm` | `0.592 mm` (rep `0.486`) |
| Solver locked skate (28 segs) | — | `0.938 mm` | **`0.938 mm`** (full incl. ramps `6.12 mm`) | — |
| Raw-FC sole drift (max p2p / mean / max step) | `53.52 / 15.72 / 15.84 mm` | — | **`6.12 / 2.42 / 4.75 mm`** | `22.09 / 5.51 / 19.72 mm` |
| Max limb jump | `36.99 deg` (`LFA f163->164`) | `43.22 deg` (`RFA f28->29`) | `43.22 deg` (`RFA f28->29`) | **`48.58 deg`** (`LFA f163->164`) |
| Max hips step | `0.0177 m` (`f166->167`) | `0.0326 m` (`f207->208`) | `0.0326 m` (`f207->208`) | **`0.0377 m`** (`f166->167`) |

#### B. Out-of-Distribution Clip 1: `07_springy_walk` (`180f @ 30 fps` + `elf_rest_mesh.npz`)
- **Runtime / convergence**: `1.332 s` native (`1.408 s` w/ 24 fps resample), `windows=1`, `outer=2 / iters=7`, cost `2759.07 -> 958.34`, finite `True`, `det=[1.0, 1.0]`.
- **Anatomical integrity (30 fps)**: `max_joint_limit_viol = 0.000 deg`, `floor_pen = 0.186 mm` (`0.279 mm` at 24 fps), knees `min_flex = 5.66 / 9.47 deg` (`max_non_hinge = 0.000 deg`), elbows `max_varus = 0.000 deg` (`0.023 / 0.011 deg` at 24 fps), clavicles `[-0.55, +0.77] deg` (arms hanging down!), Head/Neck err **`0.183 / 2.448 deg`**.
- **Foot skate (16 raw-FC intervals)**: FK `34.43 mm` max (`21.07 mm` mean) -> Stage 2 IK **`3.64 mm` max (`2.33 mm` mean, `0.555 mm` locked interior)**.
- **Smoothness**: FK `13.09 deg` / `0.0184 m` -> Stage 2 IK `13.09 deg` / `0.0234 m` (24 fps: `15.91 deg` / `0.0282 m`).
- **Wrist saturation bug reproduced**: `LeftHand` twist `[+29.82, +30.00]` (`rms = 29.99 deg`), `RightHand` `[-30.00, -29.89]` (`rms = 29.99 deg`).

#### C. Out-of-Distribution Clip 2: `mina_muslin` (`240f @ 30 fps` + `elf_rest_mesh.npz`)
- **Runtime / convergence**: `1.658 s` native (`1.840 s` w/ 24 fps resample), `windows=1`, `outer=2 / iters=7`, cost `4669.61 -> 1658.99`, finite `True`, `det=[1.0, 1.0]`.
- **Anatomical integrity (30 fps)**: `max_joint_limit_viol = 0.000 deg`, `floor_pen = 0.137 mm` (`0.130 mm` at 24 fps), knees `min_flex = 7.24 / 8.84 deg` (`max_non_hinge = 0.000 deg`), elbows `max_varus = 0.000 deg` (`0.007 / 0.162 deg` at 24 fps), clavicles `[-0.50, +23.89] deg` (overhead arm lift!), Head/Neck err **`0.191 / 3.257 deg`**.
- **Foot skate (12 raw-FC intervals)**: FK `16.64 mm` max (`6.70 mm` mean) -> Stage 2 IK **`2.77 mm` max (`1.45 mm` mean, `0.501 mm` locked interior)**.
- **Smoothness**: FK `14.22 deg` / `0.0087 m` -> Stage 2 IK `14.74 deg` / `0.0158 m` (24 fps: `18.19 deg` / `0.0186 m`).
- **Wrist saturation bug reproduced**: `LeftHand` twist `[+29.84, +30.00]` (`rms = 29.94 deg`), `RightHand` `[-30.00, -29.62]` (`rms = 29.93 deg`).

### Recommended Fix Order Before Re-Audit
1. Fix **Major #2** (remove `mu * D_diag` anchor over-damping at `ik_solver.py:1710` + initialize floating anchors from `warm_world` rather than knee-projection-corrupted `state0` at `ik_solver.py:3018`).
2. Fix **Major #1** (align forearm `o_align` roll with hand rest palm normal — or relax forearm axial-roll tracking — and add elbow bind `pre_bend` + a palm-forward default-config wrist/forearm unit test).
3. Fix **Major #3** (pass `frame_offset` into `_solve_window` / `_eval_and_assemble` / `FKFrameState.t` / `pre_outer_pass`, plus add a windowed `GeometryHook` unit test).
4. Clean up Minors #1–#3 (`dt` scaling, angle-space `euler2` resampling + post-stitch/post-resample telemetry, optional finger smoothing, `__init__.py` export).
