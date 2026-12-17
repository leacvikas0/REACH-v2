<!-- Verbatim Cold Blind Critic Report (Stage 2 (Whole-Body IK) - Round 3 (PASS)) -->

# Cold Blind Critic Audit — REACH Stage 2 (Whole-Body Differential IK)

## 1. Verdict & Score
- **Verdict:** **PASS** (0 Blockers, 0 Majors, 6 Minors)
- **Score:** **8.8 / 10** (scoped strictly to Stage 2 Whole-Body Differential IK)

Stage 2 is mathematically sound, genuinely general, fast on CPU, 100% reproducible, visually cleaner than Stage 1 in foot grounding, shoulder rhythm, and wrist/forearm mechanics, and passes every adversarial probe (forearm axial sweeps, multi-window 88-bone `GeometryHook` SE(3) & global indexing, overlap foothold locking, and OOD real clips). Six concrete Minor edge-case bugs were found and verified numerically below—two of them (`alm.lam_hook` in-place mutation during line search and zeroed telemetry on single-window entry into the windowed branch) are cheap fixes worth landing before Stage 3 hooks in.

---

## 2. Anti-Cheating Audit
- **AST Import Purity:**
  - `reachkit/ik_solver.py` (3,902 lines): imports strictly `['__future__', 'dataclasses', 'inspect', 'math', 'numpy', 'pathlib', 'reachkit', 'scipy', 'time', 'typing']`. Zero MuJoCo, URDF, Pinocchio, PyBullet, PyTorch, CVXPY, CasADi, OSQP, `bpy`, or external QP solvers.
  - `tests/test_ik_solver.py` (1,261 lines): imports strictly `['__future__', '_fixtures', 'math', 'numpy', 'reachkit', 'scipy', 'tests', 'time', 'unittest']`. Zero external file reads.
- **Personal-Path / Clip-Name / Rig-Hardcoding Scan:**
  - `reachkit/ik_solver.py`: **0** personal paths (1 false-positive substring hit: `"silently"` on line 1725), **0** clip/rig names (2 false-positive substring hits: `"elimination"`/`"eliminating"` on lines 24 & 2082), **0** `chibi`/`elf` literals. Parameterization is computed purely from `(names, parents, rest, rest_tails)`.
  - `tests/test_ik_solver.py`: **0** personal paths, **0** clip names, self-contained synthetic benchmark.
- **Reproducibility vs Saved Artifact:**
  - Re-solving `stage1_wilor_hands/flowhmr_wilor.npz` + `elf_rest_mesh.npz` (`target_fps=24.0, floor_z=0.0`) reproduces `runs/ablation_v2/stage2_wholebody_ik/retargeted.npz` to float32 storage precision: `max_pos_diff = 2.980e-08 m`, `max_rot_diff = 2.980e-08`, and matches every reported metric in `stage2_ablation_summary.json` identically.
- **Visual Audit (`stage1_vs_stage2.mp4` & `stage1_vs_stage2_34.mp4`):**
  - Inspected full 8.0s at 4 fps plus high-FPS zooms (`6.3–7.8s` at 12 fps front, `2.0–4.4s` at 8 fps 3/4).
  - Stage 2 keeps both boots visibly planted and flat during stance (`00:02.000–00:03.250`, where Stage 1 drifts/tilts on the back boot), eliminates hunched/over-rotated clavicles (`41.45 -> 21.16 deg`), and removes wrist hyper-twist (`87.05 -> 0.00 deg` violation, `47.64 -> 3.44e-6 deg` elbow varus).
  - Verified the `stage2_ablation_summary.json` `max_limb_jump_deg = 44.33 deg` (`LeftForeArm`, `f163->164`, `t = 00:06.750 -> 00:06.833`) and `max_hips_step_m = 0.0268 m` (`f166->167`, `t = 00:06.92s`): both are real high-speed dance moves in the source video (double-arm whip already `38.49 deg` in unsmoothed FK / `36.99 deg` in SG5 Stage 1, plus `+5.8 deg` from offloading illegal wrist twist into pronation during a `109.9 -> 67.6 deg` elbow extension; pelvis step is a smooth bell curve `[0.0072, 0.0132, 0.0240, 0.0268, 0.0185, 0.0145] m` during a rapid lunge). No pop or branch flip is visible.
  - Explained the `stage2_kinematics.max_locked_sole_drift_mm` (`23.4 mm`, mean `0.75 mm` down 7.3x from Stage 1's `5.46 mm`) vs `stage2_solver_report.max_locked_foot_skate_mm` (`0.826 mm`): raw FlowHMR `foot_contacts >= 0.5` includes ramp edges and sliding/airborne contact transitions (worst raw p2p `13.31 mm` on `R_toe f166..191` at `h=4.3 mm`), whereas solver locked cores (`w >= 0.99`) independently measure exact `0.826 mm` (24 fps) and `0.969 mm` (30 fps; `6.297 mm` including ramp frames).

---

## 3. Findings

### Blockers
None.

### Majors
None.

### Minors
1. **In-place mutation of `alm.lam_hook` / `alm.rho_hook` during read-only line-search trials** (`reachkit/ik_solver.py:3033-3040`)
   - `_eval_and_assemble(..., need_hessian=False)` resizes and zeroes `alm.lam_hook[t]` / `alm.rho_hook[t]` in-place whenever `len(frame_inequalities(fstate)) != len(alm.lam_hook[t])`.
   - **Evidence:** Starting from `lam_hook[0] = [500., 500.]`, `rho_hook[0] = [1000., 1000.]`, `cost = 1328.04`, a single `need_hessian=False` trial call where active pairs temporarily change `2 -> 1` and back `1 -> 2` permanently wipes `lam_hook[0] -> [0., 0.]`, `rho_hook[0] -> [200., 200.]` and drops the cost of the **exact same state** from `1328.04` to `8.04`. Also, when `n_ih == 0`, line 3033 skips clearing stale `alm.lam_hook[t]`.
   - **Why Minor (not Major):** Not exercised when `geometry_hook is None`, and safe when Stage 3 fixes its broadphase inequality pair list in `pre_outer_pass` per outer iteration (standard PHR-ALM design). Still, trial evaluations (`need_hessian=False`) must never mutate `alm` in-place.

2. **All-zero placeholder telemetry returned when `window_trigger < t_src <= max(60, window_size)` and `target_fps is None`** (`reachkit/ik_solver.py:3708-3839`)
   - Entering the `else` branch at line 3708 with `t_src <= max(60, window_size)` yields `starts = [0]` (`windows_used = 1`). Lines 3802-3815 discard `tels[0]` and construct a zero-filled `tel` dict, while line 3839 gates telemetry recomputation on `if windows_used > 1 or did_resample:` (`False` here).
   - **Evidence:** Running `solve_wholebody_ik` on 180 frames of `12_tiktok_magnetic` with `WholeBodyIKConfig(window_trigger=120, window_size=200)` and `target_fps=None` returns `windows_used=1` with `max_floor_penetration_mm=0.0`, `max_locked_foot_skate_mm=0.0`, `clavicle_elevation_range_deg=[0.0, 0.0]`, `mean_head_orient_err_deg=0.0`, while actual measured values on the returned `world` are `pen=0.048 mm` and `clav=[-1.067, 18.976] deg`.
   - **Why Minor:** Impossible under default config (`window_trigger=240 > window_size=200`) or any config with `max(60, window_size) <= window_trigger`, and output kinematics are unaffected. Easy 1-line fix (`if t_src > eff_cfg.window_trigger or did_resample:` or reusing `tels[0]` when `windows_used == 1`).

3. **`swing_twist_and_jac` & `project_swing_twist` collapse to `0 deg` (falsely feasible) within `0.0001 deg` of `180 deg` swing** (`reachkit/ik_solver.py:261-278, 356-367`)
   - Clamping `a2 = np.maximum(w*w + x*x, 1e-12)` while computing `ys = (w*y - x*z) / a` shrinks `(ys, zs)` to `(0, 0)` as `a -> 0`.
   - **Evidence:** At `179.999 deg` swing: `sy = 179.999 deg`, `g = +4.4347`, `proj_ang = 57.296 deg` (exact). At `179.99999 deg`: `sy = 15.708 deg`, `g = -0.4624`, `max|J| = 1.571e6`. At `180.00000 deg`: `sy = 0.000 deg`, `g = -0.5000` (falsely feasible), `project_swing_twist` returns identity (`0.000 deg`). Handle `a_raw < 1e-6` explicitly via `ys = y, zs = z, theta_s = pi`.

4. **`stance_segments` count in report silently shrinks after `target_fps` resampling** (`reachkit/ik_solver.py:3846-3880`)
   - On `12_tiktok_magnetic`, the solver locks `28` stance segments at 30 fps (`target_fps=None` reports `stance_segments=28`), but at `target_fps=24.0`, `segs_eval` drops 6 short segments whose resampled locked core has `< 2` frames, and `tel.update(tel_final)` overwrites `stance_segments` to `22`. Should preserve `len(solved_segments)` (or report `evaluated_stance_segments` separately).

5. **Palm-forward `pron_center` clamped to `±70 deg` instead of `±90 deg`** (`reachkit/ik_solver.py:1051`)
   - On `elf_rest_mesh.npz` (`pron_to_neutral ≈ ±90 deg`), clamping `pron_center` to `±70 deg` yields `box = [-35, +175]` (L) / `[-175, +35]` (R), which is asymmetric around SMPL-H neutral (`[-125, +85]` deg). In Probe A `0 -> +115 deg`, `LeftForeArm` hits `+175 deg` early and pushes `26.5 deg` into the wrist while `RightForeArm` only uses `1.7 deg` wrist twist. Zero branch flip and still within `±30 deg`, so cosmetic/minor.

6. **Intermediate forearm twist bone warm-start offset on palm-forward rigs** (`reachkit/ik_solver.py:2096`)
   - `if model.parents[bi_h] == bi_fa:` skips updating `warm_local[:, bi_h]` when a twist bone (e.g., `LeftForeArmTwist`) sits between `ForeArm` and `Hand`, causing `warm_world[:, LeftHand]` to start `90.01 deg` off `target_R` (clamped to `30 deg` in `state0`). IK still converges to `0.02 deg` error (`lim_viol = 0.0`), leaving only a mild `w_corr_joint` bias.

---

## 4. Independent Verified Numbers

| Check / Probe | Key Independently Verified Numbers |
|---|---|
| **Unit tests (`test_ik_solver.py`)** | **23/23 PASS** in `13.146 s`; 200f synthetic chibi benchmark: `0.947 s`, `lim=0.0 deg`, `pen=0.896 mm`, `skate=0.307 mm` (`30 segs`), `clav=[1.908, 22.956] deg`, `head_err=0.248 deg`. |
| **Reproducibility (`12_tiktok_magnetic`, 24 fps)** | `max_pos_diff=2.980e-08 m`, `max_rot_diff=2.980e-08`; `wall=4.611 s`; cost `14591.39 -> 379.11` (`4/13` iters); `lim=0.0 deg` (S1: `87.05 deg`); `varus=3.44e-6 deg` (S1: `47.64 deg`); `pen=0.302 mm`; `skate=0.826 mm` (`0.969 mm` at 30 fps); `knee_min={L: 4.725, R: 17.387} deg`; `wrist_tw={L: [-30.0, 29.84], R: [-18.88, 30.0]} deg`; `clav=[-1.118, 18.854] deg`; `head_err=0.881 deg`. |
| **Probe A (Forearm sweeps on `elf_rest_mesh.npz`)** | 0->+115° straight: `max_dth2=2.96°(L)/2.95°(R)`, `max_wstep=2.97°`, `wrist_tw=26.5°/1.7°`; 0->-115° straight: `max_dth2=2.95°/2.98°`; -115->+115°: `max_dth2=5.91°/5.92°`; 0->+160°: `max_dth2=4.12°/4.16°`, `wrist_tw=30.0°`; 0->±115° @ 90° elbow flex: `max_dth2<=5.02°`, `max_wstep<=4.54°`, `lim=0.0°`. **Zero branch flips.** |
| **Probe B (Multi-window `120/100/30` + 88-bone `GeometryHook`)** | `windows_used=3`, `wall=4.796 s`; `pre_outer_pass` `frame_offset=[0, 70, 140]` (`8` calls); `FKFrameState.t` covers exact `0..239` (`7800` calls); **88/88 bones valid finite SE(3)**: `bad_shapes=0`, `nonfinite=0`, `max_det_err=7.327e-15`, `max_orth_err=7.327e-15`, parity vs `_state_to_full_world`: `pos=1.110e-16 m`, `rot=1.776e-15`; `stance_segments=28` (`==28` single-window, **0 duplicates**); `max_locked_foot_skate_mm=1.003 mm` (verified independently across all 28 segs & all 11 seam-crossing segs; worst seam seg `L_toe [34..74] = 1.003 mm`); `pen=0.688 mm`; `lim=0.0 deg`; `varus=2.56e-14 deg`; seam hips step `f69/99/139/169 = [0.0032, 0.0053, 0.0082, 0.0004] m`. Active 5-callback Stage-3 mock across 3 windows: `RightHandIndex3->Head` min dist `0.0454 m -> 0.1671 m`, `skate=0.981 mm`, `pen=0.210 mm`, `lim=0.0 deg`. |
| **Probe C — `07_springy_walk` (OOD, `180->144f`, 24 fps)** | `wall=1.057 s` (`1/4` iters); cost `4690.0 -> 99.7`; `skate=0.569 mm` (`16 segs`); `pen=0.801 mm`; `lim=0.0 deg`; `varus=2.46e-14 deg`; `knee_min={L: 5.596, R: 9.608} deg`; `wrist_tw={L: [-15.2, -1.36], R: [-2.85, 14.23]} deg`; `head_err=0.374 deg`; `max_limb_jump=15.91 deg` (FK `15.93 deg`). |
| **Probe C — `mina_muslin` (OOD, `240->192f`, 24 fps)** | `wall=1.994 s` (`2/7` iters); cost `12407.2 -> 112.9`; `skate=0.462 mm` (`12 segs`); `pen=0.272 mm`; `lim=0.0 deg`; `varus=3.44e-14 deg`; `clav=[-0.453, 23.935] deg`; `knee_min={L: 7.20, R: 9.135} deg`; `head_err=0.362 deg`; `max_limb_jump=16.70 deg` (FK `17.63 deg`). |
| **Probe C — `11_springy_groove` (OOD, `180->144f`, 24 fps)** | `wall=1.055 s` (`1/4` iters); cost `4917.7 -> 120.8`; `skate=0.779 mm` (`17 segs`); `pen=0.871 mm`; `lim=0.0 deg`; `varus=2.24e-14 deg`; `knee_min={L: 4.55, R: 6.88} deg`; `head_err=0.398 deg`; `max_limb_jump=19.43 deg` (FK `20.05 deg`). |
| **Edge Cases (`T=1/2/3`, `ground_mode='none'`, `0.35x`/`2.2x`/VRM/rotated Root, multi-window+24fps+gaze)** | All passed with `finite=True`, `det_err <= 6.22e-15`, `lim=0.0 deg`, `pen <= 0.645 mm`. |
