<!-- Verbatim Cold Blind Critic Report (Stage 2 (Whole-Body IK) - Round 2) -->

# Cold Blind Critic Audit — REACH Stage 2 (Whole-Body Differential IK)

## 1. Verdict & Score
- **Verdict**: **`FAIL`** (0 Blockers, **3 Majors**, 6 Minors)
- **Score**: **`7.2 / 10`** (scoped strictly to Stage 2 Whole-Body IK)

The core single-window solver math, Jacobian accuracy, Schur-complement KKT solve, single-window grounding/zero-skate performance, elbow varus lock, knee hinge integrity, and OOD generalization on both `07_springy_walk` and `mina_muslin` are legitimately strong and visually clean. However, **3 concrete, reproducible Major bugs** break the Stage-3 `GeometryHook` contract, break palm-forward forearm pronation on ordinary palm-up gestures, and break the `<5 mm` zero-skate guarantee whenever multi-window stitching activates (`T > window_trigger`).

---

## 2. Anti-Cheating Audit — **CLEAN**
- **AST Dependency Purity**:
  - `reachkit/ik_solver.py` (3,765 lines): imports strictly stdlib (`__future__`, `dataclasses`, `math`, `pathlib`, `time`, `typing`), `numpy`, `scipy`, and `reachkit.*` (`contacts`, `kinematics`, `retarget`, `skeleton`). Zero MuJoCo, URDF, OSQP, CVXPY, Pinocchio, PyTorch, or `bpy`.
  - `tests/test_ik_solver.py` (1,065 lines): clean stdlib + `numpy` + `scipy` + `reachkit` + `tests._fixtures`.
- **Regex Scan (personal paths / clip names / profiles / frame hacks)**: Zero hits in `test_ik_solver.py`; only 2 benign docstring/comment mentions in `ik_solver.py` (L3 `"zero MuJoCo"`, L484 `"identity/ablation testing"`). Zero clip names, user paths, or magic frame indices.
- **Unit Test Authenticity**: Re-ran `python -m unittest discover -s tests -p "test_ik_solver.py" -v` -> **19/19 passed in 10.281 s** (200f synthetic chibi benchmark: `0.942 s`, `0.0 deg` limit violation, `0.896 mm` floor pen, `0.307 mm` locked skate). Analytic Jacobian FD checks (`<1e-6`), dense KKT equivalence (`<1e-9`), biomechanical sign tests across 3 coordinate conventions, and rest-pose identity tests are genuine and non-tautological. (Gaps noted under Majors 1–3 below.)
- **Reproducibility & Stale Telemetry Check**:
  - Re-running `solve_wholebody_ik` on `stage1_wilor_hands/flowhmr_wilor.npz` + `elf_rest_mesh.npz` (`target_fps=24.0, floor_z=0.0`) reproduces saved `stage2_wholebody_ik/retargeted.npz` to **`2.980e-08`** max abs diff (float32 storage precision) and matches `stage2_ablation_summary.json` verbatim (`iterations=13`, `outer=4`, `cost 14594.1128 -> 379.503`, `floor_pen=0.296 mm`, `skate=0.82 mm`, `clavicle=[-1.0, 18.846] deg`, `head_err=0.881 deg`, `max_limb_jump=44.37 deg`, `max_hips_step=0.0268 m`). Telemetry is **not stale**.
- **Direct Visual Inspection (`watch_video`)**:
  - Inspected `stage1_vs_stage2.mp4` full @ 3fps, `stage1_vs_stage2_34.mp4` full @ 3fps, plus 10fps zooms at `1.2-1.8s`, `2.6-3.2s`, and `6.5-7.3s`.
  - Boots stay cleanly planted without floor sinking or obvious knee pops; clavicles/shoulders read cleaner than Stage 1; stance switches at `2.6-3.2s` and `6.5-7.3s` are visually steady, with a slightly snappier hip lateral shift at `6.90-7.00s` (documented in Minor 2). (Arm-through-collar/hair overlap excluded per Stage-3 scope boundary.)

---

## 3. Findings (Blockers / Majors / Minors)

### Blockers
None.

### Majors (3 — blocking `PASS`)

1. **[MAJOR] `GeometryHook` Seam Passes Uninitialized `np.empty` Heap Garbage for 66/88 Bones (`pre_outer_pass` AND `FKFrameState`)**
   - **Location**: `reachkit/ik_solver.py:1559-1565` (`_compute_fk_batch`), `2952-2960` (`_eval_and_assemble`), `3161-3166` (`_solve_window`); gap in `tests/test_ik_solver.py:747-782`.
   - **Mechanism**: `_compute_fk_batch` allocates `pos = np.empty((T, J, 3))` and `rot = np.empty((T, J, 3, 3))` and skips all bones outside `model.body_bone_set` (i.e. all 30 finger bones + all 36 secondary hair/skirt/ear bones on the 88-bone rig). Those uninitialized `(T, J, 3)` / `(T, J, 3, 3)` arrays are passed directly to `geometry_hook.pre_outer_pass(...)` AND to `FKFrameState(pos=pos[t], rot=rot[t], bidx=model.bidx, ...)` even though `FKFrameState.bidx` exposes all 30 finger bones.
   - **Measured Evidence (on `elf_rest_mesh.npz`, 88 bones)**:
     - Across all 3 windows (`frame_offset = 0, 70, 140`), **66 / 88 bones (75%)** in `world_rot_all` had invalid non-SO(3) garbage matrices (e.g. `mixamorig:LeftHandMiddle1` had `det(rot) = -0.207675`, `pos = [4.99e-11, -3.04e-11, -3.92e-14]`).
     - Direct `FKFrameState` read of `state.pos[state.bidx["LeftHandMiddle3"]]` returned `[2.2936, 2.0773, -0.0094]` on call 1 (2.3 m away!) and `[0.4986, 0.4986, 0.4986]` on call 2; calling `state.point_jacobian(bi_f, state.pos[bi_f])` produced a **`2.7985`** max abs Jacobian error!
   - **Impact**: Any Stage-3 mesh-skinning (LBS over `0..J-1`) or fingertip interaction-mesh / self-collision `GeometryHook` will silently consume uninitialized memory (exploded vertices, NaNs, or corrupted Jacobians).
   - **Fix**: Whenever `geometry_hook is not None`, propagate the remaining non-body bones from `warm_local` in topological order inside `_compute_fk_batch` (or provide a full-skeleton FK path for hook calls) so all `J` bone transforms are valid `SE(3)`.

2. **[MAJOR] Palm-Forward Forearm Pronation `+-180 deg` Branch-Cut Flip (`209.9 deg` Single-Frame Elbow Snap)**
   - **Location**: `reachkit/ik_solver.py:1037-1063` (`_build_anatomical_rig_model`), `1501-1520` (`_project_world_to_state`), `3116` (`state0` init), `3466` (`_enforce_anatomical_manifolds`).
   - **Mechanism**: On palm-forward bind rigs (`elf_rest_mesh.npz`, `build_chibi_humanoid_rig()`), `pron_center = +70 deg` (Left) / `-70 deg` (Right), setting pronation box bounds to `[-35, +175] deg` (Left) and `[-175, +35] deg` (Right) — just `5 deg` from the `atan2` branch cut at `+-180 deg`. Because SMPL-H palm-down T-pose already sits at `+90 deg` relative to a palm-forward bind pose, an ordinary `+90 deg` palm-up supination from SMPL-H T-pose crosses `+180 deg` relative to bind. `_project_world_to_state` extracts `th2 = np.arctan2(m02 - m20, m00 + m22)` strictly in `(-180, +180]` **without unwrapping around `pron_center`**, then clamps `np.clip(th2, -35 deg, +175 deg)` -> wrapping `+181 deg -> -179 deg -> -35 deg`!
   - **Measured Evidence (Adversarial Probe A on `elf_rest_mesh.npz`)**:
     - Smoothly sweeping SMPL-H `LeftForeArm` axial angle (`poses[:, 18, 0]`) across `+88.9 deg -> +97.8 deg` (ordinary palm-up gesture) triggers an instantaneous **`209.9 deg` single-frame flip** at frames `28 -> 29` (`pron: +175.0 deg -> -34.9 deg`).
     - Worse, `_enforce_anatomical_manifolds` (`ik_solver.py:3466`) re-runs `_project_world_to_state(..., clamp_limits=True)` on every 24fps resample and window blend, re-triggering the flip even post-solve.
   - **Fix**: Unwrap `th2` around the midpoint `c = 0.5 * (box_min[1] + box_max[1])` (`th2 = c + ((th2 - c + pi) % (2*pi) - pi)`) prior to clamping in `_project_world_to_state` (and store `pron_center` explicitly).

3. **[MAJOR] Overlapping Window Stitching Breaks `<5 mm` Zero-Skate Guarantee (`0.965 mm -> 8.062 mm`, 8.4x Worse) and Double-Counts Overlap Segments (`28 -> 41`)**
   - **Location**: `reachkit/ik_solver.py:3472-3505` (`_blend_world_overlap`), `3620-3664` (window loop), `3649, 3729` (`solved_segments.extend`); gap in `tests/test_ik_solver.py:796-807`.
   - **Mechanism**: Each window independently solves its own floating foothold anchors `c_seg` and free horizontal root offset without seeding or pinning overlapping stance anchors from the prior window. When a stance spans an overlap boundary, Window A and Window B converge to different anchor coordinates, and `_blend_world_overlap` smoothly slides the planted boot across the 30-frame blend zone. Additionally, `solved_segments.extend(...)` concatenates segments from all windows without deduplication.
   - **Measured Evidence (`12_tiktok_magnetic`, `T=240`, `window_trigger=120, window_size=100, window_overlap=30`)**:
     - Global `FKFrameState.t` covered `0..239` cleanly (`True`) and `pre_outer_pass` received exact `frame_offset = [0, 70, 140]` (that part works!).
     - However, comparing no-hook windowed vs single-window on the identical 240f clip:
       - Single-window: `max_locked_foot_skate_mm = 0.965 mm`, `floor_pen = 0.094 mm`, `stance_segments = 28`.
       - Windowed (3 windows): `max_locked_foot_skate_mm = 8.062 mm` (**8.4x regression**, fails `<5 mm` target!), `floor_pen = 0.198 mm`, `stance_segments = 41` (inflated +46% by overlap duplicates).
     - Exact mid-stance sliding across the `[140..169]` overlap on all 4 soles:
       - `R_toe` `f30=[141..186]` (locked `[144..183]`): **`8.06 mm`**
       - `R_heel` `f30=[143..185]` (locked `[146..182]`): **`7.13 mm`**
       - `L_toe` `f30=[142..183]` (locked `[145..180]`): **`6.41 mm`**
       - `L_heel` `f30=[144..181]` (locked `[147..178]`): **`6.01 mm`**
     - `test_overlapping_window_stitching` never checked `max_locked_foot_skate_mm` or `max_floor_penetration_mm`.
   - **Fix**: Propagate solved foothold anchors (and/or soft boundary pose/root continuity from the prior window's overlap prefix) into the next window's initialization/anchors, and compute post-stitch telemetry on deduplicated global segments.

### Minors (6)

1. **[MINOR] Broad `except TypeError:` in `pre_outer_pass` double-invokes hooks with internal `TypeError` bugs** (`ik_solver.py:3163-3166`): Verified empirically — a hook raising `None + 1` inside `pre_outer_pass` was executed **2 times**. Inspect callable signature once instead of catching runtime `TypeError`.
2. **[MINOR] Unsmoothed WiLoR hand jitter amplifies ForeArm pronation spikes & fast stance-switch hips step on `12_tiktok_magnetic @ 24fps`** (`ik_solver.py:1952`, `2255-2260`, `476-477`):
   - `max_limb_jump_deg` regresses from Stage 1's `36.99 deg` to **`44.37 deg`** (`LeftForeArm`, `f24=164`, `t=6.833s`, flex `105.0 -> 62.7 deg`, raw warm_fa `32.3 deg`).
   - Specific WiLoR-driven pronation spikes where raw ForeArm barely moved: `LeftForeArm f24=36 (t=1.50s)` jumps `33.7 deg` vs Stage-1 `9.4 deg` (`pron 77.0 -> 104.2 deg` driven by `49.5 deg` raw WiLoR hand jump); `RightForeArm f24=160 (t=6.67s)` jumps `25.9 deg` vs Stage-1 `4.2 deg` (`pron -91.6 -> -124.0 deg` driven by `49.0 deg` raw WiLoR hand jump).
   - `max_hips_step_m` regresses from Stage 1's `0.0177 m` to **`0.0268 m`** (`+51%`, `f24=167`, `t=6.958s`, preceded by `0.0241 m` at `f24=166`) as `L_toe` releases right as `R_toe` plants (`fc: 0.0 -> 0.76 -> 1.05`) on a rapid lateral lunge.
   - Note: Both OOD clips (`07_springy_walk`, `mina_muslin`) match or improve Stage-1 smoothness, showing this is specific to noisy unsmoothed WiLoR hand input + fast stance transitions.
3. **[MINOR] `solve_banded_schur_step` silently drops `H_off2` entries with `c - r > 2`** (`ik_solver.py:1705, 1749-1752`): Verified via Probe D (`nv=57`, placing `H_off2[:, 0, 5] = 0.5` yields `6.06e-03` solve error because `band_row < 0` is silently skipped). Harmless for current joint-local (`<=3x3`) temporal blocks, but an unsafe silent-drop API footgun if a future caller passes cross-joint `H_off2`.
4. **[MINOR] ForeArm pronation posture prior regularizes toward `0.0` (palm-forward bind) instead of `pron_center`** (`ik_solver.py:2634-2645`): Creates a slight constant pull back toward palm-forward (`~5-8 deg` wrist twist RMS on neutral-arm OOD clips `07_springy_walk` / `mina_muslin`).
5. **[MINOR] `max_locked_foot_skate_mm` strips ramp frames (`wv >= 0.99`), masking touchdown/liftoff slide** (`ik_solver.py:3407-3418`): Reports `0.82 mm` on `12_tiktok_magnetic @ 24fps` while `L_heel` slides `8.85 mm` on onset ramp frame `f24=71` (`z=-0.06 mm, fc=1.04`) and `R_toe` slides `12.3 mm` on `f24=167` (`z=0.5 mm, fc=1.05`), explaining the gap vs `stage2_ablation_summary.json`'s external `max_locked_sole_drift_mm: 22.68 mm` (and our `13.13 mm` peak-to-peak on raw `fc >= 0.5`).
6. **[MINOR] Package API exports**: `solve_wholebody_ik` / `WholeBodyIKConfig` / `GeometryHook` are not yet re-exported in `reachkit/__init__.py`.

---

## 4. Exact Independent Numbers Verified

### A. `12_tiktok_magnetic` (`flowhmr_wilor.npz`, 240f @ 30fps -> 192f @ 24fps, `elf_rest_mesh.npz`)
| Metric | Stage 2 @ 24fps (Verified) | Stage 2 @ 30fps (Verified) | Stage 1 @ 24fps (Ref) |
|---|---:|---:|---:|
| Wall time / Iters (outer / LM) | `4.360 s` (4 / 13) | `4.255 s` (4 / 13) | — |
| Cost (init -> final) | `14594.11 -> 379.50` | `14594.11 -> 379.50` | — |
| Max diff vs saved `retargeted.npz` | `2.980e-08` | — | — |
| Max `det(R)-1` / Finite | `6.66e-15` / `True` | `6.88e-15` / `True` | — |
| Max joint limit violation | `0.000 deg` | `0.000 deg` | — |
| Elbow varus (L / R) | `0.000 / 0.000 deg` | `0.000 / 0.000 deg` | raw warm max `40.2 / 48.3 deg` |
| Knee non-hinge (L / R) | `0.000 / 0.000 deg` | `0.000 / 0.000 deg` | — |
| Knee flexion min–max (L / R) | `4.79–67.33` / `17.39–78.25 deg` | `4.77–67.43` / `17.37–78.70 deg` | — |
| Floor penetration (measured / reported) | `0.296 / 0.296 mm` | `0.094 / 0.094 mm` | `0.29 mm` |
| Locked foot skate interior (meas / rep) | `0.820 / 0.820 mm` | `0.965 / 0.965 mm` | — |
| Raw `fc>=0.5` step drift (max / mean) | `12.26 / 0.43 mm` (`R_toe f=167`) | `3.34 / 0.20 mm` | — |
| Wrist twist RMS (L / R) | `16.33 / 15.51 deg` | `16.50 / 15.64 deg` | — |
| Wrist twist `>=29 deg` sat (L / R) | `7.29% / 4.17%` | `7.92% / 6.25%` | — |
| ForeArm world orient err mean (L / R) | `16.10 / 12.23 deg` | `15.67 / 11.76 deg` (shaft `10.1/9.0`, roll `9.8/6.0`) | — |
| Hand world orient err mean (L / R) | `5.40 / 3.99 deg` | `2.86 / 1.39 deg` | — |
| Head world orient err mean | `0.881 deg` | `0.126 deg` | — |
| Clavicle elev range | `[-1.00, 18.85] deg` | `[-1.01, 18.99] deg` | max `41.45 deg` |
| `max_limb_jump_deg` | `44.37 deg` (`LeftForeArm f=164`) | `38.96 deg` (`LeftForeArm f=205`) | `36.99 deg` |
| `max_hips_step_m` | `0.0268 m` (`f=167, t=6.96s`) | `0.0228 m` (`f=208, t=6.93s`) | `0.0177 m` |

### B. OOD Generalization — `07_springy_walk` (`180f @ 30fps`, `elf_rest_mesh.npz`)
| Metric | Native 30fps | Resampled 24fps (144f) | Stage 1 @ 24fps |
|---|---:|---:|---:|
| Wall time / Iters (outer / LM) | `0.861 s` (1 / 4) | `1.040 s` (1 / 4) | — |
| Cost (init -> final) | `4691.72 -> 101.28` | `4691.72 -> 101.28` | — |
| Joint limit viol / Elbow varus / Knee non-hinge | `0.0 / 0.0 / 0.0 deg` | `0.0 / 0.0 / 0.0 deg` | — |
| Knee flexion min–max (L / R) | `5.59–116.34` / `9.49–97.39 deg` | `5.60–116.18` / `9.61–97.06 deg` | — |
| Floor penetration (meas / rep) | `0.851 / 0.851 mm` | `0.801 / 0.801 mm` | — |
| Locked foot skate interior (meas / rep) | `0.547 / 0.547 mm` | `0.569 / 0.569 mm` | — |
| Raw `fc>=0.5` step drift (max / mean) | `1.51 / 0.13 mm` | `6.61 / 0.26 mm` | — |
| Wrist twist RMS (L / R) / sat `>=29 deg` | `8.06 / 5.07 deg` (`0.0% / 0.0%`) | `8.06 / 5.06 deg` (`0.0% / 0.0%`) | — |
| ForeArm orient err mean (L / R) | `6.30 / 2.80 deg` | `6.39 / 3.03 deg` | — |
| Hand orient err mean (L / R) | `0.07 / 0.04 deg` | `1.08 / 1.05 deg` | — |
| Head orient err mean | `0.183 deg` | `0.374 deg` | — |
| `max_limb_jump_deg` / `max_hips_step_m` | `13.09 deg` / `0.0188 m` | `15.91 deg` / `0.0230 m` | `15.93 deg` / `0.0230 m` |

### C. OOD Generalization — `mina_muslin` (`240f @ 30fps`, `elf_rest_mesh.npz`)
| Metric | Native 30fps | Resampled 24fps (192f) | Stage 1 @ 24fps |
|---|---:|---:|---:|
| Wall time / Iters (outer / LM) | `1.738 s` (2 / 7) | `2.047 s` (2 / 7) | — |
| Cost (init -> final) | `12409.13 -> 115.49` | `12409.13 -> 115.49` | — |
| Joint limit viol / Elbow varus / Knee non-hinge | `0.0 / 0.0 / 0.0 deg` | `0.0 / 0.0 / 0.0 deg` | — |
| Knee flexion min–max (L / R) | `7.23–28.20` / `9.09–32.80 deg` | `7.23–28.12` / `9.12–32.42 deg` | — |
| Floor penetration (meas / rep) | `0.128 / 0.128 mm` | `0.130 / 0.130 mm` | — |
| Locked foot skate interior (meas / rep) | `0.481 / 0.481 mm` | `0.477 / 0.477 mm` | — |
| Raw `fc>=0.5` step drift (max / mean) | `0.95 / 0.03 mm` | `4.78 / 0.05 mm` | — |
| Clavicle elev range | `[-0.46, 23.94] deg` | `[-0.45, 23.94] deg` | — |
| Wrist twist RMS (L / R) / sat `>=29 deg` | `5.20 / 6.14 deg` (`0.0% / 0.0%`) | `5.20 / 6.13 deg` (`0.0% / 0.0%`) | — |
| ForeArm orient err mean (L / R) | `2.45 / 4.01 deg` | `2.53 / 4.14 deg` | — |
| Hand orient err mean (L / R) | `0.05 / 0.09 deg` | `0.59 / 0.94 deg` | — |
| Head orient err mean | `0.191 deg` | `0.362 deg` | — |
| `max_limb_jump_deg` / `max_hips_step_m` | `13.62 deg` / `0.0115 m` | `16.70 deg` / `0.0139 m` | `17.63 deg` / `0.0108 m` |

### D. Windowed `GeometryHook` Stress Test (`T=240, window_trigger=120, window_size=100, window_overlap=30`)
- `windows_used = 3`, `pre_outer_pass` (`outer=0`) `frame_offset = [0, 70, 140]` — **PASS**.
- Global `FKFrameState.t` exact set coverage == `0..239` (`count=240`) — **PASS**.
- Uninitialized `np.empty` bones in `world_pos_all` / `world_rot_all` / `FKFrameState`: **66/88 bones corrupted** — **FAIL (Major 1)**.
- Windowed locked foot skate (no hook): **`8.062 mm`** vs single-window **`0.965 mm`** (`segs: 41` vs `28`) — **FAIL (Major 3)**.
- Edge lengths `T=1, 2, 3`, `ground_mode="none"`, `include_hands=False`: all passed finite SE(3).

Audit scripts saved at:
- `<home>/.gemini\antigravity\brain\530ffd7d-a301-49ed-8c54-fc2d4685849f\scratch\audit_stage2.py`
- `<home>/.gemini\antigravity\brain\530ffd7d-a301-49ed-8c54-fc2d4685849f\scratch\diagnose_spikes.py`
