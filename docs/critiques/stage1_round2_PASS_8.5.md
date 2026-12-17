<!-- Verbatim Cold Blind Critic Report (Stage 1 (WiLoR 3D Hands) - Round 2 (PASS)) -->

# Cold Blind Critic Audit — REACH Stage 1 (WiLoR Native 3D Hands -> FlowHMR SMPL-H Fusion)

## 1. Verdict & Score
- **Verdict**: **PASS** (0 Blockers, 0 Majors, 5 Minors)
- **Score**: **8.5 / 10** (scoped strictly to Stage 1 hand/wrist/forearm extraction, math, smoothness, OOD generalization, and visual fidelity)

Core math, `w2c` camera convention, `M @ R @ M` chirality, exact 50/50 forearm twist split, 15° 4-finger dorsal clamp, counterfactual boot/swap zero-leak, long-gap midpoint zeroing, pure `reachkit/` dependencies, OOD `mina_muslin` generalization, and rendered close-up/video hand quality all hold up under independent verification. Five concrete, non-blocking Minors are flagged below (including one personal profile handle literal in a test regex that should be scrubbed before git commit, and a velocity-gate gap-division bypass worth tightening).

---

## 2. Anti-Cheating Audit
- **Reproducibility / Zero Bypass**:
  - Re-running `fuse_wilor_into_flowhmr` fresh from raw `flowhmr_latest.npz` + `magnetic_wilor_hands.npz` + `12_tiktok_magnetic_vggt_camera.npz` matches `runs/ablation_v2/stage1_wilor_hands/flowhmr_wilor.npz` bit-for-bit (`max_abs_diff_poses = 0.000e+00`, identical keys).
  - Re-running `retarget_smplh_to_rig` fresh from `flowhmr_wilor.npz` + `elf_rest_mesh.npz` matches `retargeted.npz` bit-for-bit (`max_abs_diff_world = 0.000e+00`).
  - All 30-bone Stage 0/Stage 1 metrics in `stage1_ablation_summary.json` reproduce identically (`93.60 / 67.38 / 11.85 / 36.21 / 44.99 deg`).
- **Dependency Purity (`reachkit/`)**:
  - Full AST scan across all 15 files in `reachkit/` confirms **zero** imports of `torch`, `torchvision`, `cv2`, `mediapipe`, `modal`, `ultralytics`, `smplx`, `pyrender`, or `bpy`. `reachkit/mano_fusion.py` uses only stdlib + `numpy` + `scipy` + `reachkit`.
- **Clip Overfitting & Credential/Profile Hygiene**:
  - Zero clip names (`magnetic`, `muslin`, `tiktok`, `elf`), user paths, Modal profiles, or API tokens in `reachkit/mano_fusion.py` or `integrations/wilor_modal.py`. Modal runner is parameterized (`MODAL_PROFILE`, `REACH_FLOWHMR_VOLUME`, `REACH_WILOR_GPU`, `--dry-run`, `scaledown_window=2`, `single_use_containers=True`, SHA256-verified downloads) and imports cleanly without `modal`/`torch`/`cv2`.
  - **Hygiene catch (Minor #1)**: `tests/test_wilor_modal.py:426` embeds the literal personal Modal profile name (`leacvikas0`) inside its negative-assertion regex in a file intended for git tracking. Scrub before commit.
  - (`stage1_ablation_summary.json` has local Windows paths, which is fine because `runs/` is in `.gitignore`.)
- **Test Authenticity**:
  - `tests/test_mano_fusion.py`: **18/18 OK** (1.16 s). `tests/test_wilor_modal.py`: **10/10 OK** (2.04 s).
  - Non-tautological checks cover real physical/algebraic invariants: FK mirror equivalence, 180° swing-twist singularities, 50/50 forearm twist zero position drift & zero world rotation error, 180° flip rejection (single/long/all-flipped), boot-teleport + L/R-swap rejection (reproj + camera-free fallback), sub-threshold long-gap midpoint zeroing, 15° dorsal clamp preserving thumb, off-center `R_ray` + moving-camera Wahba recovery, E2E retarget symmetry on `-Y` Mixamo & `+X` chibi rigs, Chumpy unpickler stubbing with zero `chumpy` installed, and CPU-only subprocess importability.

---

## 3. Blockers, Majors, Minors

### Blockers
None.

### Majors
None.

### Minors
1. **Personal Modal profile literal in tracked test file (`tests/test_wilor_modal.py:426`)**
   - `re.compile(r"leacvikas0", re.IGNORECASE)` leaks the author's real personal Modal profile handle into a tracked test file. Replace with a structural check (e.g., asserting no hardcoded `MODAL_PROFILE` default or matching `profile\s*=\s*["'][a-z0-9_-]+["']` excluding env lookups / `"(default)"`) so the personal handle never enters git history.

2. **Velocity gate silently disabled on frames adjacent to `>= 4`-frame gaps & 2-frame glitch plateaus (`reachkit/mano_fusion.py:593-601`, `648-664`)**
   - Both `_compute_velocity_gate` and `_compute_finger_velocity_gate` divide geodesic step by gap length (`angle / (tn - t)`) and take `min(d_prev, d_next)`. Because `SO(3)` geodesic angle is bounded by `180°`, any gap `>= 4` frames forces `angle / gap <= 45°/frame <= thresh`, guaranteeing `c_vel == 1.0000` regardless of spike severity on the adjacent frame.
   - **Independent proof (synthetic)**: A `120°` 1-frame wrist spike or `140°` 1-frame finger spike immediately before a 5-frame occlusion yields `c_vel[15] = 1.0000` and `c_vel_finger[15] = 1.0000`. A 2-frame `140°` finger glitch plateau also gets `c_vel_finger = 1.0000` on both frames because `d_next` / `d_prev` between the two glitch frames is `0°`.
   - **Independent proof (real `12_tiktok_magnetic`)**: At `L_WR f070->f071` (immediately before the `f072..` occlusion), FlowHMR moved only `3.49°` while raw WiLoR jumped `115.4°` (`delta = 85.4°`), yet `c_vel_wrist[71] = 1.000`, leaking a `41.61°` 1-frame wrist jump into `flowhmr_wilor.npz` (`f037->f038` also leaked `55.74°` after the `f035–36` flip gap). Rated Minor rather than Major because zero `>65°` pre/post-gap finger spikes occurred on either real clip, downstream 24 fps `retargeted.npz` smoothed `f071` below `29°`, `max_limb_jump_deg` improved on both clips, and 10 fps video inspection showed no visible wrist pops. Fix: only accept a neighbor side in `min(d_prev, d_next)` when `gap == 1` (or fall back to the `gap == 1` side whenever the other side spans a gap `>= 2`).

3. **Tracker boot-zone hijack on Frame 0 or after `gap_s > 10` (`integrations/wilor_modal.py:424-457`)**
   - When `last_center[s]` is `None` (frame 0) or `gap_s > max_teleport_gap (10)`, `has_track` becomes `False`, disabling both the foot-zone plunge gate and displacement guard.
   - **Independent proof**: A `conf=0.55` boot false positive (`y_rel=0.93`) on frame 0 (or after an 11-frame occlusion) hijacks the track and causes the tracker to reject **3 consecutive** `conf=0.80` real torso hand frames (`teleport_rejections=3`, `cr = [0.0, 0.0, 0.0]`) until `sqrt(gap_s)` grows `max_step` enough to recover. Mitigated downstream by `mano_fusion.py`'s palm-reprojection gate (zero boot leak), so Minor, but easy to harden by refusing to initialize/re-seed a track inside `y_rel >= 0.82` unless seen consecutively or remembering last upper-body `y_rel` across longer occlusions.

4. **Off-by-one weight clobber when `gap_slerp_max_frames == 0` on a 1-frame interior gap (`reachkit/mano_fusion.py:1051-1062`)**
   - For a 1-frame interior run (`a == b`), `mid = a`, so `mid + 1 == b + 1` is a **valid** frame outside the gap. When `max(w_out[mid], w_out[mid + 1]) <= 1e-4` (line 1060), line 1062 (`w_out[mid + 1] = 0.0`) zeroes out the valid neighbor `b + 1` (verified: `w[9]=1e-5, w[10]=0.0, w[11]=0.0`). Guard with `if mid + 1 <= b:` (and only append runs with `b > a` to `long_interior_runs`).

5. **Package API ergonomics (`reachkit/__init__.py`)**
   - `fuse_wilor_into_flowhmr` (and `mano_fusion` helpers) are not yet re-exported in `reachkit/__init__.py` (currently only importable via `reachkit.mano_fusion`).

---

## 4. Independent Numbers Verified

### Coordinate Frame, Camera Extrinsics & SO(3) Integrity
- **`camera_RT` is verified `w2c` (not transposed)** on `mina_muslin` frame 120 (`D = diag(1, -1, -1)`):
  - `||R @ D - R_yup|| = 0.00e+00`, `||t - t_yup|| = 0.00e+00`
  - vs transposed/left-mul hypothesis: `||D @ R - R_yup|| = 7.40e-03`, `||D @ t - t_yup|| = 9.93e-03`
- **Raw WiLoR SO(3) integrity** (`magnetic_wilor_hands.npz` & `muslin_wilor_hands.npz`): `finite=True`, `det = [1.000000, 1.000000]`, `max_orth_err <= 8.89e-08`.
- **Long-gap sub-threshold midpoint stress test**: Swept `gap_len in {16, 19, 20}`, `conf_smooth_sigma in {0.0, 1.5, 6.0, 12.0}`, both `for_fingers=True` and `False` with `c_raw = 0.14 < 0.15` -> **0 failures** (`max(w_out[mid], w_out[mid + 1]) < 1e-6`).

### `12_tiktok_magnetic` (240 f @ 30 fps -> 192 f @ 24 fps)
- **Counterfactual boot-teleport + L/R-swap zero-leak test**:
  - Identified all 9 white-boot frames still present in `magnetic_wilor_hands.npz` (`L: f210, f236, f237; R: f063, f099–f103`, all `y_rel = 0.92–0.95`, `d_own = 201–424 px`) + 4 L/R swap frames (`L: f230–231; R: f204–205`).
  - Replaced `global_orient` and `hand_pose` on all 13 frames with random `SO(3)` matrices and re-ran `fuse_wilor_into_flowhmr` -> **`max_abs_diff_poses = 0.000e+00 rad`** across the entire `(240, 52, 3)` clip!
  - Re-running current `wilor_modal.associate_hands_across_frames` on `magnetic`'s detections independently rejected **9/9** boot frames (`foot_zone_rejections = 9`, all 9 confs -> `0.0`).
- **Fusion invariants**:
  - `reproj_median_px = 12.599 px`, `R_cal = 13.7145°` (`used_samples = 316`, `median_residual_deg = 56.81°`)
  - Left / Right: detected `205 / 215`, wrist valid `124 / 134`, finger valid `176 / 195`, `mean_finger_blend_weight = 0.9039 / 0.9381`
  - Rejected spatial `5 / 7`, swap `2 / 1`, flip `64 / 75`, dorsal clamped `4 / 21`
  - Independent FK wrist position drift: **`2.88e-16 m` (L) / `2.75e-16 m` (R)**; world wrist rot err: **`6.89e-16 / 8.89e-16 rad`**
  - 4-finger dorsal cap: **`max_dorsal = 15.00°`** (both sides); palmar curl max `87.76° (L) / 84.34° (R)`; thumb unrestricted up to `89.11° (L) / 74.66° (R)`
  - Max fused swing `72.20° / 66.77°` (`<= 85°`); forearm twist absorbed `13.49° / 16.33°`
- **Temporal smoothness**:
  - 30 fps `flowhmr_wilor.npz`: `L_WR max = 55.74° (p99=43.22°, med=7.68°)`, `R_WR max = 47.73° (p99=36.39°, med=6.88°)`, `L_FIN max = 42.56° (p99=27.37°, med=5.66°)`, `R_FIN max = 41.80° (p99=26.65°, med=6.04°)`.
  - 24 fps `retargeted.npz` (30 mapped finger bones, Stage 0 -> Stage 1):
    - `finger_max`: `27.91° -> 93.60°`, `finger_p95`: `24.74° -> 67.38°`, `finger_std`: `0.34° -> 11.85°`
    - `finger_max_step`: `0.78° -> 36.21°`, `wrist_max_step`: `36.07° -> 44.99°` (`f160->f161` during fast arm drop; Stage 0 already `36.07°`), `max_limb_jump_deg`: `37.04° -> 36.99°` (improved).

### Out-of-Distribution Generalization: `mina_muslin` (540×720, 240 f @ 30 fps)
- **Fusion invariants**:
  - `reproj_median_px = 10.188 px`, `R_cal = 6.7175°` (`used_samples = 453`, `median_residual_deg = 17.16°`)
  - Left / Right: detected `240 / 240`, wrist valid `232 / 240`, finger valid `237 / 240`, `mean_finger_blend_weight = 0.9956 / 0.9982`, `0` spatial/swap rejections, dorsal clamped `11 / 5` (`max_dorsal = 15.00°`)
  - Independent FK wrist position drift: **`4.58e-16 m` (L) / `4.44e-16 m` (R)**; world wrist rot err: **`5.58e-16 / 6.91e-16 rad`**
- **Empirical L/R Chirality & Palm Normal Proof**:
  - Symmetric poses (`f000, f016, f143, f223`): mirror palm-normal error **`2.9°`, `8.1°`, `3.6°`, `3.7°`**; finger-shaft mirror error `4.6°–11.8°`.
  - Waving frames (`f175, f191`): Right palm normal `[+0.31, +0.06, +0.95]` / `[+0.29, +0.09, +0.95]` cleanly facing `+Z` (camera), Left palm normal `[-0.10, -0.99, +0.02]` cleanly facing `-Y` (down).
- **E2E Retarget onto `elf_rest.npz` (24 fps)**:
  - `max_limb_jump_deg`: `17.63° (Stage 0) -> 17.37° (Stage 1)` (improved)
  - `fin_max = 87.15° (p95 = 60.96°)`, `fin_max_step = 18.73° (p99 = 9.87°)`, `wr_max_step = 15.37° (p99 = 13.25°)`, `fa_max_step = 13.15°`, `100%` finite.

### Visual Inspection (`stage0_vs_stage1.mp4` @ 3 fps full + 10 fps slices `1.0–2.8s` & `6.2–7.2s`, close-ups `f0064/f0102/f0138`, debug sheets)
- Clear, natural upgrade from Stage 0's frozen paddle hands to expressive curled fists (`00:01.200`, `f0102`), soft cupped hands (`00:06.5–6.7s`), and cleanly splayed open fingers (`f0138` Left hand).
- Zero forearm candy-wrapper pinching, zero inverted finger curls, zero dorsal hyperextension breaks, and zero visible wrist pops in the rendered 24 fps clip.
