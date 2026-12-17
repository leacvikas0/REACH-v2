<!-- Verbatim Cold Blind Critic Report (Stage 1 (WiLoR 3D Hands) - Round 1) -->

# Cold Blind Critic Audit — Stage 1 (WiLoR Native 3D Hands -> FlowHMR SMPL-H Fusion)

## 1. Verdict & Score
- **Verdict:** **`FAIL`** (0 Blockers, **3 Majors**, 3 Minors — must fix the 3 Majors before advancing to Stage 2).
- **Score:** **7.2 / 10**

**Bottom line:** The core 3D math is genuinely solid — coordinate frames (`OPENCV_TO_FLOWHMR_NOMINAL`, `camera_RT` `w2c`), YZ-plane Left-hand mirroring (`M @ R @ M`), anatomical finger curl & thumb opposition signs, exact 50/50 forearm-wrist twist split, dependency purity, and out-of-distribution generalization to `mina_muslin` all held up under independent brute-force and 3D-FK verification. Visual fidelity in clean frames (e.g., `closeup_f0012.png`, `closeup_f0064.png`, `closeup_f0138.png`) is a huge leap over Stage 0's flat paddles.

However, **Stage 1 fails on three concrete, verified Majors**: (1) YOLO false positives on the dancer's **white boots (`cy = 600–612 px`, 286–409 px single-frame teleports)** hijack `wilor_modal.py`'s tracker for up to 5 consecutive frames AND fuse hallucinated boot-fingers into `flowhmr_wilor.npz` at **`w_fin = 1.00` (100% weight)** while `_compute_finger_velocity_gate` fires on **0 / 480 hand-frames**; (2) a confirmed **long-gap edge-hold step-discontinuity bug** (`29.39°` raw / `20.92°` smoothed snap) in `mano_fusion.py` when `0 < c_raw < finger_conf_low`; and (3) **zero unit tests** for `integrations/wilor_modal.py`'s tracker, deduplicator, and MANO sanitizer.

---

## 2. Anti-Cheating Audit
- **Clip Overfitting / Magic Paths:** **PASS** (within Stage 1 scope). Zero hardcoded test-clip branches or personal local usernames/paths in `reachkit/mano_fusion.py`, `integrations/wilor_modal.py`, or `tests/test_mano_fusion.py`. Cold run on `mina_muslin` (unseen by Stage 1 summary) generalized cleanly (`R_cal = 6.72°`, `median_residual = 17.16°`, 240/240 detected, `0` Right flips, `max_limb_jump_deg = 17.37°`). *(Out-of-scope note: untracked `tests/test_ik_solver.py` has `12_tiktok_magnetic` at lines 824, 832, 833, 870.)*
- **Dependency Purity (`reachkit/`):** **PASS**. AST-checked every `.py` file in `reachkit/`; zero `torch`, `torchvision`, `cv2`, `mediapipe`, `modal`, `bpy`, `ultralytics`, `smplx`, `pyrender`, or `trimesh` imports. `reachkit/mano_fusion.py` uses strictly stdlib + `numpy` + `scipy` + `reachkit`.
- **Hardcoded Credentials / Modal Profiles:** **PASS**. `integrations/wilor_modal.py` reads `MODAL_PROFILE`, `REACH_FLOWHMR_VOLUME`, `REACH_WILOR_GPU` from env/CLI; `--dry-run` verified locally at $0.
- **Metrics Integrity:** **PASS**. `stage1_ablation_summary.json` matches `fusion_report.json`, `retargeted_report.json`, and `glb_verify.json` byte-for-byte in structure/values (verified programmatically).
- **Test Authenticity:** **PARTIAL PASS**. All 15 tests in `tests/test_mano_fusion.py` run in `0.80s` and test genuine algebraic/FK/retargeting invariants (exact `M @ R @ M` FK mirroring, 180° swing-twist edge cases, 50/50 twist split drift `<1e-12 m`, Huber Wahba tilt recovery, 3-rig end-to-end retarget symmetry). **Gaps:** (a) long-occlusion test only sets `conf=0.0` (missing `0 < c_raw < 0.15`), (b) finger-glitch test only injects a 1-frame 140° all-15-joint explosion (missing multi-frame / spatial-teleport FPs), (c) `forbidden` set in `test_mano_fusion.py:149` omits `"bpy"`, and (d) **zero unit tests exist for `integrations/wilor_modal.py`**.

---

## 3. Findings (Blockers / Majors / Minors)

### Blockers
None. (Coordinate frames, chirality, SO(3) integrity, and non-pose key preservation are mathematically verified.)

### Majors (Must Fix Before Stage 2)

1. **[MAJOR-1] White-boot false-positive teleports (286–409 px) hijack the hand tracker and fuse boot-hallucinated fingers at 100% weight (`w_fin = 1.00`), while `c_vel_finger` is dead code (0/480 triggers)**
   - **Locations:**
     - `integrations\wilor_modal.py:378-446` (`associate_hands_across_frames`)
     - `reachkit\mano_fusion.py:608-659, 1058-1070` (`_compute_finger_velocity_gate`, decoupled finger gating)
   - **Evidence:**
     - `wilor_modal.py:348-356` filters detections only against the 1.25x **whole-person** bbox (which includes the feet/boots), and `wilor_modal.py:394-396` scores `scores[ci, s] = cls_s_conf + cont_bonus` with **zero maximum spatial jump / teleport rejection**. Whenever a real hand drops out, a YOLO detection on the dancer's **white boots (`cy = 600–612 px` out of `H = 682`)** is accepted AND immediately overwrites `last_center[s]` (`wilor_modal.py:432, 441`), giving subsequent boot frames a `+0.35` continuity bonus that **locks the tracker onto her boot**.
     - Independently verified on `magnetic_wilor_hands.npz` + `flowhmr_wilor.npz`: **9 boot frames** (`conf > 0.28`, `cy > 500 px`), of which **8 fuse into `flowhmr_wilor.npz` at `w_fin = 1.00` (100% blend weight)**:
       - **Right hand `f099–f103` (5 consecutive frames, `t = 3.30–3.43s`, 24fps `f079–f082`, `frame_0080.jpg`):** `286.6 px` jump at `f098->f099` to `cy = 606–608 px` (`conf = 0.62, 0.43, 0.47, 0.30, 0.54`, `bsz = 49–69 px`), then `296.3 px` jump back at `f103->f104`. All 4 frames `>0.30` enter `flowhmr_wilor.npz` at `w_fin = 1.00` (`FUSED_fin_mean = 22.2°–25.9°`, `max = 46.2°`)!
       - **Right hand `f063` (`t = 2.10s`):** `316.6 px` jump to `cy = 612 px`, `conf = 0.40`, `w_fin = 1.00` (`FUSED_fin_mean = 23.4°`, `max = 50.5°`), then `385.7 px` jump back.
       - **Left hand `f210` (`t = 7.00s`, 24fps `f168`):** `340.2 px` jump to `cy = 606 px`, `conf = 0.59`, `w_fin = 1.00` (`wilor_fin_mean = 60.2°`, `FUSED_fin_mean = 52.0°`, `max = 71.8°`).
       - **Left hand `f236–f237` (`t = 7.87–7.90s`, 24fps `f189–f190`):** `324.3 px` jump to `cy = 600–602 px` (`conf = 0.50, 0.45`), `w_fin = 1.00` (`FUSED_fin_mean = 35.6° / 32.2°`, `max = 50.5°`), then `408.8 px` jump to `cy = 192 px` at `f238`. **Visually confirmed in `frame_0189.jpg` and `stage0_vs_stage1.mp4` at `00:07.833`**: Stage 1 curls the raised upper Left hand into a boot-hallucinated fist while Source has both raised hands open!
     - Additional L/R proximity swaps observed on `magnetic`: `f182` (`dist_to_other_prev = 21.3 px`), `f205` (`bbox_R` is `13.6 px` from projected FlowHMR Left wrist vs `102.9 px` from Right wrist), `f230` (`dist_to_other_prev = 3.2 px`).
     - Why `mano_fusion.py` failed to catch a single one: `_compute_finger_velocity_gate` (`mano_fusion.py:612, 1059`) thresholds the **15-joint mean** at `55°/frame` using `min(d_prev, d_next)`. On `magnetic`, the actual 15-joint mean across all consecutive valid pairs maxes out at `45.5°` (L) / `39.1°` (R) (even when single joints jump `95.6°–100.9°`!), so **`c_vel_finger < 0.9` on literally 0/240 Left frames and 0/240 Right frames** — and `min(d_prev, d_next)` is structurally blind to any ≥2-frame plateau (`f099–f103`, `f236–f237`).
   - **Required Fix:**
     1. In `reachkit/mano_fusion.py`: add a **2D bbox-teleport / FlowHMR-wrist spatial consistency gate** (project `pos_fh_world[:, w_idx]` or robust 2D bbox trajectory + max-displacement rejection so 280–400 px jumps to boots/background get zeroed in BOTH `c_wrist_raw` and `c_finger_raw`), and fix `_compute_finger_velocity_gate` so it actually catches severe finger spikes (e.g., upper-quantile/max joint step or robust temporal median deviation rather than an unreachable `55°` 15-joint mean).
     2. In `integrations/wilor_modal.py`: prevent `associate_hands_across_frames` from blindly locking `last_center[s]` onto extreme single-frame teleports (and/or accept optional projected 2D FlowHMR wrists when available, or require track re-acquisition consistency rather than rewarding boot lock-in with `+0.35`).

2. **[MAJOR-2] Long-gap edge-hold creates a hard step discontinuity (`29.39°` raw / `20.92°` smoothed) when `0 < c_raw < finger_conf_low`**
   - **Locations:**
     - `reachkit\mano_fusion.py:740-752` (`_bridge_quats_and_weights`)
     - `reachkit\mano_fusion.py:996-1018` (wrist `c_wrist_smooth`)
     - `reachkit\mano_fusion.py:1061-1085` (finger `c_finger_smooth`)
   - **Evidence:**
     - `c_wrist_smooth` and `c_finger_smooth` are Gaussian-blurred from raw `c_raw` **before** zeroing invalid frames (`~valid_obs`, i.e., `c_raw < 0.15`).
     - Inside long invalid gaps (`gap_len > gap_slerp_max_frames = 15`), `_bridge_quats_and_weights` edge-holds `q_wilor[a-1]` for `t <= mid` and hard-switches to `q_wilor[b+1]` at `t = mid + 1`, assuming `w_out` decays smoothly to `0` (comment at line 741).
     - **Reproduced empirically:** a 20-frame invalid block with `conf = 0.325` (`c_finger_raw = 0.129 < 0.15`) transitioning from `5°` open hand to `85°` fist retains **`w_fin = 0.367` (37% weight!)** throughout the gap (never decays to 0) and snaps at `t = mid` (`f29->f30`) from **`1.84°` to `31.22°` (`29.39°` single-frame jump, `20.92°` even with `smooth_fingers=True`)**! Boundary gaps with `0 < c_raw < 0.15` similarly hold a stale pose indefinitely at up to `0.149/0.35 = 42.6%` finger weight.
   - **Required Fix:** Gate invalid frames to zero before Gaussian smoothing (e.g., `c_for_smooth = np.where(valid_obs, c_raw, 0.0)` before `gaussian_filter1d`, preserving smooth boundary fade-out/fade-in tails to true `0.0` at `mid`), and add a unit test with `0 < c_raw < finger_conf_low` across a >15-frame gap verifying `< 3°` max frame step and near-zero weight at `mid`.

3. **[MAJOR-3] Zero automated test coverage for `integrations/wilor_modal.py`**
   - **Location:** `integrations\wilor_modal.py` (1,361 lines; 0 tests in `tests/`).
   - **Evidence:** Pure-Python/NumPy functions (`associate_hands_across_frames`, `_cluster_duplicate_detections`, `sanitize_mano_pkl_bytes`, `mirror_left_rotmats`, `project_so3`, `_cam_crop_to_full_np`, `build_execution_plan`) have zero unit tests — directly allowing Major-1's boot-hijack tracker bug to ship undetected.
   - **Required Fix:** Add a fast local `$0` test module (e.g., `tests/test_wilor_modal.py`) covering duplicate-class clustering, L/R crossing disambiguation, boot/background teleport rejection, `mirror_left_rotmats` + `project_so3`, `sanitize_mano_pkl_bytes`, and `--dry-run` plan validation.

### Minors (Optional Polish)
1. **[MINOR-1] Brief Right Pinky dorsal hyperextension (`-25.7°`) & unsmoothed wrist fusion before `retarget.py`**:
   - In `retargeted.npz` (24fps), Right Pinky dips to `-18.2°`, `-25.7°`, `-25.5°` dorsal bend on `f019–f021` (`30fps f024–f026`, `Pinky1 Rz = -18.7°`). Across all 4-finger joints in `flowhmr_wilor.npz`, `0.17%` (L) / `1.01%` (R) dip below `-15°` and `0.00%` below `-30°`. Mild anatomical dorsal clamp (e.g. `>= -15°` on MCP/PIP/DIP) would eliminate this cleanly.
   - `mano_fusion.py:1049-1050` does not apply temporal smoothing to fused wrist/forearm poses (relying solely on `retarget.py`), contributing to `44.97°` max Left wrist step at 24fps `f160->f161` (though Stage 0 already had `36.07°` on that exact rapid K-pop flick beat; visually crisp in `frame_0160.jpg`->`frame_0161.jpg`).
2. **[MINOR-2] Upstream WiLoR blur mis-curl at `closeup_f0102.png` (`4.21s`)**:
   - At `f102` (`4.21s`), Source's raised Right hand is open/extended horizontally, whereas Stage 1 renders a tight closed fist due to motion-blurred 40px white-curtain crop (`magnetic_wilor_debug.png` `f127`, `conf=0.58`). Not a fusion bug, just worth noting honestly as a monocular blur limit.
3. **[MINOR-3] Purity test omission**:
   - `tests/test_mano_fusion.py:149` omits `"bpy"` from its `forbidden` set (verified `mano_fusion.py` does NOT import `bpy`, so just add `"bpy"` to the test guard).

---

## 4. Exact Independently Verified Numbers

### A. `magnetic` (`12_tiktok_magnetic`, `720x682 @ 30fps`, `T=240`, retargeted `24fps`, `T=192`)
- **WiLoR SO(3) integrity:** `det(go) = [1.000000, 1.000000]`, `det(hp) = [1.000000, 1.000000]`, max orthogonality error `1.19e-7` (fp32 machine eps) on both L & R.
- **Detection & bbox stats:**
  - Left: `209/240` (`>0`), `205/240` (`>0.28`), `conf` med `0.527` (`[0.251, 0.801]`), `bbox_max_dim` med `40.0 px` (`[21, 74]`).
  - Right: `221/240` (`>0`), `215/240` (`>0.28`), `conf` med `0.569` (`[0.256, 0.817]`), `bbox_max_dim` med `41.0 px` (`[23, 84]`).
- **Spatial jump / boot FP audit:**
  - Rapid bbox jumps `>60 px` in `<=3 frames`: **16** (Left), **12** (Right).
  - White-boot FPs (`cy > 500 px`, `conf > 0.28`): **9 total** (`L: f210, f236, f237`; `R: f063, f099–f103`), **8 fused at `w_fin = 1.00`**.
  - `_compute_finger_velocity_gate` frames with `c_vel_finger < 0.9`: **`0/240` (L), `0/240` (R)** (raw 15-joint mean step p50/p95/max = `15.1°/31.7°/45.5°` L, `14.2°/30.7°/39.1°` R; max single-joint step = `95.6°` L, `100.9°` R).
- **Anatomical curl & thumb signs (`flowhmr_wilor.npz` & `retargeted.npz`):**
  - `flowhmr_wilor.npz` 4-finger palmward curl (`-sgn * Rz`): Left `p5=-1.8°`, `p50=+21.4°`, `p95=+60.9°`, `max=+93.8°` (`<-30°: 0.00%`); Right `p5=-6.8°`, `p50=+19.5°`, `p95=+59.3°`, `max=+96.3°` (`<-30°: 0.00%`).
  - `retargeted.npz` 3D Elf palmward bend medians (Stage 0 -> Stage 1):
    - Left Index/Middle/Pinky: `-7.4°/-6.0°/-8.8°` -> **`+33.0°/+51.3°/+28.2°`** (max `+75.9°/+87.0°/+66.1°`).
    - Right Index/Middle/Pinky: `-4.9°/-2.2°/-6.0°` -> **`+29.2°/+43.9°/+30.8°`** (max `+73.9°/+87.5°/+59.1°`, Pinky min `-25.7°` at `f020`).
  - 3D Elf Thumb1->3 median `(distal, radial, palmward)` direction:
    - Stage 0: L `(+0.84, +0.77, +0.03)`, R `(+0.84, +0.81, +0.05)`.
    - Stage 1: L `(+0.94, +0.33, +0.25)`, R `(+0.95, +0.42, +0.25)` (cleanly symmetric palmward opposition).
- **Forearm twist & wrist continuity (`Stage 0` vs `Stage 1` `retargeted.npz`):**
  - ForeArm local delta p50/max: L `1.5° / 13.5°`, R `1.7° / 15.6°`.
  - Hand 3D world pos drift (after 24fps resampling+SG5): L med `0.027 mm` / max `0.810 mm`; R med `0.033 mm` / max `0.544 mm`.
  - Wrist local step p50/p95/max: L `7.37° / 21.97° / 44.97°` (at `f160`, S0 `36.07°`), R `7.17° / 22.55° / 37.82°` (at `f159`, S0 `31.60°`).
  - Finger local step p50/p95/max: L `6.63° / 20.00° / 39.45°` (at `f055`), R `6.20° / 19.07° / 35.68°` (at `f159`).

### B. Out-of-Distribution Generalization Check (`mina_muslin`, `540x720 @ 30fps`, `T=240`, retargeted onto `elf_rest.npz` @ 24fps)
- **Coordinate frame proof (`mina_muslin_vggt_camera.npz`):** `camera_RT_yup[0] == camera_RT[0] @ diag(1, -1, -1)` confirms `camera_RT` is exact OpenCV `T_w2c` and `OPENCV_TO_FLOWHMR_NOMINAL = diag(1, -1, -1)` is exact. Brute-force over all 24 proper cube rotations + mirror + transpose confirmed zero better frame convention.
- **Pre-`R_cal` wrist residual vs FlowHMR (`conf > 0.70`):** Left med `15.90°` (`n=197`), Right med `18.27°` (`n=190`).
- **Full `fuse_wilor_into_flowhmr` on `muslin`:**
  - `R_cal = 6.7175°` (`clamped=False`, `used_samples=453`, `median_residual=17.16°`).
  - Left: `240/240` detected, `232` wrist-valid, `237` finger-valid, `6` rejected flips, `mean_wrist_delta = 17.57°`, `max_wrist_pos_drift_m = 4.58e-16 m`, `max_world_wrist_rot_err_rad = 5.58e-16 rad`.
  - Right: `240/240` detected, `240` wrist-valid, `240` finger-valid, `0` rejected flips, `mean_wrist_delta = 22.94°`, `max_wrist_pos_drift_m = 4.44e-16 m`, `max_world_wrist_rot_err_rad = 6.91e-16 rad`.
  - Rapid bbox jumps `>60 px`: `1` (L, `60.0 px` during fast arm drop at `f127->f128`), `0` (R).
- **Retargeted `muslin` Elf smoothness & fidelity (24fps):**
  - `max_limb_jump_deg`: Stage 0 `17.63°` -> Stage 1 **`17.37°`**.
  - Hand pos drift S0 vs S1: L max `0.060 mm`, R max `0.604 mm`.
  - Wrist step p50/p95/max: L `1.35° / 8.83° / 14.40°`, R `2.82° / 9.45° / 15.37°`.
  - Finger step p50/p95/max: L `1.24° / 6.83° / 18.83°`, R `1.89° / 7.18° / 17.11°`.
  - Open waving hand at `f140/f153` (`5.8s/6.4s`): Right Index/Middle/Pinky palmward bend `+11°–18°` (open relaxed, zero backward inversion) vs curled peaks `+32°–67°`.

### C. Long-Gap Discontinuity Proof (`mano_fusion.py` counterexample)
- 20-frame gap (`f20..39`) at `conf = 0.325` (`c_finger_raw = 0.1286 < 0.15`), `5°` -> `85°` finger transition:
  - `smooth_fingers=False`: Index1 angle around midpoint `[1.84, 1.84, 1.84, 31.22, 31.22, 31.22]` -> **`29.39°` single-frame snap** at `f29->f30`.
  - `smooth_fingers=True`: `[1.84, 0.65, 9.36, 23.70, 33.71, 31.22]` -> **`20.92°` single-frame snap**.
