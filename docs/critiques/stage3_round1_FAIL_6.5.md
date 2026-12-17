<!-- Verbatim Cold Blind Critic Report (Stage 3 (Interaction Mesh & Clearance) - Round 1) -->

# Cold Blind Critic Audit — REACH Stage 3 (Interaction Mesh + Auto-Fitted Collision Clearance)

## 1. Verdict & Score
- **Verdict:** **FAIL** (`0` Blockers, `3` Majors, `3` Minors)
- **Score:** **6.5 / 10** (scoped strictly to Stage 3 + end-to-end integration with Stages 1–2)

The architecture, dependency purity, non-circular mesh penetration drop (78.8% reduction verified independently across all 32,255 vertices), Stage-2 invariant preservation, multi-window alignment, and out-of-distribution generalization are genuinely solid and un-gamed. However, **three concrete, reproducible Majors**—most visibly **arm-over-arm crossing teleports/flickers** (up to `156 mm` in 1 frame, visibly popping on video at `00:00.00–00:00.20s` and `00:04.875s` `f117`), **rigid shoulder-overlapping `Spine2` capelet lobes pushing arms out ~80–88 mm across 88% of the clip**, and a **62.7–100.0 mm Eberly ellipsoid interior focal-ellipse breakdown**—block a `PASS`.

---

## 2. Anti-Cheating Audit
- **Dependency purity (`PASS`):** AST import scan of `reachkit/geometry.py` found strictly `['__future__', 'dataclasses', 'math', 'numpy', 'pathlib', 'reachkit', 'scipy', 'time', 'typing']`. Zero `torch`, `jax`, `cv2`, `bpy`, `mujoco`, `trimesh`, `open3d`, `modal`, or `cvxpy`.
- **Clip/rig overfitting & personal paths (`PASS`):** Regex scan across `reachkit/geometry.py` and `tests/test_geometry.py` found zero personal paths, user/profile names, clip names (`tiktok`, `magnetic`, `mina`, `muslin`, `springy`), hardcoded frame indices, or hardcoded character dimensions. Only match for `\belf\b` is a generic comment at `reachkit/geometry.py:2093` (`# ... baked ponytails / long elf ears / hats!`).
- **Test authenticity (`PASS` with 1 coverage gap noted in Major #3):** `python -m unittest discover -s tests -p "test_geometry.py" -v` ran **19/19 OK in 14.37 s**. Tests genuinely check central FD Jacobians (`< 1e-6`), C2 barrier derivatives, batch-vs-single bit-identity (`< 1e-11`, incl. in-place buffer mutation), orphan immunity, skirt/sleeve/twin-tail auto-fit, non-uniform chibi zero T-pose energy, clap preservation, skull expulsion, reachability projection, and explicit `frame_offset` windowed parity. (Gap: Eberly test only checks `y2 = 0.0` and `y2 = 0.012`, missing the `1e-13 <= y2 <= 1e-7` focal boundary layer.)
- **Penetration audit integrity (`PASS — NOT gamed`):** My independent sparse-LBS 3-gate auditor on **ALL 32,255 vertices** of `elf_rest_mesh.npz` (48 frames, stride 4) and an independent random-seed stratified sample (`seed=2026`, `N=3,316`, all 192 frames) confirms Stage 3's drop is **real and actually larger** on uniform mesh density than `audit_mesh_penetration`'s FPS-sampled report (`audit_mesh_penetration` over-samples arms/hands relative to torso, making its reported `%` *more conservative*, not inflated):
  - All 32,255 verts @ 4 cm cutoff: Stage 0 `4.548%` -> Stage 2 `4.845%` -> **Stage 3 `1.025%`** (**-78.8%** vs Stage 2; `L_arm_hand` `251.4 -> 39.0` verts, `R_arm_hand` `110.5 -> 32.2` verts).
  - All 32,255 verts @ 15 cm cutoff (closes >4 cm deep-tunneling blind spot): Stage 0 `4.755%` -> Stage 2 `5.188%` -> **Stage 3 `1.231%`** (**-76.3%**; deep `>20 mm` verts `0.339% -> 0.159%`, max depth `50.6 -> 45.0 mm`).
  - Independent random seed (`seed=2026`, `N=3,316`, all 192f): Stage 0 `5.262%` -> Stage 2 `5.359%` -> **Stage 3 `1.637%`** (**-69.5%**).
- **Clap / close-hand preservation (`PASS`):** Across the 26 frames of `12_tiktok_magnetic` where source `LeftHand-RightHand` gap `< 40 mm` (min `-18.0 mm`, mean `13.0 mm`), Stage 3 actually brings palms *closer* than Stage 2 (`min/mean/max = 1.8 / 42.1 / 98.2 mm` vs Stage 2's `21.0 / 64.1 / 95.3 mm`) without blowing claps apart.

---

## 3. Findings (Blockers / Majors / Minors)

### Blockers
None.

### Majors

#### MAJOR #1 — Arm-Over-Arm Crossing Flip-Flop Teleports (Visible Pop/Flicker at `00:00.00–00:00.20s` & `00:04.875s` `f117`)
- **Locations:**
  - `reachkit/geometry.py:3180-3249` (`_precompute_hemisphere_ordering` only constrains distal-vs-axial `Head`/`Spine2`/`Hips`, omitting contralateral `LeftForeArm`/`RightForeArm` & `LeftHand`/`RightHand` ordering)
  - `reachkit/geometry.py:103-113`, `1516-1526` (`CONTRALATERAL_KEEP_PAIRS` / `is_primary_alm` omits cross-arm `LeftForeArm_vs_RightHand` and `LeftHand_vs_RightForeArm`, leaving `is_hard_core=False`)
  - `reachkit/geometry.py:2199`, `3971-4249` (frame-local `n_w` at `w_pen = 380` + Hard-ALM overpowers temporal smoothness when crossed forearm axes pass within millimeters of each other)
- **Visual Evidence (`watch_video`):**
  - `stage2_vs_stage3.mp4` @ native 24fps **`00:04.833 -> 00:04.875 -> 00:04.917`** (`f116 -> f117 -> f118`): at `00:04.875` (`f117`), Stage 3's right hand & left forearm visibly **pop/snap backward into the collar and stab through each other**, then snap back forward 1 frame later at `00:04.917`.
  - `stage2_vs_stage3_34.mp4` @ 15fps **`00:00.000 -> 00:00.067 -> 00:00.133 -> 00:00.200`**: the crossed arms visibly **flip-flop over/under each other twice in 4 frames** right at clip start.
- **Numerical & Ablation Evidence (`12_tiktok_magnetic`):**
  - Native 30fps `max_limb_jump_deg` regresses badly from **`38.93 deg` (Stage 2) -> `62.42 deg` (Stage 3)** (`LeftHand f21->22 = 58.79 deg`, `RightHand f29->30 = 57.67 deg`, `RightForeArm f28->29 = 56.87 deg`, `LeftArm f0->1 = 36.83 deg`). The 24fps summary (`45.83 deg` vs `44.33 deg`) hid part of this behind 30->24 SLERP blur, yet even at 24fps there are **7 single-frame hand teleports (`> 60 mm` and `> 2x` Stage 2)**: `RightHand` `f0: 156.3 mm` (vs S2 `30.2 mm`), `f2: 100.7 mm` (vs `37.5 mm`), `f23: 70.5 mm` (vs `25.5 mm`), `f86: 61.9 mm` (vs `16.1 mm`), `f115: 84.3 mm` (vs `10.4 mm`, **8.1x S2**); `LeftHand` `f0: 94.1 mm`, `f2: 99.8 mm`. At 30fps there are **16 such hand teleports** (`f0->1 RH: 154.1 mm` vs S2 `23.7 mm`; `f3->4 RH/LH: 120.1 / 114.8 mm` vs S2 `30.7 / 13.8 mm`; `f144->145 RH: 79.9 mm` vs S2 `8.2 mm`; `f146->147 RH: 61.3 mm` vs S2 `5.5 mm`).
  - **Root cause proven by subcomponent ablation (`target_fps=None`):**
    - Turning off collision (`enable_collision=False`, keeping IM + Ordering + ReachProj) eliminates the snaps completely (`RH f0..f4 steps = [23.6, 26.8, 29.0, 30.7, 40.3] mm`, matching Stage 2's `[23.7, 26.8, 29.0, 30.7, 40.2] mm`).
    - Turning off `Ordering`, `ReachProj`, or `IM` leaves `f0->1` at `154.1–155.0 mm` and `f144..147` at `79.9 / 61.3 mm`. Turning off `HardALM` reduces `f0->1` (`154.1 -> 106.1 mm`) and `f144->145` (`79.9 -> 7.6 mm`), but `f146->147` still snaps `76.0 mm`.
    - Forensic pair dump explains *why*: in Stage 2 at `f0-f1` and `f144-f148`, `LeftForeArm` (`r=55.7 mm`) and `RightForeArm` (`r=55.9 mm`, sum `111.6 mm`) cross dead-center (`phi = -107.4 mm` at `f0`, **`-111.4 mm` at `f147`** -> segment axes `0.2 mm` apart!). With no contralateral ordering constraint, `sdf_capsule_capsule`'s normal `n_w` flips 180° across adjacent frames (`RH.z = 0.518 -> 0.670 m` on `f0->1`; `RH.z = 0.686 -> 0.612 -> 0.604 -> 0.649 m` on `f144->147`). Then 30->24 SLERP interpolates halfway between the opposite-side frames `f146` and `f147` at `f117` (`t_src = 146.40`), dragging `RightHand` straight through the middle of `LeftForeArm`: **`LeftForeArm_vs_RightHand` worsens from `-17.11 mm` (Stage 2) and `-33.16 mm` (30fps Stage 3) to `-57.92 mm` at 24fps `f117`**, and because `LeftForeArm_vs_RightHand` has `is_hard_core=False` (`LeftHand_vs_RightForeArm` also hits `44.74 mm` across 40 frames), ALM never prevents it.

#### MAJOR #2 — Rigid Shoulder-Overlapping `Spine2` Capelet Lobes (`w = 1.0`) Causing 88%-of-Clip Residual Penetrations & Excessive Forward/Outward Arm Push
- **Locations:**
  - `reachkit/geometry.py:1399-1414` (`soften_rear_hanging` only softens lobes behind `core_w` and below `spine2_height`, leaving lateral shoulder-draped capelet/collar flaps at full `weight = 1.0`)
  - `reachkit/geometry.py:1984-2006` (`Spine2` residual lobes inherit `bone_idx = Spine2`, skeletal distance 3 from `ForeArm`, with `phi_floor = 0.0` calibrated only in T-pose)
- **Measured & Visual Evidence:**
  - World positions on `elf_rest_mesh.npz` bind pose: `LeftArm`/`RightArm` shoulders sit at `y = +0.0644 / -0.0605 m, z = 0.6774 m`, while auto-fitted `Spine2_lobe_1/2` sit at **`y = +0.0789 / -0.0766 m, z = 0.6390 m` (`1.5 cm` *laterally past* the shoulder joints!)** with huge `radii = [0.111, 0.080, 0.038] m` and **`weight = 1.0`**.
  - Because bind pose is A/T-pose (`LeftForeArm` at `y = 0.232 m`, `+34.3 mm` clear), `phi_floor = 0.0 mm`. The moment arms lower into any chest-front or relaxed pose, the puffy sleeves (`r = 55.8 mm`) collide continuously with these rigid shoulder-overlapping collar lobes:
    - `LeftForeArm_vs_Spine2_lobe_1`: **`49.96 mm` max (`167 / 192` frames = 87% of clip)**, `hard_alm=False`, `w=1.0`.
    - `RightForeArm_vs_Spine2_lobe_2`: **`42.00 mm` max (`169 / 192` frames = 88% of clip)**, `hard_alm=False`, `w=1.0`.
  - Consequence: mean hand displacement from Stage 2 -> Stage 3 is **`79.8 mm` (`LeftHand`, max `175.1 mm` @ `f20`)** and **`87.9 mm` (`RightHand`, max `158.6 mm` @ `f0`)**, inflating mean hand-to-Spine2 distance from `125.8 -> 184.8 mm` (L) and `147.2 -> 213.6 mm` (R).
  - Visually in `stage2_vs_stage3.mp4` (`00:04.875–00:05.875s`) and `stage2_vs_stage3_34.mp4` (`00:04.667–00:05.833s`), while Stage 3 fixes Stage 2's face/collar burial cleanly, the arms are pushed noticeably far forward/wide like a stiff boxer/zombie guard compared to the dancer's tucked-in elbows.

#### MAJOR #3 — Eberly Ellipsoid Solver Silent Precision Breakdown Near Interior Focal Ellipse (Up to `62.7–100.0 mm` Error)
- **Locations:**
  - `reachkit/geometry.py:410-450` (`_eberly_secular_root_3d`: 28 iters from midpoint `t = -0.5` cannot resolve `t* = -1 + O(z2)` inside the focal ellipse when `z2` is small)
  - `reachkit/geometry.py:476-481` (`_closest_point_ellipsoid_octant`: sends `y2 > 1e-14 * e2` into the 28-iter solver)
  - `reachkit/geometry.py:697-724` (`_sdf_spheres_ellipsoids_batch`: 22 iters, `special` guard only triggers for `z2 < 1e-8`)
  - `reachkit/geometry.py:851-880` (`_sdf_points_ellipsoid_batch`: clamps `z2_s = max(z2, 1e-7)` with only 14 iters and NO focal-lift branch — used inside `_fit_residual_multi_lobes`)
- **Numerical Evidence** (ellipsoid `radii = [0.20, 0.15, 0.10]`, `pt = [0.05, 0.03, y2]`, analytical ground truth at `y2=0`: `phi = -0.091906 m`):
  - `_sdf_points_ellipsoid_batch` at `[0, 0, 0]` (center): returns **`-0.000000 m`** vs exact `-0.100000 m` (**`100.0 mm` error — full center collapse** despite docstring). At `[0.05, 0.03, 0]`: **`62.69 mm` error**. Even at `y2 = 1e-3 m` (`1 mm`): **`4.15 mm` error** (`-0.086809` vs `-0.090957`).
  - Scalar `sdf_sphere_ellipsoid`: at `y2 = 1e-12` returns `-0.029224 m` (**`62.68 mm` error**, `surf_err = 0.759` — witness point is NOT on the ellipsoid!); at `y2 = 1e-10` -> **`46.36 mm` error** (`surf_err = 0.637`); at `y2 = 1e-7` -> **`0.81 mm` error** (`surf_err = 0.0148`).
  - Batch `_sdf_spheres_ellipsoids_batch`: at `y2 = 1e-8` (`z2 = 1e-7`, bypasses `z2 < 1e-8` fallback) -> **`37.73 mm` error**; at `y2 = 1e-12` -> **`62.68 mm` error**.
  - (Mitigating context: on `12_tiktok_magnetic`, `0` real interior queries hit `z2 < 1e-4`, so it did not trigger on that clip, which keeps this a Major rather than a Blocker — but it breaks the exact-Eberly contract and degrades `_fit_residual_multi_lobes`.)

### Minors
1. **Asymmetric `round_cone`-vs-`round_cone` evaluation** (`reachkit/geometry.py:1150-1158`, `2798-2814`): unlike `ellipsoid`-vs-`ellipsoid` (symmetric `0.5 + 0.5`), `round_cone`-vs-`round_cone` only evaluates A's 3 inscribed spheres against B, which can under-detect rim-vs-body contacts when a tapered limb meets a wide flared skirt.
2. **Deep residual penetrations on softened hair & hard-ALM pairs**: `RightForeArm_vs_Head_lobe_1` (`w=0.35`) still hits `52.32 mm` (`71` frames) on `12_tiktok_magnetic` and `58.87 mm` on `mina_muslin`, and hard-ALM pairs `LeftForeArm_vs_RightForeArm` (`27.13 mm @f003`) and `LeftHand_vs_RightHand` (`26.45 mm @f126`) still exceed 25 mm after 4 outer ALM iterations.
3. **Minor code hygiene**: dead `if ...: pass` branch at `reachkit/geometry.py:3212-3214`; generic comment `"elf ears"` at `reachkit/geometry.py:2093`.

---

## 4. Exact Independent Numbers Verified

### A. `12_tiktok_magnetic` (`flowhmr_wilor.npz` + `elf_rest_mesh.npz`, `target_fps=24.0`, 192f)
- **Exact reproducibility vs saved `retargeted.npz`:** `max |w3 - w3_saved| = 2.980e-08`
- **Batch vs single-frame path parity (`target_fps=None`):** `max |w3_full - w3_single| = 8.829e-07`
- **Timings:** `fit = 117.61 ms`, `guidance_init = 1.029 s`, `solve = 6.913 s` (`total = 7.942 s`, `iters=13`, `outer=4`)
- **Stage-2 invariants preserved:**
  - `max_joint_limit_violation_deg`: **`0.0 deg`**
  - Independent elbow varus: **`0.00000 deg`** (Stage 2 saved was `0.01774 deg`)
  - `max_locked_foot_skate_mm`: **`0.839 mm`** (`< 2 mm`)
  - `max_floor_penetration_mm`: **`0.256 mm`** (`< 1 mm`)
  - `mean_head_orient_err_deg`: **`1.86 deg`** (head delta S3 vs S2: mean `1.37 deg`, p95 `3.72 deg`, max `8.32 deg @f21`)
- **Smoothness:**
  - 24fps: `max_limb_jump_deg = 45.83 deg` (S2: `44.33 deg`), `max_hips_step_m = 0.0264 m` (S2: `0.0268 m`)
  - 30fps native: `max_limb_jump_deg = 62.42 deg` (S2: `38.93 deg`), `max_hips_step_m = 0.0224 m` (S2: `0.0228 m`)
- **Independent non-circular penetration audits (`elf_rest_mesh.npz`, 32,255 verts, 62,831 faces):**
  - All 32,255 verts, 48f (4 cm): S0 `4.548%` | S2 `4.845%` | **S3 `1.025%`** (raw `1.079%`)
  - All 32,255 verts, 48f (15 cm): S0 `4.755%` | S2 `5.188%` | **S3 `1.231%`** (raw `1.284%`, deep>20mm `0.159%`, max `45.0 mm`)
  - Random stratified (`seed=2026`, `N=3,316`, 192f, 4 cm): S0 `5.262%` | S2 `5.359%` | **S3 `1.637%`**
  - Built-in `audit_mesh_penetration` (24fps / 30fps): S3 `prim_max = 57.925 mm` (`LeftForeArm_vs_RightHand @f117`) / `52.317 mm` (`RightForeArm_vs_Head_lobe_1 @f80`), `pair_f = 863` / `1065`, `mesh_vert = 3.613%` / `3.531%`.

### B. Multi-Window Stress Test (`12_tiktok_magnetic`, `window_trigger=120, window_size=100, window_overlap=30`)
- **`windows_used = 3`**, final `frame_offset = 140`, wall `9.09 s` (24fps)
- `lim = 0.0 deg`, `varus = 0.00000 deg`, `floor = 0.484 mm`, **`skate = 0.866 mm`** (`< 2.5 mm`), `head = 1.955 deg`
- 30fps seam jumps: Seam 1 (`f68..102`) = `21.56 deg`, Seam 2 (`f138..172`) = `25.10 deg`, 30fps `skate = 0.995 mm`, `floor = 0.258 mm`
- 1-Win vs 3-Win position diff: `mean = 4.71 mm`, `p95 = 13.98 mm`, `max = 46.29 mm`
- Penetration parity: 3-Win `prim_max = 53.637 mm`, `pair_f = 857`, `mesh_vert = 3.597%` (matches 1-Win `57.925 mm`, `863`, `3.613%`).

### C. Out-of-Distribution Generalization (`elf_rest_mesh.npz`, 30fps)
1. **`mina_muslin` (WiLoR-fused via `fuse_wilor_into_flowhmr`, 240f):**
   - S3 timing: `init = 0.77 s`, `solve = 5.56 s` (`iters=11`, `outer=4`)
   - S2 -> S3 invariants: `lim = 0.0 -> 0.0 deg`, `varus = 0.0000 deg`, `floor = 0.119 -> 0.110 mm`, `skate = 0.477 -> 0.583 mm`, `head = 0.191 -> 1.461 deg`, `max_limb_jump = 20.48 -> 26.60 deg`, `max_hips_step = 0.0114 -> 0.0133 m`
   - Penetration drop:
     - S0: `prim_max = 125.304 mm` (`LeftForeArm_vs_Head_core @f50`), `pair_f = 1846`, `mesh_vert = 6.452%`
     - S2: `prim_max = 117.100 mm` (`LeftForeArm_vs_Head_core @f49`), `pair_f = 1852`, `mesh_vert = 5.535%`
     - **S3: `prim_max = 58.872 mm` (`RightForeArm_vs_Head_lobe_1 @f112`), `pair_f = 563` (-69.6%), `mesh_vert = 2.408%` (-56.5%)**
   - Head/hair clearance & overhead reach: `Hand-vs-Head_core` max pen **`22.3 mm -> 0.0 mm`**, `Hand-vs-Hair_lobe` `0.0 -> 0.0 mm`, max hand Z preserved (`L/R = 0.908 / 0.936 m` vs S2 `0.960 / 0.965 m`).
   - Raw unfused `mina_muslin` (stride=2): S2 `prim 117.21 mm`, `mesh 5.709%` -> S3 `prim 58.96 mm`, `mesh 2.413%`, `lim 0.0 deg`, `skate 0.546 mm`, `head 1.484 deg`, `max_limb_jump = 15.12 deg`.
2. **`07_springy_walk` (180f):**
   - S3 timing: `init = 0.72 s`, `solve = 3.74 s` (`iters=10`, `outer=4`)
   - S2 -> S3 invariants: `lim = 0.0 -> 0.0 deg`, `varus = 0.0000 deg`, `floor = 0.851 -> 0.019 mm`, `skate = 0.547 -> 0.536 mm`, `head = 0.183 -> 0.941 deg`, `max_limb_jump = 13.09 -> 14.89 deg`, `max_hips_step = 0.0188 -> 0.0193 m`
   - Penetration drop:
     - S0: `prim_max = 142.362 mm` (`RightForeArm_vs_Hips_skirt @f60`), `pair_f = 2216`, `mesh_vert = 9.488%`
     - S2: `prim_max = 122.902 mm` (`RightForeArm_vs_Hips_skirt @f60`), `pair_f = 2275`, `mesh_vert = 9.355%`
     - **S3: `prim_max = 35.596 mm` (`LeftForeArm_vs_Head_lobe_1 @f71`), `pair_f = 374` (-83.6%), `mesh_vert = 1.723%` (-81.6%)**
   - Hand-vs-Head `0.0 -> 0.0 mm`, max hand Z `L/R = 0.617 / 0.541 m` vs S2 `0.611 / 0.540 m`.
3. **Non-elf diverse meshless rigs (`+X` VRM fairy `0.59 m`, `+X` VRM `1.43 m`):** both finite, `det = 1.0`, `lim = 0.0 deg`, `skate = 0.286–0.605 mm`, `head = 0.388–0.440 deg`.

---

## 5. Exact Remediation Checklist to Clear `PASS`
1. **Fix Major #1 (Crossing Flip-Flops & `f117` Pop):** Add contralateral forearm/hand hemisphere ordering (derived from smooth source relative ordering between `LeftForeArm`/`RightForeArm` & `LeftHand`/`RightHand` in `Pelvis Facing Frame` or `Spine2` frame) AND include `LeftForeArm_vs_RightHand` + `LeftHand_vs_RightForeArm` in `CONTRALATERAL_KEEP_PAIRS` / `is_primary_alm`. Re-verify 30fps `max_limb_jump_deg` stays near Stage 2 (`<= ~42 deg`), zero 1-frame hand teleports `> 60 mm` at `f0->1` / `f3->4` / `f144->147`, and `LeftForeArm_vs_RightHand @f117` vanishes cleanly on 24fps video!
2. **Fix Major #2 (Rigid Shoulder-Overlapping `Spine2` Lobes):** Soften or trim lateral shoulder-overlapping `Spine2` cloth/capelet lobes (any residual lobe on `Spine2` whose center/volume extends laterally across the `LeftArm`/`RightArm` shoulder joints should either have compliant soft-cloth weight `w <= 0.25–0.35` or calibrate `phi_floor` against lowered-arm posture instead of T-pose only), reducing `ForeArm_vs_Spine2_lobe` frames from `167/169` and cutting excessive forward arm shift during chest-front gestures.
3. **Fix Major #3 (Eberly Interior Focal-Ellipse Solver):** Initialize `t` inside the focal ellipse via `t0 = -1.0 + z2 / sqrt(max(1.0 - d0^2 - d1^2, 1e-30))` (or exact analytical lift when `z2 < 1e-6`), raise Newton-bisection iteration budget so `max |phi - phi_exact| < 1e-6 m` across the entire sweep `y2 in [0, 1e-13 .. 1e-2]` in scalar, batch, AND `_sdf_points_ellipsoid_batch`, and add a regression test covering `y2 in [0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-3]` + `[0, 0, 0]` center!
