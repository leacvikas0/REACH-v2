# REACH v2 Handoff: 2026 Modular Humanoid Retargeting Pipeline

> **Purpose of this repository:** Clean, self-contained snapshot of the 2026 unified retargeting upgrade built atop [leacvikas0/REACH](https://github.com/leacvikas0/REACH) (v0.2 baseline stays untouched in the original repo). Includes all new pure NumPy/SciPy modules, Modal/local capture integrations, full primary-source research specs (`docs/research/`), verbatim multi-round Cold Blind Critic audit logs (`docs/critiques/`), and ablation metric telemetry (`docs/ablation/`).
>
> **Live Ablation Review Bench (Rendered Videos + Close-Ups):** https://reach-retarget-lab.pages.dev

---

## 1. Exact Status at Handoff

| Stage | Scope & Modules | Cold Blind Critic Verdict | Unit Tests | Remaining Work |
|---|---|---|---|---|
| **Stage 0** | Baseline FK (`reachkit/retarget.py`) | Reference Baseline | Covered by base `tests/` | Keep available as `--solver fk` for A/B comparisons |
| **Stage 1** | WiLoR 3D Hands (`integrations/wilor_modal.py`, `reachkit/mano_fusion.py`) | **PASS (8.5 / 10, Round 2)** | `test_wilor_modal.py` (**10/10 OK**), `test_mano_fusion.py` (**18/18 OK**) | Apply Minor polish if desired (neighbor velocity gap gate `gap == 1`, re-export in `__init__.py`, wire into `cli.py`) |
| **Stage 1B** | Cropped-ROI 3D Head & Gaze Intention (`integrations/head_capture.py`, `reachkit/head_fusion.py`) | Not yet blind-critiqued | `test_head_fusion.py` (**11/11 OK** when run from repo root) | Fix `sys.path` import in `test_head_fusion.py` when invoked from parent dir; compose into E2E Elf + Mina renders; wire optional eye-contact `LookAtTask` + CLI |
| **Stage 2** | Coupled Whole-Body Differential IK (`reachkit/ik_solver.py`) | **PASS (8.8 / 10, Round 3)** | `test_ik_solver.py` (**23/23 OK**) | Land remaining 5 non-blocking Minors from `docs/critiques/stage2_round3_PASS_8.8.md` (`alm.lam_hook` trial mutation guard already applied!) |
| **Stage 3** | Interaction Mesh + Auto-Fitted Collision Clearance (`reachkit/geometry.py`) | **Round 1 FAIL (6.5 / 10)**; partial Round-2 fixes landed before HTTP 429 cutoff | `test_geometry.py` (**23/24 OK**, 1 failure) | Fix remaining `test_arm_over_arm_crossing_ordering_and_cross_arm_hand_alm` failure + re-render + run **Round-2 Stage-3 Cold Blind Critic** |
| **Stage 4** | CLI Wiring & Cross-Rig OOD Proof | Pending Stages 1B & 3 sign-off | Full suite **132/133 OK** from repo root right now | Wire `reach retarget --solver unified --wilor-hands ... --head-pose ...`; re-render Elf & Mina (including `mina_muslin`, `12_tiktok_magnetic`, `07_springy_walk`); 24 fps final blind critic |

---

## 2. Exact State of Stage 3 Before Stopping (Read This First!)

During Round-2 remediation of `reachkit/geometry.py`, the fix engineer hit an upstream HTTP 429 error while iterating. Inspecting the live codebase and test suite shows:

1. **Already fixed & passing in `tests/test_geometry.py` (do NOT redo from scratch — verify only!):**
   - `test_eberly_interior_focal_ellipse_all_three_implementations` — **PASS** (fixes Major #3 across scalar, sphere-ellipsoid batch, and point-ellipsoid batch SDFs).
   - `test_shoulder_overlapping_loose_collar_lobe_softening` — **PASS** (fixes Major #2 by softening wide lateral `Spine2` cloth/capelet lobes to compliant weight `<= 0.30` while keeping solid chest core `1.0`).
   - `test_round_cone_vs_round_cone_symmetry` — **PASS**.
   - `test_3bone_crossing_ordering_and_forearm_roll_jacobians_fd` — **PASS**.
2. **Still failing (`1 / 24` in `test_geometry.py`):**
   - `test_arm_over_arm_crossing_ordering_and_cross_arm_hand_alm` (`tests/test_geometry.py:1678-1790`) failed with:
     ```text
     AssertionError: Arm-crossing side flipped across frames!
     fwd_seps_mm=[-2.6, -2.4, -1.7, 1.2, 24.4, 19.8, 18.6, 20.0, 24.2, 0.5, -3.1, -5.7, -8.3, -10.4, -11.5, -11.9, -11.8, -11.8, -11.8, -11.9, -11.7, -11.2, -10.0, -8.6]
     ```
   - Notice frames `0..2` and `10..23` flipped slightly negative (`-1.7` to `-11.9 mm` along `Spine2` forward) while `LeftForeArm_vs_RightForeArm` passed in front during frames `3..9`. Inspect the newly added crossing ordering logic in `reachkit/geometry.py` around `_precompute_hemisphere_ordering` and `test_arm_over_arm_crossing_ordering_and_cross_arm_hand_alm` to finish Major #1 cleanly, then test against BOTH the synthetic test AND `12_tiktok_magnetic` (`f0..f4` & `f117` 24 fps / `f144..148` 30 fps) to verify zero crossing flip-flops and `30fps max_limb_jump_deg <= ~44 deg`.
3. **Also applied right after Stage-2 Round 3 in `reachkit/ik_solver.py`:**
   - Fixed Stage-2 Minor #1 (`alm.lam_hook` / `alm.rho_hook` mutation during read-only `need_hessian=False` trial evaluations around lines `3033-3055`). Confirm Stage-2 tests stay 23/23 green.

---

## 3. Known Test / Env Gotcha

When running tests from a parent directory (`python -m unittest discover -s <path>/REACH-v2/tests`), `test_head_fusion.py` raises `ModuleNotFoundError: No module named 'integrations'` unless repo root is on `sys.path`. From inside `REACH-v2/`, **`python -m unittest discover -s tests -v`** finds `integrations` cleanly (consider adding the same `sys.path` root guard used in `test_wilor_modal.py` into `test_head_fusion.py` so parent-dir invocations work too).

Exact test command from repo root:
```bash
python -m unittest discover -s tests -v
```
Current honest baseline on this snapshot (`cwd = repo root`): **132 / 133 pass** (`1` failure in `test_geometry.py::test_arm_over_arm_crossing_ordering_and_cross_arm_hand_alm`).

---

## 4. Pipeline Intent Notes (Captured During Ablation)

1. **FlowHMR Head/Neck Slump (`Stage 1B` solves this):**
   - Body-only FlowHMR slumps `Neck + Head` downward by `-28.4 deg` at the end of `mina_muslin` (and `-19.9 deg` at `f0` of `12_tiktok_magnetic`) while looking `~60 deg` sideways on camera glances.
   - `integrations/head_capture.py` (Cropped-ROI MediaPipe `FaceLandmarker`, `~3s` CPU, `$0` GPU) recovered `240/240 (100%)` on `mina_muslin` (lifting final pitch from `-28.4 deg` to `-10.4 deg` level smile) and `234/240 (97.5%)` on `12_tiktok_magnetic` (`f0: -19.9 -> +6.7 deg`, restoring `+25..+48 deg` playful head cocks and camera glances).
   - **Next high-leverage intent upgrade:** Detect `looking_at_camera(t)` from `head_rot_cam` (+ optional MediaPipe iris/face normal) and feed a smooth camera-facing `gaze_target` weight into `solve_wholebody_ik(..., gaze_target=...)` (`LookAtTask` + 1D horizon roll stabilizer already implemented in `reachkit/ik_solver.py`!) whenever the actress looks directly at the lens, smoothly releasing back to raw 3D head pose when she turns away.
2. **Cross-Rig Verification Target:**
   - Test every remaining change on **both**:
     - `88`-bone `+X`-facing big-headed chibi (`elf_v4_hands_master.blend`, `32,255` verts)
     - `113`-bone `-Y`-facing maid (`Mina`, `46,261` verts, `48` skirt/apron/flounce bones; KTX2 textures decoded via Three.js WASM BasisU for Blender 5.2 compatibility).
   - Target clips: `12_tiktok_magnetic`, `mina_muslin`, `07_springy_walk`, and `11_springy_groove` (zero clip-specific parameters!).

---

## 5. Contents Included in This Repository

- **Core Pure-CPU Modules (`reachkit/`):** `mano_fusion.py`, `head_fusion.py`, `ik_solver.py`, `geometry.py`, plus untouched v0.2 modules (`retarget.py`, `contacts.py`, `hands.py`, `intent.py`, `kinematics.py`, `skeleton.py`, `kinref_bridge.py`, `cli.py`, `synthetic.py`, `preview.py`).
- **Capture & Modal Integrations (`integrations/`):** `wilor_modal.py`, `head_capture.py`, plus untouched `flowhmr_modal.py`, `flowhmr_runner.py`, `kinref_modal.py`, `track_hands_cropped.py`.
- **Unit Test Suites (`tests/`):** `12` test modules + `_fixtures.py` (`133` tests total: `test_geometry` 23/24, `test_ik_solver` 23/23, `test_mano_fusion` 18/18, `test_head_fusion` 11/11, `test_wilor_modal` 10/10, `test_contacts` 11/11, `test_retarget` 10/10, `test_hands` 7/7, `test_intent` 7/7, `test_cloud` 6/6, `test_cli` 3/3, `test_kinref_bridge` 3/3).
- **Primary-Source Research Specs (`docs/research/`):**
  - `research_ik_wholebody.md` (GMR, mink, PyRoKi, XRetarget + local BLAS `dpbtrf` benchmarks)
  - `research_interaction_geometry.md` (OmniRetarget, MeshRet, KinRef, SAIG + Eberly / Round-Cone SDF proofs)
  - `research_hands_wilor.md` (WiLoR vs SAM-3D-Body, MANO mirroring, FlowHMR world camera chain)
- **Verbatim Cold Blind Critic Audits (`docs/critiques/`):**
  - `stage1_round1_FAIL_7.2.md` -> `stage1_round2_PASS_8.5.md`
  - `stage2_round1_FAIL_6.5.md` -> `stage2_round2_FAIL_7.2.md` -> `stage2_round3_PASS_8.8.md`
  - `stage3_round1_FAIL_6.5.md`
- **Ablation Telemetry JSONs (`docs/ablation/`):** Stage 0, 1, 2, Stage 3 R1, and Mina R1 metrics.
