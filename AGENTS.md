# Agent Operating Manual (`AGENTS.md`)

Read this file first before running REACH on a character or editing the repository.

## 1. Non-Negotiable Pipeline Rules

1. **NEVER fake or substitute body mocap.**
   - Body motion MUST come from upstream **FlowHMR** (`flowhmr_latest.npz`: 52-joint SMPL-H `poses`, `trans`, `local_joints_positions`, `foot_contacts`) via `integrations/flowhmr_modal.py` or `integrations/flowhmr_runner.py` (or a user-provided FlowHMR `.npz`).
   - **MediaPipe is ONLY for optional close-up finger tracking** (`integrations/track_hands_cropped.py`). Never run MediaPipe Pose to approximate full-body 3D animation as a stand-in for FlowHMR.
   - If the user has not configured FlowHMR (missing Modal auth/volume, missing local CUDA FlowHMR checkout, or missing SAM 3D Body / SMPL-H access), **pause immediately, report the exact missing prerequisite, and ask the user how they want to proceed.**
2. **Use REACH's real converters — do not improvise ad-hoc retargeting scripts.**
   - Standard flow: `export_canonical_npz.py --rest-only` -> `reach retarget` -> optional passes (`reach contact`, `track_hands_cropped.py`, `reach kinref-pack`/`unpack`, `reach intent`) -> `blender/bake_motion.py` -> `blender/verify_glb.py`.
3. **Keep scope strictly on mocap and retargeting.**
   - Secondary cloth/skirt physics, lookdev shaders, and scene lighting are out of scope for REACH. Do not add them here.
4. **Always verify before declaring success.**
   - Inspect `retarget_report.json` (`mapped_body_joints`, `detected_rest_fwd`, `leg_scale_ratio`, `smoothness`).
   - Run `blender/verify_glb.py` on every exported `.glb` (confirms 1 unified animation clip, live root or joint motion, and valid rotation channels).
   - Visually inspect rendered frames of the animated character when Blender rendering is available; never trust numeric metrics alone.

---

## 2. Decision Tree for Running REACH on a New Character

Follow [docs/RUNBOOK.md](docs/RUNBOOK.md) step by step:

1. **Check what you already have:**
   - Have `flowhmr_latest.npz` already? Skip Stage 1A (locally via `reach retarget`, or with zero local Blender via `modal run cloud/modal_e2e.py --flowhmr-npz ... --character ... --output-dir ...`).
   - Only have `video.mp4` and NO local GPU/Blender? See [docs/CLOUD_SETUP.md](docs/CLOUD_SETUP.md):
     - Check existing Modal volume readiness at `$0` compute cost: `python cloud/modal_setup.py check --volume flowhmr-data`.
     - If the volume does not exist yet (and the user has Modal + `huggingface-secret` / `HF_TOKEN` SAM 3D Body access), provision it once on cheap CPU via `python cloud/modal_setup.py setup-flowhmr` (auto-downloads FlowHMR, YOLO26m, Pi4, MediaPipe `.task`, and SMPL-H), then run `modal run cloud/modal_e2e.py --video <video.mp4> --character <character_file> --output-dir runs/<clip>`.
     - On a rented Linux GPU box (RunPod / Vast.ai / Lambda), run `bash cloud/bootstrap_flowhmr.sh` once (passing `HF_SAM_ENDPOINT=<link>` if using the zero-token Cloudflare proxy link instead of `HF_TOKEN`), then `bash cloud/run_e2e_gpu_box.sh`.
     - If neither Modal/GPU access nor SAM 3D Body / SMPL-H access is available, **stop and inform the user**. Never substitute MediaPipe body tracking.
2. **Export the character's rest skeleton (works on `.glb`, `.gltf`, `.fbx`, or `.blend`):**
   ```bash
   blender --background --factory-startup --python-exit-code 1 --python blender/export_canonical_npz.py -- \
     --input <character_file> --rest-only --include-mesh --output runs/<clip>/rig_rest.npz
   ```
   - Inspect the JSON output (`armature`, `bones`). If bone names are unusual and `reach retarget` maps fewer than 18 body joints, create a `bone_map.json` (`{"Hips": "...", "LeftUpLeg": "...", ...}`) and pass `--bone-map bone_map.json`.
3. **Run universal retargeting:**
   ```bash
   reach retarget \
     --flowhmr <flowhmr_latest.npz> \
     --rig-npz runs/<clip>/rig_rest.npz \
     --fps 24 \
     --output runs/<clip>/retargeted.npz
   ```
   - Check `retargeted_report.json`:
     - `mapped_body_joints` should be `20-22` (or `18+` on rigs without toes/clavicles).
     - `mapped_finger_joints` should be `30` on full hand rigs (`0` on body-only rigs).
     - `smoothness.max_limb_jump_deg` should be smooth (no giant 1-frame snaps).
4. **Decide which optional passes are actually needed (skip all unused ones):**
   - **Close-up expressive fingers needed?** FlowHMR fingers stay mostly relaxed (`~0.005 rad` std). Run `python integrations/track_hands_cropped.py --video <video.mp4> --out-npz runs/<clip>/hands.npz` and pass `--hands runs/<clip>/hands.npz` to `reach retarget` (or `reach intent`).
   - **Foot sliding on ground walk/run?** Run `reach contact --input runs/<clip>/retargeted.npz --mode walk --output runs/<clip>/walk_solved`.
   - **Ladder or rock climbing?** Run `reach contact --input runs/<clip>/retargeted.npz --mode ladder|rock --output runs/<clip>/climb_solved`.
   - **Mesh self-interpenetration (arms clipping torso/hips)?** Run `reach kinref-pack` -> `modal run integrations/kinref_modal.py` -> `reach kinref-unpack`.
   - **Extreme stylized proportion mismatch (short chibi arms missing face beats)?** Author `intent.json` and run `reach intent`.
5. **Bake and verify `.glb`:**
   ```bash
   blender --background --factory-startup --python-exit-code 1 --python blender/bake_motion.py -- \
     --rig <character_file> --npz <final_canonical.npz> \
     --output-glb runs/<clip>/animated.glb

   blender --background --factory-startup --python-exit-code 1 --python blender/verify_glb.py -- \
     --glbs runs/<clip>/animated.glb
   ```

---

## 3. Repository Engineering Guidelines (When Editing REACH)

- Keep `reachkit/` pure Python + NumPy + SciPy with **zero** Blender, GPU, OpenCV, MediaPipe, or Modal imports so `python -m unittest discover -s tests -v` and `reach demo` run anywhere on CPU.
- Never hardcode user-specific machine paths, personal Modal profiles, tokens, or proprietary character paths into any tracked file. Accept CLI flags and environment variables (`MODAL_PROFILE`, `REACH_FLOWHMR_VOLUME`, `REACH_KINREF_VOLUME`).
- Always close NumPy `.npz` archives via `with np.load(...) as d:` so Windows temp directories never hit file-handle locks.
- Preserve glTF 2.0 `<= 4` weights-per-vertex limits in `blender/upgrade_hand_rig.py`.
- Preserve bilateral hand chirality invariants in `reachkit/hands.py` and auto-detected rest hand bases in `blender/_rig_io.py` (`x_rig = palm_nrm`, `y_rig = sgn * finger_dir`, `z_rig = radial`).
- Credit upstream projects accurately (`docs/REFERENCES.md`, `THIRD_PARTY_NOTICES.md`) and never claim FlowHMR, KinRef, MediaPipe, or SMPL-H as original models of this repository.
