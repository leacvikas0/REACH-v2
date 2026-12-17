<div align="center">

# REACH v2 (2026 Unified Retargeting Branch)

### Retargeting, End-effectors, Articulation and Contacts for Humanoids

Monocular video-to-rig 3D motion capture and universal humanoid retargeting (`FlowHMR SMPL-H -> any character .glb / .fbx / .blend`).

**[HANDOFF.md](HANDOFF.md)** · **[Blind Critiques](docs/critiques/)** · **[Research Specs](docs/research/)** · **[Ablation JSONs](docs/ablation/)** · **[Live Video Bench](https://reach-retarget-lab.pages.dev)** · [Agent runbook](AGENTS.md)

</div>

> **Handoff Status (`v2-wip`, forked cleanly from `leacvikas0/REACH` @ `fab78de`):**
> - **Stage 1 (WiLoR 3D Hands):** `PASS` (`8.5 / 10`, Round 2) - `18/18` fusion + `10/10` tracker tests passing.
> - **Stage 1B (Cropped-ROI 3D Head & Gaze Intention):** Built (`11/11` unit tests passing from repo root) - ready for E2E wiring & blind critique.
> - **Stage 2 (Coupled Whole-Body Differential IK):** `PASS` (`8.8 / 10`, Round 3) - `23/23` tests passing (`0.75 mm` mean skate, `0.0 deg` elbow varus).
> - **Stage 3 (Interaction Mesh + Auto-Fitted Mesh Clearance):** Round 1 `FAIL` (`6.5 / 10`); partial Round-2 fixes applied (Eberly focal-ellipse + loose collar softening passing; **1** crossing-order test still failing in `tests/test_geometry.py`). See **[HANDOFF.md](HANDOFF.md)** and **[docs/critiques/](docs/critiques/)** to pick up cleanly.

---

## How the pipeline works

<p align="center">
  <img src="docs/diagrams/reach-pipeline-overview.png" alt="REACH 4-stage core pipeline (Mocap Capture, Rest Rig Export, Universal Retarget, Bake and Verify) plus 4 optional modular passes" width="920">
</p>

Every character animation follows **4 core stages**. Keep the default run simple first; add optional passes only when a specific clip needs them:

| Stage | Tool / Command | Input -> Output | What it does |
|---|---|---|---|
| **1A. Mocap capture** | `integrations/flowhmr_modal.py` or `integrations/flowhmr_runner.py` | `video.mp4` -> `flowhmr_latest.npz` | Runs upstream **FlowHMR** (SAM 3D Body + VGGT + SMPL-H) to recover global 52-joint 3D body motion (`poses`, `trans`, `local_joints_positions`, `foot_contacts`). |
| **1B. Rest rig export** | `blender/export_canonical_npz.py --rest-only` | `character.glb / .fbx / .blend` -> `rig_rest.npz` | Extracts the target character's exact topological skeleton (`names`, `parents`, `rest`, `rest_tails`), plus optional bind mesh (`--include-mesh`) if using KinRef. |
| **2. Universal retarget** | `reach retarget` | `flowhmr_latest.npz` + `rig_rest.npz` -> `clip_retargeted.npz` | Auto-resolves bone names, detects target facing (`-Y` or `+X`), calibrates T-pose & A-pose rest triads, scales root travel by leg-length ratio (`s_leg`), grounds soles on `Z = 0`, and optionally resamples FPS or attaches tracked hands. |
| **3. Bake & verify** | `blender/bake_motion.py` + `blender/verify_glb.py` | `character.*` + `clip_retargeted.npz` -> `clip_animated.glb` | Bakes pure SE(3) body transforms and optional 20-DOF finger curves onto the character armature and validates the unified single-clip `.glb` in a fresh Blender scene. |

> **Important rule for AI agents (see [AGENTS.md](AGENTS.md)):** Never silently substitute MediaPipe Pose or 2D keypoints for FlowHMR body mocap. In REACH, MediaPipe is **only** used for optional close-up finger recovery (`integrations/track_hands_cropped.py`). If FlowHMR GPU/weights access is missing, stop and ask the user.

---

## Universal retargeting across diverse characters

<p align="center">
  <img src="docs/diagrams/smplh-to-rig-retargeting.png" alt="How reach retarget transfers 52-joint SMPL-H mocap onto a 1.80m T-pose adult, 1.65m A-pose anime teen, and 1.15m stylized chibi" width="920">
</p>

`reach retarget` (`reachkit/retarget.py` + `reachkit/skeleton.py`) works out of the box across realistic adults, A-pose anime teens, stylized chibis, 22-bone body-only rigs, and 52-bone hand rigs:

- **Automatic bone resolution:** Matches Mixamo (`mixamorig:*`, `mixamorig1:*`), plain (`Hips`, `LeftUpLeg`, `LeftArm`), Blender (`.L`/`.R`), VRM/Unity (`J_Bip_*`), and UE5 (`pelvis`, `thigh_l`) automatically, or accepts explicit JSON overrides via `--bone-map`.
- **Automatic coordinate frame matching:** Detects target facing (`-Y`-facing Mixamo/Blender rigs, `+X`-facing rigs, etc.) directly from the bind pose and maps SMPL-H (`+X` Left, `+Y` Up, `+Z` Forward) into target world space with zero manual pre-rotation.
- **T-pose & A-pose 3D triad alignment:** Aligns arm, leg, palm, and finger shafts via exact 3D minimal-arc and orthonormal anatomical triads (`O_align`), preventing 45-degree A-pose arm droop and 90-degree palm roll.
- **Leg-ratio root scaling & sole grounding:** Computes `s_leg = target_leg_len / smpl_leg_len` from rotation-invariant SMPL-H joint lengths, scales global XY travel proportionally, and grounds feet using true ankle/toe rest sole heights while keeping jumps airborne.

---

## Optional modular passes (hands, contacts, KinRef, anchors)

<p align="center">
  <img src="docs/diagrams/hands-and-contacts-flow.png" alt="Optional 2x cropped-ROI MediaPipe 3D hand tracking and true ankle-to-sole ground and climb contact solvers" width="920">
</p>

1. **Close-up hands (`integrations/track_hands_cropped.py` -> `reach retarget --hands`):**
   - *What FlowHMR gives you for hands:* FlowHMR outputs all 52 SMPL-H joints (`poses (T, 52, 3)`), where body joints (`1..21`) carry full motion (`~0.16 rad` std), while finger joints (`22..51`) stay nearly relaxed/static (`~0.005 rad` std) because hands are only ~30-60 px wide in full-body video.
   - *When to add cropped hand tracking:* For normal walks, runs, and wide shots, leave FlowHMR's relaxed hands as-is. For close-up expressive dances or gestures, run `integrations/track_hands_cropped.py` (2x zoomed wrist ROIs -> MediaPipe 3D HandLandmarker, recovering `~0.25-0.33 rad` articulation) and pass `--hands hands.npz` to `reach retarget` (or `reach intent`).
2. **Ground & climb contacts (`reach contact`):**
   - `--mode walk` / `playful`: Stance-foot dead-reckoning (fixes monocular treadmill slide) + analytical 2-bone Leg IK using true ankle-to-sole height (`< 10 mm` locked skate, zero heel burial).
   - `--mode ladder` / `rock`: 4-limb world-contact climbing IK with co-registered rung/ledge props (`world_contacts.json`) and strict alternating foot lock (`0` double-airborne frames).
3. **Geometry self-contact refinement (`reach kinref-pack` -> `integrations/kinref_modal.py` -> `reach kinref-unpack`):**
   - Packs your retargeted motion + bind mesh (`--include-mesh`) into fairmotion `+Y`-up cm space, runs upstream **KinRef `C_GEO`** (`use_static=True, use_jacobian=True`) on Modal CPU to reduce mesh self-interpenetration, and unpacks the refined body back to REACH world meters while preserving all 30 finger bones.
4. **Stylized anatomical anchors (`reach intent`):**
   - Optional beat-level IK (`intent.json`) when a short-armed stylized character (e.g. a chibi) must hit face-relative or chest-relative beats accurately without burying hands inside the head.

---

## Quick start

### 1. Install REACH (CPU-only core: Python 3.10+, NumPy, SciPy)

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Optional extras:
- `python -m pip install -e ".[preview]"` — Pillow stick-figure previews for `reach demo`
- `python -m pip install -e ".[hands]"` — OpenCV + MediaPipe for optional `integrations/track_hands_cropped.py`
- `python -m pip install -e ".[modal]"` — Modal SDK for `integrations/flowhmr_modal.py` and `integrations/kinref_modal.py`

Run the zero-dependency CPU smoke demo (synthesizes a rig and checks intent, walk, ladder climb, and hand chirality in <3s):

```bash
reach demo --output runs/demo
```

### 2. Zero-PC Cloud Quick Start (No Local GPU or Blender Required)

<p align="center">
  <img src="docs/diagrams/cloud-zero-pc-flow.png" alt="Two self-contained cloud paths for REACH: Modal Serverless split GPU/CPU vs Rented Linux GPU Box" width="920">
</p>

Anyone (or any cloud AI agent) can rent a GPU and run the full pipeline from scratch without a local GPU or local Blender — see [docs/CLOUD_SETUP.md](docs/CLOUD_SETUP.md) for the exact two upstream access approvals (HuggingFace SAM 3D Body + MPI SMPL-H) and RunPod/Vast.ai commands:

```bash
# Option A: Modal Serverless (provision volume once on cheap CPU ~$0.09, then run split GPU/CPU E2E)
python -m pip install -e ".[modal]" && modal setup
modal secret create huggingface-secret HF_TOKEN=<your_token>
python cloud/modal_setup.py setup-flowhmr --volume flowhmr-data
python cloud/modal_setup.py check --volume flowhmr-data

# Full E2E from any laptop: GPU runs FlowHMR (~$0.25) then shuts down; cheap CPU runs Blender 5.2 + REACH (~$0.02)
modal run cloud/modal_e2e.py \
  --video input/clip.mp4 \
  --character characters/character.glb \
  --output-dir runs/my_clip

# Option B: Any rented Linux CUDA GPU box (RunPod / Vast.ai / Lambda)
HF_TOKEN=<your_token> bash cloud/bootstrap_flowhmr.sh
bash cloud/run_e2e_gpu_box.sh --video input/clip.mp4 --character characters/character.glb --output runs/my_clip/animated.glb
```

### 3. Local Blender + Step-by-Step Control (4 commands)

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for full details and upstream model prerequisites.

```bash
# 1) Capture 52-joint SMPL-H motion from video using FlowHMR (Modal GPU or local CUDA GPU)
python integrations/flowhmr_modal.py \
  --video input/clip.mp4 \
  --output-dir runs/my_clip/flowhmr \
  --clip-name my_clip

# 2) Export target character rest skeleton from .glb, .fbx, or .blend (Blender 5.2+)
blender --background --factory-startup --python-exit-code 1 --python blender/export_canonical_npz.py -- \
  --input characters/character.glb --rest-only --include-mesh \
  --output runs/my_clip/character_rest.npz

# 3) Retarget SMPL-H -> target character rig (auto-detects bone names, facing, A/T-pose, leg scale)
reach retarget \
  --flowhmr runs/my_clip/flowhmr/my_clip/flowhmr_latest.npz \
  --rig-npz runs/my_clip/character_rest.npz \
  --fps 24 \
  --output runs/my_clip/character_retargeted.npz

# 4) Bake onto character rig and verify single-clip .glb export
blender --background --factory-startup --python-exit-code 1 --python blender/bake_motion.py -- \
  --rig characters/character.glb \
  --npz runs/my_clip/character_retargeted.npz \
  --output-glb runs/my_clip/character_animated.glb

blender --background --factory-startup --python-exit-code 1 --python blender/verify_glb.py -- \
  --glbs runs/my_clip/character_animated.glb
```

---

## Upstream projects & required access

REACH orchestrates open-source mocap and retargeting models; it does **not** vendor third-party model weights or claim them as original research (see [docs/REFERENCES.md](docs/REFERENCES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)):

| Upstream project | Source | Required access / setup | Role in REACH |
|---|---|---|---|
| **FlowHMR** | [flowhmr/flowhmr](https://github.com/flowhmr/flowhmr) · arXiv:2610.03691 | CUDA GPU (local or Modal L40S) + SAM 3D Body + VGGT + SMPL-H | Primary video -> 52-joint SMPL-H 3D body mocap (`integrations/flowhmr_modal.py`, `integrations/flowhmr_runner.py`). |
| **SAM 3D Body** | Meta / HuggingFace (via FlowHMR) | HuggingFace access approval + `huggingface-secret` | Human body perception frontend inside FlowHMR. |
| **SMPL-H / MANO** | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) | Registration at MPI for FlowHMR inference (not needed at `reach retarget` time) | 52-joint articulated body+hand parameterization. |
| **KinRef (`C_GEO`)** | [seokhyeonhong/kinematic-refinement](https://github.com/seokhyeonhong/kinematic-refinement) | Optional: upstream checkout + pretrained `geo` checkpoint on Modal/CPU | Optional mesh-aware self-contact refinement (`reach kinref-pack` / `integrations/kinref_modal.py` / `reach kinref-unpack`). |
| **fairmotion** | [facebookresearch/fairmotion](https://github.com/facebookresearch/fairmotion) | Installed inside KinRef environment | Skeleton/motion state graphs inside KinRef. |
| **MediaPipe HandLandmarker** | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | Auto-downloaded `.task` files on demand (`pip install -e ".[hands]"`) | Optional 2x cropped-ROI close-up finger tracking (`integrations/track_hands_cropped.py`). **Never** used for body mocap. |
| **Blender 5.2+** | [blender.org](https://www.blender.org/) | Local Blender binary (`blender --background`) | Rest export, motion/finger baking, hand skinning/microscope QA, and `.glb` verification (`blender/`). |

---

## Repository layout

| Path | Contents |
|---|---|
| `reachkit/skeleton.py` | Universal humanoid bone alias resolver (Mixamo, plain, `.L/.R`, VRM, UE5, `--bone-map`), bind-pose basis detector, and canonical SMPL-H T-pose rest joint centers. |
| `reachkit/retarget.py` | 52-joint SMPL-H -> any humanoid rig retargeter (`reach retarget`). |
| `reachkit/kinref_bridge.py` | Generic KinRef `C_GEO` bundle pack & unpack bridge (`reach kinref-pack`, `reach kinref-unpack`). |
| `reachkit/contacts.py` | Zero-skate ground locomotion & 4-limb ladder/rock climbing contact IK (`reach contact`). |
| `reachkit/intent.py` | Optional cross-proportion beat-level anatomical anchor IK (`reach intent`). |
| `reachkit/hands.py` | 20-DOF 3D hand angle extraction, gesture prototypes, and bilateral chirality math. |
| `reachkit/kinematics.py` | Pure SE(3) FK/IK, topological traversal, SO(3) SLERP resampling, and smoothness checks. |
| `cloud/` | Zero-PC cloud provisioners & full E2E runners: `modal_setup.py` (one-command Modal volume setup + `$0` readiness check), `modal_e2e.py` (split GPU FlowHMR + CPU headless Blender 5.2 E2E), `bootstrap_flowhmr.sh`, `bootstrap_kinref.sh`, and `run_e2e_gpu_box.sh` (RunPod / Vast.ai / Lambda). |
| `integrations/` | Stage-level runners: `flowhmr_modal.py` (Modal SSH sandbox), `flowhmr_runner.py` (local GPU), `kinref_modal.py` (Modal CPU), `track_hands_cropped.py` (optional cropped-ROI MediaPipe hands). |
| `blender/` | Multi-format (`.glb`/`.fbx`/`.blend`) headless adapters: `export_canonical_npz.py`, `bake_motion.py`, `verify_glb.py`, `upgrade_hand_rig.py`, `hand_microscope.py`. |
| `tests/` | Automated CPU unit & integration test suite (`python -m unittest discover -s tests -v`). |
