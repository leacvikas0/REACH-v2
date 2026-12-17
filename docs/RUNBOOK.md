# End-to-End Pipeline Runbook

This runbook documents the exact commands to take a monocular human video (`.mp4`) and **any** rigged humanoid character (`.glb`, `.gltf`, `.fbx`, or `.blend`) all the way to a verified, single-clip animated `.glb`.

> **Don't have a local GPU or local Blender?** Jump to [docs/CLOUD_SETUP.md](CLOUD_SETUP.md) for one-command Modal volume provisioning (`cloud/modal_setup.py`), full zero-PC serverless E2E (`modal run cloud/modal_e2e.py`), or rented Linux GPU box scripts (`cloud/bootstrap_flowhmr.sh` + `cloud/run_e2e_gpu_box.sh`).

---

## Prerequisites & Upstream Access

| Component | Required for | How to obtain |
|---|---|---|
| **Python 3.10+ + REACH** | All local CLI stages (`reach retarget`, `reach contact`, `reach kinref-pack`, etc.) | `python -m pip install -e .` |
| **Blender 5.2+** | Rest export, baking, GLB verification (`blender/`) | Install from [blender.org](https://www.blender.org/) |
| **FlowHMR + SAM 3D Body + SMPL-H** | Stage 1 video mocap only (not needed if you already have `flowhmr_latest.npz`) | Clone [flowhmr/flowhmr](https://github.com/flowhmr/flowhmr), obtain Meta SAM 3D Body HuggingFace access + SMPL-H registration from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/), and install onto either a local CUDA GPU or a Modal volume (`REACH_FLOWHMR_VOLUME`, default `flowhmr-data`) with a Modal secret (`huggingface-secret`). |
| **Optional: MediaPipe (`pip install -e ".[hands]"`)** | Close-up expressive finger tracking only | Models auto-download on first run of `integrations/track_hands_cropped.py`. |
| **Optional: KinRef (`C_GEO`) Modal volume** | Geometry-aware self-contact refinement only | Pre-install [seokhyeonhong/kinematic-refinement](https://github.com/seokhyeonhong/kinematic-refinement) checkpoint onto a Modal volume (`REACH_KINREF_VOLUME`). |

---

## Stage 1: Capture 52-Joint SMPL-H Motion (FlowHMR)

### Option A — Modal Cloud GPU (default `L40S`, ~$0.23-$0.29 per 6-8s clip)

Verify setup first without starting a GPU:
```bash
python integrations/flowhmr_modal.py \
  --video input/dance.mp4 \
  --output-dir runs/dance/flowhmr \
  --clip-name dance \
  --dry-run
```

Run FlowHMR (automatically downscales long edge <= 720 px, uploads via SSH, executes `/work/inputs/run_clip.sh`, pulls outputs back locally, and terminates the sandbox inside `finally:`):
```bash
# Set MODAL_PROFILE and REACH_FLOWHMR_VOLUME as needed (or pass --profile / --volume)
python integrations/flowhmr_modal.py \
  --video input/dance.mp4 \
  --output-dir runs/dance/flowhmr \
  --clip-name dance \
  --gpu L40S
```

**Expected Modal volume layout (`REACH_FLOWHMR_VOLUME`, mounted at `/work`):**
- `/work/FlowHMR/`: upstream [flowhmr/flowhmr](https://github.com/flowhmr/flowhmr) checkout, CUDA Python env, SAM 3D Body, VGGT, and SMPL-H checkpoints.
- `/work/inputs/run_clip.sh`: executable wrapper called as `bash /work/inputs/run_clip.sh <clip>` (override with `--remote-cmd`), for example:
  ```bash
  #!/usr/bin/env bash
  set -euo pipefail
  CLIP="$1"
  cd /work/FlowHMR
  /work/FlowHMR/.venv/bin/python run_v2m_demo_generation.py \
    "/work/inputs/${CLIP}.mp4" --postprocess --vggt_interval 5
  ```
- Output written to `/work/FlowHMR/output/<clip>/flowhmr_latest.npz` (override path with `--remote-output`).

### Option B — Local CUDA GPU

```bash
python integrations/flowhmr_runner.py \
  --video input/dance.mp4 \
  --flowhmr-repo /path/to/FlowHMR \
  --work-dir runs/dance/flowhmr_prep
```

**Expected output:** `flowhmr_latest.npz` containing `poses (T, 52, 3)`, `trans (T, 3)`, `local_joints_positions (T, 52, 3)`, `foot_contacts (T, 4)`, and `mocap_framerate`.

### What FlowHMR solves for hands (and what it does not)
- `poses[:, 0:22]` (pelvis + 21 body joints) carry full 3D human body motion (empirically `~0.16 rad` temporal std).
- `poses[:, 22:52]` (30 MANO finger joints) are valid rotations, **but stay nearly relaxed/static (`~0.005 rad` std)** on typical full-body framing where hands are only 30-60 pixels wide.
- Leave hands as-is for general locomotion/action clips. If the clip features close-up expressive hand choreography, also run **Optional Pass B** below.

---

## Stage 2: Export the Target Character's Rest Skeleton

Works directly on `.glb`, `.gltf`, `.fbx`, or `.blend` (armature is auto-detected; pass `--armature <Name>` only if a file contains multiple armatures):

```bash
blender --background --factory-startup --python-exit-code 1 --python blender/export_canonical_npz.py -- \
  --input characters/my_character.glb \
  --rest-only \
  --include-mesh \
  --output runs/dance/char_rest.npz
```

- `--rest-only` exports the bind skeleton (`names`, `parents`, `rest`, `rest_tails`) without requiring an existing animation.
- `--include-mesh` adds world-bind `verts`, `faces`, and `weights` (needed only if you plan to run Optional Pass C: KinRef `C_GEO`; omit it to keep the file tiny).

---

## Stage 3: Universal SMPL-H -> Character Rig Retargeting

```bash
reach retarget \
  --flowhmr runs/dance/flowhmr/dance/flowhmr_latest.npz \
  --rig-npz runs/dance/char_rest.npz \
  --fps 24 \
  --output runs/dance/char_retargeted.npz
```

Useful flags:
- `--bone-map bone_map.json` — Override auto-detection for custom rig names (e.g. `{"Hips": "root_pelvis", "LeftArm": "upper_arm_L"}`).
- `--hands runs/dance/hands.npz` — Bundle optional Cropped-ROI MediaPipe hand angles (`hand_L`, `hand_R`) directly into the output NPZ.
- `--remove-drift` — Remove linear global XY drift for stationary in-place dances.
- `--body-only` — Retarget only the 22 body joints (leave finger bones in bind pose).
- `--floor-z 0.0` — Set ground plane height in meters.
- `--ground-mode flat|drift|none` — Vertical floor grounding (`flat` default preserves hops AND vertical climbs/stairs; `drift` removes sloped camera height drift on flat ground; `none` / `--no-ground` preserves raw scaled vertical travel).

Check `runs/dance/char_retargeted_report.json` before moving on:
- Confirm `mapped_body_joints` (`18-22`) and `mapped_finger_joints` (`30` on hand rigs, `0` on body-only rigs).
- Confirm `detected_rest_fwd` matches your character's bind facing (e.g. `[0, -1, 0]` for standard `-Y` Mixamo/Blender rigs or `[1, 0, 0]` for `+X` rigs).
- Confirm `leg_scale_ratio` is reasonable (`~1.0` for ~1.70 m adults, `~0.46` for ~1.15 m chibis).

---

## Optional Modular Passes (Use Only When Needed)

### Optional Pass A — Ground Zero-Skate or Climb Contacts (`reach contact`)

For ground locomotion with foot slide or treadmill drift (add `--preserve-yaw` to keep your character's original facing direction instead of aligning walk to `+X`):
```bash
reach contact \
  --input runs/dance/char_retargeted.npz \
  --mode walk \
  --floor-z 0.0 \
  --preserve-yaw \
  --output runs/dance/contact_walk
```

For ladder or boulder climbing (`world_contacts.json` stores co-registered rungs/holds and `grip_L`/`grip_R`):
```bash
reach contact \
  --input runs/climb/char_retargeted.npz \
  --mode ladder \
  --min-rise 0.75 \
  --output runs/climb/contact_ladder
```

### Optional Pass B — Close-Up 2x Cropped-ROI Hand Tracking (`integrations/track_hands_cropped.py`)

Only needed when hands perform expressive gestures that FlowHMR leaves static:
```bash
python integrations/track_hands_cropped.py \
  --video input/dance.mp4 \
  --out-npz runs/dance/hands.npz \
  --debug-sheet runs/dance/hands_debug.png
```
Inspect `hands_debug.png` (color-coded 5-finger overlay: Thumb=Red, Index=Yellow, Middle=Green, Ring=Cyan, Pinky=Magenta), then pass `--hands runs/dance/hands.npz` to `reach retarget` or `reach intent`.

### Optional Pass C — KinRef `C_GEO` Mesh Self-Contact Refinement

Requires `--include-mesh` from Stage 2 and a Modal volume (`REACH_KINREF_VOLUME`, mounted at `/work`) containing:
- `/work/kinref/repo/`: upstream [seokhyeonhong/kinematic-refinement](https://github.com/seokhyeonhong/kinematic-refinement) checkout with pretrained `result/geo/last_model.pt`.
- `/work/kinref/runtime_env.tar.gz`: packed Python 3.10 CPU runtime (`torch`, `fairmotion`, `torch-geometric`, etc.) that extracts into `/opt/kinref-env`.
```bash
# 1) Pack body + bind mesh into fairmotion +Y-up cm bundle
reach kinref-pack \
  --input runs/dance/char_retargeted.npz \
  --mesh-npz runs/dance/char_rest.npz \
  --output runs/dance/kinref_bundle.npz

# 2) Run KinRef C_GEO on Modal CPU (~3-8s per clip)
REACH_KINREF_VOLUME=my-kinref-vol modal run integrations/kinref_modal.py \
  --bundle runs/dance/kinref_bundle.npz \
  --output runs/dance/kinref_geo.npz

# 3) Unpack refined body back to REACH world meters (preserves all 30 finger bones)
reach kinref-unpack \
  --kinref runs/dance/kinref_geo.npz \
  --bundle runs/dance/kinref_bundle.npz \
  --direct runs/dance/char_retargeted.npz \
  --output runs/dance/char_kinref.npz
```

### Optional Pass D — Cross-Proportion Stylized Anchors (`reach intent`)

Only needed when a short-armed stylized rig needs beat-level face/chest anchors (`examples/synthetic/intent_dance.json`):
```bash
reach intent \
  --input runs/dance/char_retargeted.npz \
  --intent my_intent.json \
  --hands runs/dance/hands.npz \
  --output runs/dance/intent_out
```

---

## Stage 4: Bake to `.glb` / `.blend` & Verify

Bake the final canonical NPZ onto the character rig (accepts `.glb`, `.gltf`, `.fbx`, or `.blend` directly):
```bash
blender --background --factory-startup --python-exit-code 1 --python blender/bake_motion.py -- \
  --rig characters/my_character.glb \
  --npz runs/dance/char_retargeted.npz \
  --output-blend runs/dance/char_animated.blend \
  --output-glb runs/dance/char_animated.glb
```
*(For climbs without explicit `hand_L`/`hand_R`, also pass `--contacts runs/climb/contact_ladder/world_contacts.json` to drive fist grip wrap on rungs/holds.)*

Verify the exported binary `.glb` in a fresh empty Blender scene:
```bash
blender --background --factory-startup --python-exit-code 1 --python blender/verify_glb.py -- \
  --glbs runs/dance/char_animated.glb \
  --out-json runs/dance/glb_verify.json
```

Pass criteria:
- `all_passed: true`
- Exactly `1` unified animation clip
- Rotation channels match animated skeleton count (`>= 18` body-only, `>= 50` full hand rig)
- Live motion present (`hips_travel_m > 0.01` OR `max_bone_rot_deg > 3.0`, so stationary `--remove-drift` clips pass cleanly; pass `--require-root-motion` if you explicitly want to enforce root travel)
