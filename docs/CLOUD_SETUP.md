# Zero-PC Cloud Setup & GPU Rental Guide

Anyone (or any cloud AI agent) can run REACH end-to-end **without a local GPU and without local Blender** using either **Modal Serverless** (recommended — split GPU/CPU billing so GPU only runs during FlowHMR) or **any rented Linux CUDA box** (RunPod, Vast.ai, Lambda Labs, Paperspace, or a local Ubuntu GPU workstation).

<p align="center">
  <img src="diagrams/cloud-zero-pc-flow.png" alt="Two self-contained cloud paths for REACH: Modal Serverless split GPU/CPU vs Rented Linux GPU Box" width="920">
</p>

---

## What Gets Downloaded & Installed Automatically

Both `cloud/modal_setup.py` and `cloud/bootstrap_flowhmr.sh` automatically provision:
- Pinned upstream `flowhmr/flowhmr` (`534f5a1f3041f728517657ebe1f88380811a0075`) + C++ post-processing (`KimodoMotionCorrection` + `RGBMocapCorrection`)
- Ungated HuggingFace / public weights: **`fafsaf1/flowhmr-0.46B`**, **`Ultralytics/YOLO26` (`yolo26m.pt`)**, **`yyfz233/Pi4` (`model.safetensors`)**, and **`smpl_neutral_J_regressor.pt`**
- **MediaPipe Pose & Hand `.task` models** (cached locally inside `cloud/modal_e2e.py`'s CPU image and `/work/models/mediapipe` for offline `--track-hands`)
- **SMPL-H Neutral (`model.npz`):** Pass `--smplh-model /path/to/model.npz` if you already downloaded it from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/download.php); otherwise `--smplh-source auto` (default) downloads and SHA256-verifies it from the public `lithiumice/models_hub` mirror (original MPI SMPL-H terms remain applicable; pass `--smplh-source local` to skip mirror download)
- **Pretrained KinRef `C_GEO`** (optional, via `cloud/bootstrap_kinref.sh`): bundled inside pinned `seokhyeonhong/kinematic-refinement` (`cdadbfd188...`) with lean CPU PyTorch

### One-Time Upstream Gated Model Required (`facebook/sam-3d-body-dinov3`)

Only **one** model requires manual account approval on HuggingFace:
1. Request access at https://huggingface.co/facebook/sam-3d-body-dinov3
2. Create a read token (`HF_TOKEN`).
3. On Modal: run `modal secret create huggingface-secret HF_TOKEN=<your_token>`.
4. **Sharing access with an external agent without giving them any token:** Deploy [cloud/cf_hf_proxy](../cloud/cf_hf_proxy/README.md) (`wrangler deploy`), keep `HF_TOKEN` + `WORKER_LINK_SLUG` in Cloudflare Secrets, and hand the agent **only the capability link** via `HF_SAM_ENDPOINT` (`302` redirects stream weights directly from `us.aws.cdn.hf.co`).

---

## Option A: Modal Serverless (Zero Local GPU, Zero Local Blender)

### 1. Local setup (any Windows / macOS / Linux laptop or cloud agent)

```bash
python -m pip install -e ".[modal]"
modal setup
modal secret create huggingface-secret HF_TOKEN=<your_token>
```

### 2. Provision your persistent FlowHMR volume once (~$0.09 CPU, zero GPU!)

```bash
# Downloads FlowHMR, YOLO26m, Pi4, MediaPipe, SMPL-H (verified mirror or --smplh-model),
# and gated SAM 3D Body (if huggingface-secret is approved) on a cheap CPU sandbox:
python cloud/modal_setup.py setup-flowhmr --volume flowhmr-data
```

If SAM 3D Body approval was still pending during `setup-flowhmr`, or you want to swap in your own `model.npz` later:

```bash
# Download gated facebook/sam-3d-body-dinov3 after HF approval (cheap CPU sandbox)
python cloud/modal_setup.py download-sam --volume flowhmr-data --hf-secret huggingface-secret

# Optional: upload your local registered SMPL-H neutral model.npz ($0 compute)
python cloud/modal_setup.py upload-smplh --volume flowhmr-data --smplh-model /path/to/model.npz

# Inspect volume readiness at any time ($0 compute!)
python cloud/modal_setup.py check --volume flowhmr-data
```

Confirm `"ready_for_gpu_capture": true` in `check` before running GPU capture.

### 3. Animate ANY character end-to-end in one command

Inspect the local plan first at zero cost (use `python`, not `modal run`, for local dry-runs):
```bash
python cloud/modal_e2e.py --video input/dance.mp4 --character characters/character.glb --output-dir runs/my_clip --dry-run
```

Execute remotely on Modal:
```bash
modal run cloud/modal_e2e.py \
  --video input/dance.mp4 \
  --character characters/character.glb \
  --output-dir runs/my_clip
```

How split billing stays minimal:
1. **$0 preflight:** Verifies `REACH_FLOWHMR_VOLUME` exists and has `/inputs/run_clip.sh` before booting any GPU.
2. **`run_flowhmr_gpu` (`L40S`, ~$0.25/clip, `single_use_containers=True`):** Downscales video inside container, restores `/opt/flowhmr-env` in ~10s, runs FlowHMR -> saves `flowhmr_latest.npz` -> **terminates GPU immediately.**
3. **`retarget_and_bake_cpu` (`2 CPU / 4 GiB`, ~$0.02/clip):** Uses a cached headless **Blender 5.2.1 LTS** + REACH + pre-cached MediaPipe image to export rest skeleton, run `reach retarget` (plus optional `--track-hands` / `--contact-mode`), bake `animated.glb`, verify with `verify_glb.py`, and save all outputs directly into `--output-dir`.

**Re-retargeting the same mocap clip onto a 2nd/3rd character costs $0 GPU:**
```bash
modal run cloud/modal_e2e.py \
  --flowhmr-npz runs/my_clip/flowhmr_latest.npz \
  --character characters/other_character.fbx \
  --output-dir runs/other_char_clip
```

Useful `modal_e2e.py` flags:
- `--track-hands` — Runs 2x cropped-ROI MediaPipe 3D hand tracking on CPU using pre-cached models.
- `--contact-mode walk|playful|ladder|rock` — Runs ground zero-skate or climb contact IK before baking.
- `--remove-drift` — Removes linear global XY drift for stationary dances.
- `--ground-mode flat|drift|none` — Vertical floor grounding (`flat` default preserves both jumps & climbs).
- `--bone-map examples/bone_maps/custom_template.json` — Custom rig bone mapping override.

### Optional: Provision KinRef `C_GEO` volume on Modal

```bash
python cloud/modal_setup.py setup-kinref --volume kinref-volume
python cloud/modal_setup.py check --volume flowhmr-data --kinref-volume kinref-volume
```

---

## Option B: Rented Linux GPU Box (RunPod / Vast.ai / Lambda / Local CUDA)

Rent any Ubuntu 22.04/24.04 box with an **L40S, RTX 4090, A100, or RTX 3090 (24 GB+ VRAM, ~40 GB disk)**:

### 1. Clone REACH & bootstrap FlowHMR + all models once

```bash
git clone https://github.com/leacvikas0/REACH.git
cd REACH

export HF_TOKEN=<your_hf_token_with_sam3d_access>
export WORK_DIR=/workspace/reach_work   # use persistent volume mount on RunPod/Vast
# Optional: export SMPLH_MODEL_PATH=/path/to/smplh_neutral_model.npz (otherwise SHA256 mirror auto-installs)

bash cloud/bootstrap_flowhmr.sh
```

### 2. Run the entire pipeline end-to-end in one command

`cloud/run_e2e_gpu_box.sh` automatically installs headless Blender 5.2.1 LTS, installs REACH, runs FlowHMR on the box's GPU, retargets onto your character, bakes, and runs `verify_glb.py`:

```bash
WORK_DIR=/workspace/reach_work bash cloud/run_e2e_gpu_box.sh \
  --video input/dance.mp4 \
  --character characters/character.glb \
  --output runs/my_clip/animated.glb \
  --fps 24
```

Optional flags match `modal_e2e.py`: `--track-hands`, `--contact-mode walk|playful|ladder|rock`, `--remove-drift`, `--ground-mode flat|drift|none`, `--bone-map examples/bone_maps/custom_template.json`, and `--flowhmr-npz existing/flowhmr_latest.npz` (to reuse an already-captured FlowHMR `.npz` without rerunning GPU mocap).

---

## Environment Variables Reference

| Variable | Default | Used by |
|---|---|---|
| `MODAL_PROFILE` | active Modal profile | `cloud/modal_setup.py`, `integrations/flowhmr_modal.py` |
| `REACH_FLOWHMR_VOLUME` | `flowhmr-data` | `cloud/modal_setup.py`, `cloud/modal_e2e.py`, `integrations/flowhmr_modal.py` |
| `REACH_FLOWHMR_GPU` | `L40S` | `cloud/modal_e2e.py` |
| `REACH_HF_SECRET` | `huggingface-secret` | `cloud/modal_setup.py`, `integrations/flowhmr_modal.py` |
| `HF_SAM_ENDPOINT` | — | `cloud/bootstrap_flowhmr.sh` (Cloudflare Worker capability link for `sam-3d-body-dinov3`) |
| `HF_SAM_TOKEN` | — | Optional token override when using a separate Bearer-protected proxy endpoint |
| `REACH_KINREF_VOLUME` | `kinref-volume` | `cloud/modal_setup.py`, `integrations/kinref_modal.py` |
| `REACH_BLENDER_URL` | official Blender 5.2.1 LTS Linux x64 `.tar.xz` | `cloud/modal_e2e.py`, `cloud/run_e2e_gpu_box.sh` |
| `WORK_DIR` | `/work` | `cloud/bootstrap_flowhmr.sh`, `cloud/bootstrap_kinref.sh`, `cloud/run_e2e_gpu_box.sh` |
