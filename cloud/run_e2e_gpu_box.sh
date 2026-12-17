#!/usr/bin/env bash
# Zero-Modal turnkey end-to-end runner for ANY rented Linux CUDA GPU box
# (RunPod, Vast.ai, Lambda Labs, Paperspace, or local Ubuntu CUDA workstation).
#
# Prerequisite (once per machine/volume):
#   HF_TOKEN=... bash cloud/bootstrap_flowhmr.sh
#
# Usage:
#   bash cloud/run_e2e_gpu_box.sh \
#     --video input/dance.mp4 \
#     --character characters/character.glb \
#     --output runs/my_clip/animated.glb \
#     [--fps 24] [--ground-mode flat] [--remove-drift] \
#     [--track-hands] [--contact-mode walk|playful|ladder|rock] \
#     [--bone-map bone_map.json] [--flowhmr-npz existing/flowhmr_latest.npz]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VIDEO=""
CHARACTER=""
OUTPUT_GLB=""
OUT_DIR=""
WORK_DIR="${WORK_DIR:-/work}"
BLENDER_URL="${REACH_BLENDER_URL:-https://download.blender.org/release/Blender5.2/blender-5.2.1-linux-x64.tar.xz}"
FPS="24"
GROUND_MODE="flat"
REMOVE_DRIFT="0"
TRACK_HANDS="0"
CONTACT_MODE=""
BONE_MAP=""
VGGT_INTERVAL="5"
FLOWHMR_NPZ=""
MAX_DIM="720"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --video) VIDEO="$2"; shift 2 ;;
    --character) CHARACTER="$2"; shift 2 ;;
    --output) OUTPUT_GLB="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --ground-mode) GROUND_MODE="$2"; shift 2 ;;
    --remove-drift) REMOVE_DRIFT="1"; shift 1 ;;
    --track-hands) TRACK_HANDS="1"; shift 1 ;;
    --contact-mode) CONTACT_MODE="$2"; shift 2 ;;
    --bone-map) BONE_MAP="$2"; shift 2 ;;
    --vggt-interval) VGGT_INTERVAL="$2"; shift 2 ;;
    --flowhmr-npz) FLOWHMR_NPZ="$2"; shift 2 ;;
    --max-dim) MAX_DIM="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "${CHARACTER}" ] || [ -z "${OUTPUT_GLB}" ]; then
  echo "ERROR: --character and --output are required (plus --video or --flowhmr-npz)." >&2
  exit 2
fi
if [ -z "${VIDEO}" ] && [ -z "${FLOWHMR_NPZ}" ]; then
  echo "ERROR: Provide either --video <clip.mp4> or --flowhmr-npz <flowhmr_latest.npz>." >&2
  exit 2
fi

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

OUTPUT_GLB="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "${OUTPUT_GLB}")"
OUT_DIR="${OUT_DIR:-$(dirname "${OUTPUT_GLB}")}"
mkdir -p "${OUT_DIR}"

# 1. Ensure system runtime libs (ffmpeg + X11/GL/glib) even if Blender is already installed
if command -v apt-get >/dev/null 2>&1; then
  NEED_PKGS=0
  for bin in curl tar ffmpeg; do
    command -v "${bin}" >/dev/null 2>&1 || NEED_PKGS=1
  done
  [ -e /usr/lib/x86_64-linux-gnu/libGL.so.1 ] || [ -e /usr/lib/libGL.so.1 ] || NEED_PKGS=1
  if [ "${NEED_PKGS}" = "1" ]; then
    ${SUDO} apt-get update -qq
    DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq \
      curl xz-utils ffmpeg libx11-6 libxrender1 libxi6 libxkbcommon0 libsm6 \
      libgl1 libglu1-mesa libxxf86vm1 libxfixes3 libglib2.0-0 >/dev/null
  fi
fi

# 2. Ensure headless Blender 5.2+ is installed (root /opt/blender or non-root ~/.local/blender)
BLENDER_BIN="${BLENDER_BIN:-$(command -v blender || true)}"
for cand in /opt/blender/blender "${HOME}/.local/blender/blender"; do
  if [ -z "${BLENDER_BIN}" ] && [ -x "${cand}" ]; then
    BLENDER_BIN="${cand}"
  fi
done
if [ -z "${BLENDER_BIN}" ]; then
  BLENDER_DIR="/opt/blender"
  if [ "$(id -u)" -ne 0 ] && [ -z "${SUDO}" ]; then
    BLENDER_DIR="${HOME}/.local/blender"
  fi
  echo "[SETUP] Installing headless Blender 5.2 LTS into ${BLENDER_DIR}..."
  if [ "${BLENDER_DIR}" = "/opt/blender" ] && [ -n "${SUDO}" ]; then
    ${SUDO} mkdir -p "${BLENDER_DIR}"
    ${SUDO} chown -R "$(id -u):$(id -g)" "${BLENDER_DIR}"
  else
    mkdir -p "${BLENDER_DIR}"
  fi
  curl -L --fail --progress-bar "${BLENDER_URL}" | tar -xJ --strip-components=1 -C "${BLENDER_DIR}"
  BLENDER_BIN="${BLENDER_DIR}/blender"
fi

# 3. Ensure REACH Python package is installed cleanly (PEP 668 / Ubuntu 24.04 safe via isolated venv fallback)
REACH_PY="${REACH_PY:-python3}"
NEED_HANDS_PKG="${TRACK_HANDS}"
_has_reach() {
  "${REACH_PY}" -c "import reachkit; import sys; sys.exit(0 if ('${NEED_HANDS_PKG}'!='1' or __import__('mediapipe') and __import__('cv2')) else 1)" >/dev/null 2>&1
}
if ! _has_reach; then
  if [ -x "${WORK_DIR}/reach-venv/bin/python" ]; then
    REACH_PY="${WORK_DIR}/reach-venv/bin/python"
  fi
fi
if ! _has_reach; then
  EXTRAS=""
  [ "${TRACK_HANDS}" = "1" ] && EXTRAS="[hands]"
  if ! "${REACH_PY}" -m pip install -q -e "${REPO_ROOT}${EXTRAS}" 2>/dev/null; then
    echo "[SETUP] Creating dedicated REACH Python venv at ${WORK_DIR}/reach-venv..."
    mkdir -p "${WORK_DIR}"
    python3 -m venv "${WORK_DIR}/reach-venv" || uv venv "${WORK_DIR}/reach-venv"
    REACH_PY="${WORK_DIR}/reach-venv/bin/python"
    "${REACH_PY}" -m pip install -q -e "${REPO_ROOT}${EXTRAS}"
  fi
fi

# 4. Stage 1A — FlowHMR 52-joint SMPL-H capture (skipped if --flowhmr-npz provided)
if [ -z "${FLOWHMR_NPZ}" ]; then
  VID_BASE="$(basename -- "${VIDEO}")"
  VID_STEM="${VID_BASE%.*}"
  CLIP_NAME="$(printf '%s' "${VID_STEM}" | tr -c 'A-Za-z0-9._-' '_')"
  [ -n "${CLIP_NAME}" ] || CLIP_NAME="clip"
  SCALED_VIDEO="${WORK_DIR}/inputs/${CLIP_NAME}.mp4"
  mkdir -p "${WORK_DIR}/inputs"
  echo "[1A/4] Preparing video (${CLIP_NAME}) & running FlowHMR on GPU..."
  ffmpeg -y -loglevel error -i "${VIDEO}" \
    -vf "scale='trunc(if(gt(iw,ih),min(${MAX_DIM},iw),-2)/2)*2':'trunc(if(gt(iw,ih),-2,min(${MAX_DIM},ih))/2)*2'" \
    -c:v libx264 -crf 16 -pix_fmt yuv420p -an "${SCALED_VIDEO}"
  WORK_DIR="${WORK_DIR}" bash "${WORK_DIR}/inputs/run_clip.sh" "${CLIP_NAME}" "${VGGT_INTERVAL}"
  FLOWHMR_NPZ="${WORK_DIR}/FlowHMR/output/${CLIP_NAME}/flowhmr_latest.npz"
  if [ ! -f "${FLOWHMR_NPZ}" ]; then
    FLOWHMR_NPZ="$(find "${WORK_DIR}/FlowHMR/output/${CLIP_NAME}" -name 'flowhmr_latest.npz' 2>/dev/null | head -n 1 || true)"
  fi
  if [ -z "${FLOWHMR_NPZ}" ] || [ ! -f "${FLOWHMR_NPZ}" ]; then
    echo "ERROR: FlowHMR did not produce flowhmr_latest.npz under ${WORK_DIR}/FlowHMR/output/${CLIP_NAME}" >&2
    exit 1
  fi
  cp "${FLOWHMR_NPZ}" "${OUT_DIR}/flowhmr_latest.npz"
fi

# 5. Stage 1B — Export target character rest skeleton
REST_NPZ="${OUT_DIR}/character_rest.npz"
echo "[1B/4] Exporting target character rest skeleton..."
"${BLENDER_BIN}" --background --factory-startup --python-exit-code 1 \
  --python "${REPO_ROOT}/blender/export_canonical_npz.py" -- \
  --input "${CHARACTER}" --rest-only --output "${REST_NPZ}"

# Optional Close-Up Hands pass
HANDS_ARGS=()
if [ "${TRACK_HANDS}" = "1" ] && [ -n "${VIDEO}" ]; then
  HANDS_NPZ="${OUT_DIR}/cropped_hands.npz"
  MP_MODELS_DIR="${WORK_DIR}/models/mediapipe"
  mkdir -p "${MP_MODELS_DIR}"
  echo "[OPT] Running 2x cropped-ROI MediaPipe hand tracking..."
  "${REACH_PY}" "${REPO_ROOT}/integrations/track_hands_cropped.py" \
    --video "${VIDEO}" --out-npz "${HANDS_NPZ}" \
    --models-dir "${MP_MODELS_DIR}" \
    --debug-sheet "${OUT_DIR}/cropped_hands_debug.png"
  HANDS_ARGS=(--hands "${HANDS_NPZ}")
fi

# 6. Stage 2 — Universal SMPL-H -> Character Retargeting
RETARGET_NPZ="${OUT_DIR}/character_retargeted.npz"
RET_ARGS=(
  --flowhmr "${FLOWHMR_NPZ}"
  --rig-npz "${REST_NPZ}"
  --fps "${FPS}"
  --ground-mode "${GROUND_MODE}"
  --overwrite
  --output "${RETARGET_NPZ}"
)
if [ "${REMOVE_DRIFT}" = "1" ]; then
  RET_ARGS+=(--remove-drift)
fi
if [ -n "${BONE_MAP}" ]; then
  RET_ARGS+=(--bone-map "${BONE_MAP}")
fi
if [ "${#HANDS_ARGS[@]}" -gt 0 ]; then
  RET_ARGS+=("${HANDS_ARGS[@]}")
fi

echo "[2/4] Running universal SMPL-H retargeting..."
"${REACH_PY}" -m reachkit retarget "${RET_ARGS[@]}"

FINAL_NPZ="${RETARGET_NPZ}"
BAKE_EXTRA_ARGS=()

# Optional Contacts pass
if [ -n "${CONTACT_MODE}" ]; then
  CONTACT_DIR="${OUT_DIR}/contact_${CONTACT_MODE}"
  CON_ARGS=(
    --input "${RETARGET_NPZ}"
    --mode "${CONTACT_MODE}"
    --fps "${FPS}"
    --overwrite
    --output "${CONTACT_DIR}"
  )
  if [ "${CONTACT_MODE}" = "walk" ] || [ "${CONTACT_MODE}" = "playful" ]; then
    CON_ARGS+=(--preserve-yaw)
  fi
  if [ -n "${BONE_MAP}" ]; then
    CON_ARGS+=(--bone-map "${BONE_MAP}")
  fi
  echo "[OPT] Solving ${CONTACT_MODE} world contacts..."
  "${REACH_PY}" -m reachkit contact "${CON_ARGS[@]}"
  FINAL_NPZ="${CONTACT_DIR}/solved_${CONTACT_MODE}.npz"
  BAKE_EXTRA_ARGS+=(--contacts "${CONTACT_DIR}/world_contacts.json")
fi

# 7. Stage 3 — Bake & Verify unified single-clip GLB
echo "[3/4] Baking motion onto character & verifying GLB..."
BAKE_ARGS=(
  --rig "${CHARACTER}"
  --npz "${FINAL_NPZ}"
  --output-glb "${OUTPUT_GLB}"
)
VERIFY_ARGS=(
  --glbs "${OUTPUT_GLB}"
  --out-json "${OUT_DIR}/glb_verify.json"
)
if [ -n "${BONE_MAP}" ]; then
  BAKE_ARGS+=(--bone-map "${BONE_MAP}")
  VERIFY_ARGS+=(--bone-map "${BONE_MAP}")
fi
if [ "${#BAKE_EXTRA_ARGS[@]}" -gt 0 ]; then
  BAKE_ARGS+=("${BAKE_EXTRA_ARGS[@]}")
fi

"${BLENDER_BIN}" --background --factory-startup --python-exit-code 1 \
  --python "${REPO_ROOT}/blender/bake_motion.py" -- "${BAKE_ARGS[@]}"

"${BLENDER_BIN}" --background --factory-startup --python-exit-code 1 \
  --python "${REPO_ROOT}/blender/verify_glb.py" -- "${VERIFY_ARGS[@]}"

echo "[4/4] E2E COMPLETE -> ${OUTPUT_GLB}"
