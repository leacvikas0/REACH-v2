#!/usr/bin/env bash
# Provision upstream FlowHMR (52-joint SMPL-H video mocap) + MediaPipe hand models
# onto any Ubuntu 22.04/24.04 Linux machine or persistent Modal volume mounted at WORK_DIR.
#
# Installs upstream FlowHMR's ungated default perception stack (YOLO26m + Pi4 camera)
# plus C++ RGBMocapCorrection & KimodoMotionCorrection for `--postprocess`.
#
# Environment variables:
#   WORK_DIR              Root persistent directory (default: /work)
#   VENV_DIR              Python 3.10 virtualenv path (default: /opt/flowhmr-env)
#   FLOWHMR_REV           Pinned github.com/flowhmr/flowhmr commit (default: 534f5a1f3041f728517657ebe1f88380811a0075)
#   HF_TOKEN              HuggingFace token (or ${HOME}/.cache/huggingface/token) for gated SAM 3D Body
#   HF_SAM_ENDPOINT       Optional Cloudflare Worker proxy URL for gated SAM 3D Body (hides real HF_TOKEN)
#   HF_SAM_TOKEN          Optional scoped WORKER_AUTH_KEY for HF_SAM_ENDPOINT (defaults to HF_TOKEN)
#   SMPLH_MODEL_PATH      Optional local path to your registered MPI SMPL-H neutral model.npz
#   SMPLH_SOURCE          auto | local | mirror (default: auto; auto fetches SHA256-verified mirror if no local file)
#   INSTALL_LEGACY_YOLOX  1 = also build YOLOX-L submodule/ckpt (default: 0)
#   ARCHIVE_ENV           1 = pack VENV_DIR to WORK_DIR/environments/flowhmr-python310-cu118.tar.zst (default: 0)
set -euo pipefail

WORK_DIR="${WORK_DIR:-/work}"
VENV_DIR="${VENV_DIR:-/opt/flowhmr-env}"
FLOWHMR_DIR="${WORK_DIR}/FlowHMR"
FLOWHMR_REV="${FLOWHMR_REV:-534f5a1f3041f728517657ebe1f88380811a0075}"
SMPLH_MODEL_PATH="${SMPLH_MODEL_PATH:-}"
SMPLH_SOURCE="${SMPLH_SOURCE:-auto}"
INSTALL_LEGACY_YOLOX="${INSTALL_LEGACY_YOLOX:-0}"
ARCHIVE_ENV="${ARCHIVE_ENV:-0}"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

mkdir -p "${WORK_DIR}/inputs" "${WORK_DIR}/logs" "${WORK_DIR}/manifests" \
  "${WORK_DIR}/cache/torch" "${WORK_DIR}/cache/huggingface" "${WORK_DIR}/environments" \
  "${WORK_DIR}/models/mediapipe"

echo "[1/7] Checking system tools, C++ toolchain (cmake/eigen3), and uv..."
if command -v apt-get >/dev/null 2>&1; then
  NEED_APT=0
  for cmd in git curl ffmpeg tar zstd cmake g++; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
      NEED_APT=1
    fi
  done
  if [ ! -d /usr/include/eigen3 ]; then
    NEED_APT=1
  fi
  if [ "${NEED_APT}" = "1" ]; then
    ${SUDO} apt-get update -qq
    DEBIAN_FRONTEND=noninteractive ${SUDO} apt-get install -y -qq \
      git curl wget build-essential cmake libeigen3-dev tar gzip zstd ffmpeg libgl1 libglib2.0-0 pkg-config >/dev/null
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

HF_CACHE_DIR="${HF_HOME:-${HOME}/.cache/huggingface}"
if [ -n "${HF_TOKEN:-}" ] && [ ! -f "${HF_CACHE_DIR}/token" ]; then
  mkdir -p "${HF_CACHE_DIR}"
  printf '%s' "${HF_TOKEN}" > "${HF_CACHE_DIR}/token"
  chmod 600 "${HF_CACHE_DIR}/token"
fi

echo "[2/7] Cloning / pinning upstream FlowHMR (${FLOWHMR_REV}) into ${FLOWHMR_DIR}..."
if [ ! -d "${FLOWHMR_DIR}/.git" ]; then
  git clone --recursive https://github.com/flowhmr/flowhmr.git "${FLOWHMR_DIR}"
fi
cd "${FLOWHMR_DIR}"
git fetch --all --tags || true
git checkout "${FLOWHMR_REV}"
git submodule update --init --recursive -- third_party/sam-3d-body third_party/KimodoMotionCorrection third_party/RGBMocapCorrection || git submodule update --init --recursive
git rev-parse HEAD > "${WORK_DIR}/manifests/source_revision.txt"

echo "[3/7] Creating standalone Python 3.10 environment at ${VENV_DIR} & installing PyTorch 2.5.1+cu118..."
VENV_PARENT="$(dirname "${VENV_DIR}")"
if [ ! -d "${VENV_PARENT}" ]; then
  ${SUDO} mkdir -p "${VENV_PARENT}" 2>/dev/null || mkdir -p "${VENV_PARENT}"
fi
if [ ! -w "${VENV_PARENT}" ] && [ -n "${SUDO}" ]; then
  ${SUDO} mkdir -p "${VENV_DIR}"
  ${SUDO} chown -R "$(id -u):$(id -g)" "${VENV_DIR}"
fi
uv python install 3.10
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  uv venv --python 3.10 --python-preference only-managed --seed "${VENV_DIR}"
fi
PY="${VENV_DIR}/bin/python"

uv pip install --python "${PY}" pip setuptools==75.8.2 wheel 'numpy<2'
uv pip install --python "${PY}" \
  torch==2.5.1+cu118 torchvision==0.20.1+cu118 \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  --index-strategy unsafe-best-match

echo "[4/7] Installing FlowHMR deps, ungated Pi4 camera, and C++ post-processing..."
uv pip install --python "${PY}" -r "${FLOWHMR_DIR}/requirements.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  --index-strategy unsafe-best-match
if [ -f "${FLOWHMR_DIR}/tools/web/requirements.txt" ]; then
  uv pip install --python "${PY}" -r "${FLOWHMR_DIR}/tools/web/requirements.txt" \
    'numpy<2' 'torch==2.5.1+cu118' 'torchvision==0.20.1+cu118' 'setuptools==75.8.2' \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    --index-strategy unsafe-best-match
fi

# Setup upstream's default pure-PyTorch Pi4 camera code
if [ -f "${FLOWHMR_DIR}/tools/setup_pi4_camera.py" ]; then
  "${PY}" "${FLOWHMR_DIR}/tools/setup_pi4_camera.py"
fi

# Build C++ RGBMocapCorrection & KimodoMotionCorrection so `--postprocess` works cleanly
if [ -d "${FLOWHMR_DIR}/third_party/KimodoMotionCorrection" ]; then
  uv pip install --python "${PY}" 'pybind11==2.11.1'
  CMAKE_ARGS="-DEigen3_DIR=/usr/share/eigen3/cmake" \
    uv pip install --python "${PY}" --no-build-isolation --no-deps \
    "${FLOWHMR_DIR}/third_party/KimodoMotionCorrection" \
    "${FLOWHMR_DIR}/third_party/RGBMocapCorrection"
fi

if [ "${INSTALL_LEGACY_YOLOX}" = "1" ] && [ -d "${FLOWHMR_DIR}/third_party/YOLOX" ]; then
  CC=gcc CXX=g++ MAX_JOBS=1 uv pip install --python "${PY}" --no-build-isolation --no-deps -e "${FLOWHMR_DIR}/third_party/YOLOX"
fi

echo "[5/7] Downloading models (FlowHMR, YOLO26m, Pi4, J_regressor, MediaPipe, SMPL-H, SAM 3D Body)..."
"${PY}" - "${WORK_DIR}" "${FLOWHMR_DIR}" "${SMPLH_MODEL_PATH}" "${SMPLH_SOURCE}" "${INSTALL_LEGACY_YOLOX}" <<'PY'
import hashlib
import json
import os
import pathlib
import shutil
import sys
import urllib.request
import numpy as np
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

work_dir = pathlib.Path(sys.argv[1])
root = pathlib.Path(sys.argv[2])
smplh_src = sys.argv[3].strip()
smplh_source_mode = sys.argv[4].strip().lower()
install_yolox = sys.argv[5].strip() == "1"

api = HfApi()
status = {"open_models": {}, "mediapipe": {}, "sam_3d_body": "MISSING", "smplh_neutral": "MISSING"}

# 1. Ungated HuggingFace weights matching FlowHMR defaults (YOLO26m + Pi4 + FlowHMR 0.46B)
open_hf = [
    ("fafsaf1/flowhmr-0.46B", root / "checkpoints", ["config.json", "flowhmr_latest/*"]),
    ("Ultralytics/YOLO26", root / "ckpts/yolo26m", ["yolo26m.pt"]),
    ("yyfz233/Pi4", root / "ckpts/pi4", ["model.safetensors"]),
]
for repo, dest, patterns in open_hf:
    info = HfApi(endpoint="https://huggingface.co", token=False).model_info(repo)
    print(f"Downloading ungated {repo} (rev {info.sha[:10]})...", flush=True)
    snapshot_download(
        repo,
        revision=info.sha,
        allow_patterns=patterns,
        local_dir=str(dest),
        endpoint="https://huggingface.co",
        token=False,
        max_workers=2,
    )
    status["open_models"][repo] = {"revision": info.sha, "path": str(dest)}

# 2. Public GitHub / GCS assets (SMPL neutral J_regressor + MediaPipe hand/pose .task models)
public_files = [
    ("https://raw.githubusercontent.com/zju3dv/GVHMR/main/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt", root / "assets/body_models/smpl_neutral_J_regressor.pt"),
    ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task", work_dir / "models/mediapipe/pose_landmarker_heavy.task"),
    ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task", work_dir / "models/mediapipe/hand_landmarker.task"),
]
if install_yolox:
    public_files.append(("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth", root / "ckpts/yolox/yolox_l.pth"))

for url, dest in public_files:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file() or dest.stat().st_size == 0:
        print(f"Downloading public asset {dest.name}...", flush=True)
        urllib.request.urlretrieve(url, str(dest))
    status["open_models"][dest.name] = {"path": str(dest), "bytes": dest.stat().st_size}

# 3. Gated Meta SAM 3D Body (requires HF approval on https://huggingface.co/facebook/sam-3d-body-dinov3
#    or an HF_SAM_ENDPOINT / HF_ENDPOINT Cloudflare Worker capability URL — zero HF_TOKEN needed by client)
sam_dest = root / "ckpts/sam-3d-body-dinov3"
sam_endpoint = (os.environ.get("HF_SAM_ENDPOINT") or os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or None
sam_token = (os.environ.get("HF_SAM_TOKEN") or os.environ.get("HF_TOKEN") or "").strip() or (False if sam_endpoint else None)
if (sam_dest / "model.ckpt").is_file() and (sam_dest / "assets/mhr_model.pt").is_file():
    status["sam_3d_body"] = "READY"
else:
    try:
        sam_api = HfApi(endpoint=sam_endpoint, token=sam_token) if sam_endpoint else api
        info = sam_api.model_info("facebook/sam-3d-body-dinov3")
        print(f"Downloading gated facebook/sam-3d-body-dinov3 (rev {info.sha[:10]})...", flush=True)
        snapshot_download(
            "facebook/sam-3d-body-dinov3",
            revision=info.sha,
            local_dir=str(sam_dest),
            allow_patterns=["model.ckpt", "model_config.yaml", "assets/mhr_model.pt", "LICENSE"],
            endpoint=sam_endpoint,
            token=sam_token,
            max_workers=2,
        )
        status["sam_3d_body"] = "READY"
    except Exception as exc:
        status["sam_3d_body"] = f"PENDING_APPROVAL ({type(exc).__name__})"
        print(
            "\n[ACTION NEEDED] Gated model facebook/sam-3d-body-dinov3 could not be downloaded yet.\n"
            "  1. Request access at: https://huggingface.co/facebook/sam-3d-body-dinov3\n"
            "  2. Set HF_TOKEN (or Modal secret 'huggingface-secret') and re-run setup or `python cloud/modal_setup.py download-sam`.\n",
            flush=True,
        )

# 4. SMPL-H neutral model.npz (local registered file preferred; SHA256-verified mirror fallback when smplh_source in {'auto','mirror'})
EXPECTED_SMPLH_SHA256 = "a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df"
MIRROR_REPO = "lithiumice/models_hub"
MIRROR_REV = "363972831b553e4f5b62d11d509e98830d930c97"
MIRROR_FILE = "4_SMPLhub/smplh/neutral/model.npz"

def validate_and_install_smplh(src_file: pathlib.Path, dst_file: pathlib.Path) -> None:
    with np.load(src_file, allow_pickle=False) as m:
        expected = {
            "v_template": (6890, 3),
            "J_regressor": (52, 6890),
            "weights": (6890, 52),
            "kintree_table": (2, 52),
        }
        for key, shape in expected.items():
            if key not in m or tuple(m[key].shape) != shape or not np.isfinite(m[key]).all():
                raise ValueError(f"Invalid SMPL-H model array {key!r} in {src_file}")
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if src_file.resolve() != dst_file.resolve():
        shutil.copyfile(src_file, dst_file)

smplh_dest = root / "assets/body_models/smplh/neutral/model.npz"
if smplh_src and pathlib.Path(smplh_src).is_file():
    validate_and_install_smplh(pathlib.Path(smplh_src), smplh_dest)
    status["smplh_neutral"] = "READY_LOCAL"
elif smplh_dest.is_file():
    validate_and_install_smplh(smplh_dest, smplh_dest)
    status["smplh_neutral"] = "READY_EXISTING"
elif smplh_source_mode in ("auto", "mirror"):
    print(f"Downloading SHA256-verified SMPL-H neutral from public mirror {MIRROR_REPO} (MPI SMPL-H terms apply)...", flush=True)
    dl = pathlib.Path(
        hf_hub_download(
            MIRROR_REPO,
            MIRROR_FILE,
            revision=MIRROR_REV,
            endpoint="https://huggingface.co",
            token=False,
            cache_dir=str(work_dir / "cache/hf_public"),
        )
    )
    digest = hashlib.sha256(dl.read_bytes()).hexdigest()
    if digest != EXPECTED_SMPLH_SHA256:
        raise RuntimeError(f"SMPL-H checksum mismatch: {digest} != {EXPECTED_SMPLH_SHA256}")
    validate_and_install_smplh(dl, smplh_dest)
    status["smplh_neutral"] = "READY_MIRROR_SHA256_VERIFIED"
else:
    print(
        "\n[ACTION NEEDED] SMPL-H neutral model.npz not installed (`SMPLH_SOURCE=local`).\n"
        "  1. Register & download SMPL-H neutral from: https://mano.is.tue.mpg.de/download.php\n"
        "  2. Pass `--smplh-model <file.npz>` or `SMPLH_SOURCE=mirror`.\n",
        flush=True,
    )

(work_dir / "manifests/setup_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
print(json.dumps(status, indent=2), flush=True)
PY

echo "[6/7] Installing ready-to-run ${WORK_DIR}/inputs/run_clip.sh..."
cat > "${WORK_DIR}/inputs/run_clip.sh" <<'CLIPSH'
#!/usr/bin/env bash
# Usage: bash /work/inputs/run_clip.sh <clip_name> [camera_interval]
set -euo pipefail

CLIP="${1:?Usage: run_clip.sh <clip_name> [camera_interval]}"
CAM_INTERVAL="${2:-5}"
WORK_DIR="${WORK_DIR:-/work}"
VENV_DIR="${VENV_DIR:-/opt/flowhmr-env}"
FLOWHMR_DIR="${WORK_DIR}/FlowHMR"
VIDEO="${WORK_DIR}/inputs/${CLIP}.mp4"
OUT_ROOT="${FLOWHMR_DIR}/output"

if [ ! -f "${VIDEO}" ]; then
  echo "ERROR: Input video not found: ${VIDEO}" >&2
  exit 1
fi

# Auto-restore archived Python env on ephemeral Modal GPU containers
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  ARCHIVE="${WORK_DIR}/environments/flowhmr-python310-cu118.tar.zst"
  if [ ! -f "${ARCHIVE}" ]; then
    echo "ERROR: Neither ${VENV_DIR} nor ${ARCHIVE} exists. Run cloud/bootstrap_flowhmr.sh first." >&2
    exit 1
  fi
  echo "Restoring FlowHMR environment from ${ARCHIVE}..."
  FIRST_ENTRY="$(tar -I zstd -tf "${ARCHIVE}" | head -n 1 || true)"
  if [[ "${FIRST_ENTRY}" == */* && ! -d "/$(echo "${FIRST_ENTRY}" | cut -d/ -f1)" && "${FIRST_ENTRY}" != opt/* && "${FIRST_ENTRY}" != root/* && "${FIRST_ENTRY}" != home/* && "${FIRST_ENTRY}" != work/* ]]; then
    mkdir -p "$(dirname "${VENV_DIR}")"
    tar -C "$(dirname "${VENV_DIR}")" -I zstd -xf "${ARCHIVE}"
  else
    tar -C / -I zstd -xf "${ARCHIVE}"
  fi
fi

export TORCH_HOME="${WORK_DIR}/cache/torch"
export HF_HOME="${WORK_DIR}/cache/huggingface"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
mkdir -p "${TORCH_HOME}" "${HF_HOME}" "${OUT_ROOT}"

cd "${FLOWHMR_DIR}"
"${VENV_DIR}/bin/python" - "${FLOWHMR_DIR}" "${VIDEO}" "${OUT_ROOT}" "${CLIP}" "${CAM_INTERVAL}" <<'PY'
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import torch

flowhmr_dir = pathlib.Path(sys.argv[1])
video_path = pathlib.Path(sys.argv[2])
out_root = pathlib.Path(sys.argv[3])
clip = sys.argv[4]
cam_interval = int(sys.argv[5])

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for FlowHMR inference (L40S / RTX 4090 / A100).")

sys.path.insert(0, str(flowhmr_dir))
from flowhmr.utils.video_cache import video_output_name

# Auto-detect installed perception stack (supports both new YOLO26m+Pi4 and legacy YOLOX+VGGT)
detector = "yolo26m" if (flowhmr_dir / "ckpts/yolo26m/yolo26m.pt").is_file() else "yolox"
camera = "pi4" if (flowhmr_dir / "ckpts/pi4/model.safetensors").is_file() else "vggt"

postprocess_flag = []
try:
    import RGBMocapCorrection  # noqa: F401
    import motion_correction  # noqa: F401
    postprocess_flag = ["--postprocess"]
except ImportError:
    postprocess_flag = []

# Run inside isolated temp mirror name or resolve exact video_output_name so stale clips never leak
expected_name = video_output_name(str(video_path), str(out_root))
expected_dir = out_root / expected_name

t0 = time.time()
cmd = [
    sys.executable,
    str(flowhmr_dir / "run_v2m_demo_generation.py"),
    str(video_path),
    "--detector", detector,
    "--camera", camera,
    "--camera_interval", str(cam_interval),
    "--overwrite",
    *postprocess_flag,
]
print("Running upstream FlowHMR:", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=str(flowhmr_dir), check=True)

# Locate produced NPZ (flowhmr_latest.npz written directly by run_v2m_demo_generation.py)
npz_path = expected_dir / "flowhmr_latest.npz"
if not npz_path.is_file():
    hits = sorted(expected_dir.glob("*.npz")) if expected_dir.is_dir() else []
    if not hits:
        raise FileNotFoundError(f"FlowHMR finished but produced no .npz in {expected_dir}")
    npz_path = hits[0]

# Copy deterministically to <out_root>/<clip>/flowhmr_latest.npz for downstream runners
dest_dir = out_root / clip
dest_dir.mkdir(parents=True, exist_ok=True)
dest_npz = dest_dir / "flowhmr_latest.npz"
if npz_path.resolve() != dest_npz.resolve():
    shutil.copyfile(npz_path, dest_npz)

report = {
    "ok": True,
    "clip": clip,
    "detector": detector,
    "camera": camera,
    "postprocess": bool(postprocess_flag),
    "source_npz": str(npz_path),
    "flowhmr_npz": str(dest_npz),
    "gpu": torch.cuda.get_device_name(0),
    "elapsed_s": round(time.time() - t0, 2),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
}
print(json.dumps(report, indent=2), flush=True)
PY
CLIPSH
chmod +x "${WORK_DIR}/inputs/run_clip.sh"

echo "[7/7] Verifying FlowHMR imports (including Pi4, Ultralytics, and postprocess) & optional archive..."
"${PY}" -m pip freeze > "${WORK_DIR}/manifests/pip_freeze.txt"
(cd "${FLOWHMR_DIR}" && "${PY}" -c "import torch, torchvision, cv2, numpy, scipy, ultralytics, huggingface_hub; import RGBMocapCorrection, motion_correction; from flowhmr.pipeline.v2m_inference import V2MInferenceEngine; print('FLOWHMR_ENV_OK', torch.__version__, numpy.__version__)")

if [ "${ARCHIVE_ENV}" = "1" ]; then
  command -v zstd >/dev/null 2>&1 || { echo "ERROR: zstd is required when ARCHIVE_ENV=1" >&2; exit 1; }
  ARCHIVE_PATH="${WORK_DIR}/environments/flowhmr-python310-cu118.tar.zst"
  echo "Archiving ${VENV_DIR} + uv python runtime -> ${ARCHIVE_PATH}..."
  ARCHIVE_TARGETS=("${VENV_DIR#/}")
  UV_PY_DIR="${HOME#/}/.local/share/uv/python"
  if [ -d "/${UV_PY_DIR}" ]; then
    ARCHIVE_TARGETS+=("${UV_PY_DIR}")
  fi
  tar -C / -I 'zstd -1 -T0' -cf "${ARCHIVE_PATH}" "${ARCHIVE_TARGETS[@]}"
  sha256sum "${ARCHIVE_PATH}" > "${WORK_DIR}/manifests/environment.sha256"
  ls -lh "${ARCHIVE_PATH}"
fi

sync "${WORK_DIR}" || true
echo "FLOWHMR_BOOTSTRAP_DONE"
