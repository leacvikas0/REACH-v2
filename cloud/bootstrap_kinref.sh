#!/usr/bin/env bash
# Provision optional upstream KinRef C_GEO (github.com/seokhyeonhong/kinematic-refinement)
# onto any Ubuntu 22.04/24.04 machine or Modal volume mounted at WORK_DIR (default: /work).
#
# Uses lean CPU-only PyTorch 2.4.1 + CPU PyG wheels (matches Modal CPU runtime in integrations/kinref_modal.py)
# and bundles uv's standalone managed Python 3.10 so restore works cleanly across Ubuntu/Debian containers.
set -euo pipefail

WORK_DIR="${WORK_DIR:-/work}"
VENV_DIR="${VENV_DIR:-/opt/kinref-env}"
KINREF_DIR="${WORK_DIR}/kinref"
REPO_DIR="${KINREF_DIR}/repo"
KINREF_CKPT_PATH="${KINREF_CKPT_PATH:-}"
ARCHIVE_ENV="${ARCHIVE_ENV:-0}"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

mkdir -p "${KINREF_DIR}/logs" "${KINREF_DIR}/cache" "${KINREF_DIR}/results"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

echo "[1/5] Ensuring uv & standalone Python 3.10 venv at ${VENV_DIR}..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

VENV_PARENT="$(dirname "${VENV_DIR}")"
if [ ! -w "${VENV_PARENT}" ] && [ -n "${SUDO}" ]; then
  ${SUDO} mkdir -p "${VENV_DIR}"
  ${SUDO} chown -R "$(id -u):$(id -g)" "${VENV_DIR}"
fi
uv python install 3.10
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  uv venv --python 3.10 --python-preference only-managed --seed "${VENV_DIR}"
fi
PY="${VENV_DIR}/bin/python"

echo "[2/5] Cloning pinned upstream kinematic-refinement + fairmotion submodule..."
if [ ! -d "${REPO_DIR}/.git" ]; then
  git clone --recurse-submodules https://github.com/seokhyeonhong/kinematic-refinement.git "${REPO_DIR}"
fi
git -C "${REPO_DIR}" checkout cdadbfd188beb4030726b670cd21a2bdb82bff61
git -C "${REPO_DIR}" submodule update --init --recursive
git -C "${REPO_DIR}" rev-parse HEAD > "${KINREF_DIR}/source_revision.txt"

echo "[3/5] Installing lean CPU PyTorch 2.4.1 + PyG + fairmotion + KinRef..."
uv pip install --python "${PY}" 'numpy==1.26.4' 'setuptools<81'
uv pip install --python "${PY}" torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "${PY}" pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  --find-links https://data.pyg.org/whl/torch-2.4.1+cpu.html --no-index --no-deps
uv pip install --python "${PY}" \
  'torch_geometric==2.6.1' 'scipy==1.13.1' tqdm 'ipython<9' \
  tensorboard 'matplotlib<3.11' plotly pyyaml pynvml gputil trimesh glfw imgui opencv-python-headless \
  'scikit-learn<1.7' 'PyOpenGL==3.1.0' pillow 'numpy==1.26.4'
uv pip install --python "${PY}" --no-deps -e "${REPO_DIR}/src/fairmotion" -e "${REPO_DIR}"

echo "[4/5] Verifying bundled/supplied geo checkpoint & CPU model load..."
CKPT_DST="${REPO_DIR}/result/geo/last_model.pt"
if [ -n "${KINREF_CKPT_PATH}" ] && [ -f "${KINREF_CKPT_PATH}" ]; then
  mkdir -p "$(dirname "${CKPT_DST}")"
  cp "${KINREF_CKPT_PATH}" "${CKPT_DST}"
fi

cd "${REPO_DIR}/src"
"${PY}" - "${CKPT_DST}" <<'PY'
import pathlib, sys
import torch, torch_geometric, torch_scatter, torch_sparse, torch_cluster, pyg_lib
import fairmotion
from kinref.geo_model import make_load_model

ckpt = pathlib.Path(sys.argv[1])
print("KINREF_IMPORTS_OK", torch.__version__, torch_geometric.__version__, flush=True)
if ckpt.is_file():
    model, cfg = make_load_model("geo", "cpu")
    model.eval()
    print("KINREF_GEO_MODEL_READY", sum(p.numel() for p in model.parameters()), flush=True)
else:
    raise FileNotFoundError(
        f"Expected pretrained KinRef checkpoint at {ckpt}. Provide KINREF_CKPT_PATH=/path/to/last_model.pt."
    )
PY

"${PY}" -m pip freeze > "${KINREF_DIR}/pip_freeze.txt"

if [ "${ARCHIVE_ENV}" = "1" ]; then
  echo "[5/5] Archiving ${VENV_DIR} + standalone Python runtime -> ${KINREF_DIR}/runtime_env.tar.gz..."
  ARCHIVE_TARGETS=("${VENV_DIR#/}")
  UV_PY_DIR="${HOME#/}/.local/share/uv/python"
  if [ -d "/${UV_PY_DIR}" ]; then
    ARCHIVE_TARGETS+=("${UV_PY_DIR}")
  fi
  tar -C / -I 'gzip -1' -cf "${KINREF_DIR}/runtime_env.tar.gz" "${ARCHIVE_TARGETS[@]}"
  sha256sum "${KINREF_DIR}/runtime_env.tar.gz" > "${KINREF_DIR}/runtime_env.sha256"
  ls -lh "${KINREF_DIR}/runtime_env.tar.gz"
fi

sync "${WORK_DIR}" || true
echo "KINREF_BOOTSTRAP_DONE"
