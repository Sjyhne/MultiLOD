#!/usr/bin/env bash
# Create dedicated conda env and install LIMAP (+ LSD / DeepLSD) for MultiLOD.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_NAME="${LIMAP_ENV_NAME:-limap_multilod}"
LIMAP_DIR="${ROOT}/third_party/limap"
PYTHON_VERSION="${LIMAP_PYTHON_VERSION:-3.11}"

echo "[limap] repo root: ${ROOT}"
echo "[limap] env: ${ENV_NAME}"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" cmake ninja pip
fi
conda activate "${ENV_NAME}"

mkdir -p "${ROOT}/third_party"
if [[ ! -d "${LIMAP_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/cvg/limap.git "${LIMAP_DIR}"
fi

python -m pip install -U pip wheel setuptools
# Published wheel = compiled core (no local C++ build / system cmake deps).
python -m pip install 'pylimap==2.0.0' 'pylimap[all]==2.0.0'

# Detectors / matchers from LIMAP requirements (skip pxwplanar: planes not needed).
python -m pip install \
  'pytlsd@git+https://github.com/iago-suarez/pytlsd.git@4180ab8' \
  'deeplsd@git+https://github.com/cvg/DeepLSD.git@88c589d' \
  'gluestick@git+https://github.com/cvg/GlueStick.git@7d81673' \
  'hloc@git+https://github.com/cvg/Hierarchical-Localization.git@a3e5731'

# MultiLOD glue extras. Headless OpenCV: cair boxes often lack libGL.
python -m pip uninstall -y opencv-python opencv-contrib-python >/dev/null 2>&1 || true
python -m pip install laspy lazrs pillow matplotlib opencv-python-headless


python - <<'PY'
import limap
import pytlsd
print("limap", limap.__version__)
print("pytlsd OK")
try:
    import deeplsd  # noqa: F401
    print("deeplsd OK")
except Exception as exc:  # pragma: no cover
    print("deeplsd unavailable:", exc)
PY

echo "[limap] done. Activate with: conda activate ${ENV_NAME}"
echo "[limap] Prefer GPU 5/6/7 on cair-gpu15 (CUDA_VISIBLE_DEVICES=5)."
