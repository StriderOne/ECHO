#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-echo-contrastive-data}"
PYTHON_BIN="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
SITE_DIR="$(conda run -n "$ENV_NAME" python -c 'import site; print(site.getsitepackages()[0])')"
ENV_BIN_DIR="$(dirname "$PYTHON_BIN")"
WORK_DIR="$(mktemp -d)"
CUDART_LINK_DIR="$WORK_DIR/cuda-lib"
trap 'rm -rf "$WORK_DIR"' EXIT

export CUDA_HOME="$SITE_DIR/nvidia/cu13"
mkdir -p "$CUDART_LINK_DIR"
ln -sf "$CUDA_HOME/lib/libcudart.so.13" "$CUDART_LINK_DIR/libcudart.so"
export PATH="$ENV_BIN_DIR:$CUDA_HOME/bin:$PATH"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include:${CPLUS_INCLUDE_PATH:-}"
export LIBRARY_PATH="$CUDART_LINK_DIR:$CUDA_HOME/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDART_LINK_DIR:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export MAX_JOBS="${MAX_JOBS:-2}"
export CAUSAL_CONV1D_FORCE_BUILD="${CAUSAL_CONV1D_FORCE_BUILD:-TRUE}"
export MAMBA_FORCE_BUILD="${MAMBA_FORCE_BUILD:-TRUE}"

"$PYTHON_BIN" -m pip install \
  ninja \
  packaging \
  psutil \
  wheel \
  "nvidia-cuda-nvcc==13.0.88" \
  "nvidia-cuda-cccl==13.0.85" \
  "nvidia-cuda-runtime==13.0.96"

"$CUDA_HOME/bin/nvcc" --version

git clone https://github.com/Dao-AILab/causal-conv1d.git "$WORK_DIR/causal-conv1d"
git -C "$WORK_DIR/causal-conv1d" checkout -q e940ead2fd962c56854455017541384909ca669f

git clone https://github.com/state-spaces/mamba.git "$WORK_DIR/mamba"
git -C "$WORK_DIR/mamba" checkout -q a6a1dae6efbf804c9944a0c2282b437deb4886d8

"$PYTHON_BIN" - "$WORK_DIR/causal-conv1d/setup.py" "$WORK_DIR/mamba/setup.py" <<'PY'
from pathlib import Path
import sys

targets = [Path(path) for path in sys.argv[1:]]
replacements = {
    'cc_flag.append("arch=compute_53,code=sm_53")': 'cc_flag.append("arch=compute_120,code=sm_120")',
    'cc_flag.append("arch=compute_62,code=sm_62")': 'cc_flag.append("arch=compute_121,code=sm_121")',
    'cc_flag.append("arch=compute_70,code=sm_70")': 'cc_flag.append("arch=compute_100,code=sm_100")',
    'cc_flag.append("arch=compute_72,code=sm_72")': 'cc_flag.append("arch=compute_103,code=sm_103")',
}

for target in targets:
    text = target.read_text()
    for old, new in replacements.items():
        text = text.replace(old, new)
    target.write_text(text)
PY

"$PYTHON_BIN" - "$WORK_DIR/mamba/csrc/selective_scan/reverse_scan.cuh" <<'PY'
from pathlib import Path
import sys

target = Path(sys.argv[1])
text = target.read_text()
text = text.replace("cub::LaneId()", "(threadIdx.x & (WARP_THREADS - 1))")
text = text.replace("cub::CTA_SYNC();", "__syncthreads();")
target.write_text(text)
PY

"$PYTHON_BIN" -m pip install --no-build-isolation \
  "$WORK_DIR/causal-conv1d" \
  "flash_attn==2.8.0.post2" \
  "$WORK_DIR/mamba"
