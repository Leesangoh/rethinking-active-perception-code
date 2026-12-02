#!/usr/bin/env bash
# Create the training (default) or serving environment with uv and check that the
# GPUs and the local Qwen weights are visible. Requires uv and a CUDA driver.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${ESI_VGAVS_VENV:?Set ESI_VGAVS_VENV to the path of a new virtual environment}"
: "${ESI_VGAVS_MODEL_PATH:?Set ESI_VGAVS_MODEL_PATH to the provisioned Qwen weights}"
if [[ -e "$ESI_VGAVS_VENV" ]]; then
    printf 'Environment already exists; use a new path: %s\n' "$ESI_VGAVS_VENV" >&2
    exit 1
fi
mode=${1:-train}
if [[ "$mode" != train && "$mode" != serve ]]; then
    printf 'Usage: setup_env.sh [train|serve]\n' >&2
    exit 1
fi
uv venv --python 3.11 --seed "$ESI_VGAVS_VENV"
vg_python="$ESI_VGAVS_VENV/bin/python"
if [[ "$mode" == train ]]; then
    uv pip install --python "$vg_python" --torch-backend="${ESI_VGAVS_TORCH_BACKEND:-cu128}" \
        'torch>=2.9.1,<3' 'torchvision>=0.24.1' packaging ninja setuptools wheel
    MAX_JOBS=${MAX_JOBS:-8} uv pip install --python "$vg_python" --no-build-isolation \
        --torch-backend="${ESI_VGAVS_TORCH_BACKEND:-cu128}" -r "$script_dir/requirements.txt"
else
    uv pip install --python "$vg_python" -r "$script_dir/requirements-serve.txt"
fi
uv pip check --python "$vg_python"
"$vg_python" - <<'PY'
import os
import torch
from transformers import AutoConfig, AutoProcessor
assert torch.cuda.is_available(), "CUDA unavailable"
path = os.environ["ESI_VGAVS_MODEL_PATH"]
config = AutoConfig.from_pretrained(path, local_files_only=True)
processor = AutoProcessor.from_pretrained(path, local_files_only=True)
print("Model:", config.model_type, "Processor:", type(processor).__name__)
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
PY
