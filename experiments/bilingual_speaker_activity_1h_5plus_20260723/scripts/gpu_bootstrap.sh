#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 0 ]]; then
  echo "usage: gpu_bootstrap.sh" >&2
  exit 2
fi
if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "GPU training requires Linux x86_64" >&2
  exit 2
fi

export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi
python - <<'PY'
import sys
import torch
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__.split("+")[0] == "2.8.0", torch.__version__
assert torch.cuda.is_available()
properties = torch.cuda.get_device_properties(0)
assert properties.total_memory >= 45 * 1024**3, properties.total_memory
assert torch.cuda.is_bf16_supported(), properties.name
print(sys.version)
print(torch.__version__)
print(properties.name)
print(properties.total_memory)
PY

python -m pip install --no-cache-dir \
  transformers==4.53.2 \
  huggingface-hub==0.33.4 \
  safetensors==0.5.3 \
  scipy==1.16.0 \
  numpy==2.2.6

python - <<'PY'
from importlib.metadata import version

from huggingface_hub import snapshot_download
from transformers import AutoModel
import torch

expected = {
    "torch": "2.8.0",
    "transformers": "4.53.2",
    "huggingface-hub": "0.33.4",
    "safetensors": "0.5.3",
    "scipy": "1.16.0",
    "numpy": "2.2.6",
}
for distribution, required in expected.items():
    observed = version(distribution)
    assert observed.split("+", maxsplit=1)[0] == required, (
        distribution,
        observed,
    )
model_id = "microsoft/wavlm-base-plus"
revision = "4c66d4806a428f2e922ccfa1a962776e232d487b"
snapshot = snapshot_download(repo_id=model_id, revision=revision)
model = AutoModel.from_pretrained(snapshot, local_files_only=True)
assert model.config.hidden_size == 768
assert model.config.num_hidden_layers == 12
assert tuple(model.config.conv_kernel) == (10, 3, 3, 3, 3, 2, 2)
assert tuple(model.config.conv_stride) == (5, 2, 2, 2, 2, 2, 2)
assert torch.cuda.is_available()
print(snapshot)
print(expected)
PY
