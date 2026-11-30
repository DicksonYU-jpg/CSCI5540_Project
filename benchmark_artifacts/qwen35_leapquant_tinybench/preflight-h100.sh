#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source environment-h100.sh
python="${LEAP_PYTHON:-$PWD/.venv/bin/python}"
"$python" - <<'PY'
import hashlib
import torch
import run_eval

assert torch.__version__ == '2.11.0+cu129'
info, model_dir, _, eos, data = run_eval.offline_inputs(None)
assert info['model_revision'] == '2fc06364715b967f1860aea9cf38778875588b17'
assert eos == [248044, 248046], eos
with (model_dir / 'model.safetensors-00001-of-00001.safetensors').open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
assert digest == '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696', digest
run_eval.cpu_preflight(info, model_dir, data)
PY
