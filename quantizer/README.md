# Quantizer research cores

All runners take `model_path` and `output_dir` and return the output directory.
AWQ and the four new runners quantize `nn.Linear` weights inside `self_attn`, `linear_attn`,
and `mlp`; embeddings, `lm_head`, and biases are preserved. Unsupported architectures
with no eligible layers raise an error. HQQ retains its existing runner behavior.
AWQ retains its scale search and now uses the same signed per-row grid as the
new cores: 4-bit groups have at most 16 levels, including nondivisible row tails.

```python
from quantizer.gptq_core import run_gptq
from quantizer.quarot_core import run_quarot
from quantizer.spinquant_core import run_spinquant
from quantizer.flatquant_core import run_flatquant

run_gptq("./model/Qwen3.5-0.8B-base", "./model/Qwen3.5-0.8B-GPTQ")
run_quarot("./model/Qwen3.5-0.8B-base", "./model/Qwen3.5-0.8B-QuaRot")
run_spinquant("./model/Qwen3.5-0.8B-base", "./model/Qwen3.5-0.8B-SpinQuant")
run_flatquant("./model/Qwen3.5-0.8B-base", "./model/Qwen3.5-0.8B-FlatQuant")
```

Common options are `w_bit=4`, `q_group_size=128`, `calibration_texts=None`,
`max_length=128`, and `max_calibration_tokens=256`. Supply representative
`calibration_texts` for useful experiments; the default three short prompts are
only a smoke-test dataset. Calibration excludes padding tokens, bounds stored
tokens per layer, and removes hooks even if a forward pass fails. Later layers
are calibrated after earlier layers have been quantized. CPU execution uses
float32; CUDA loading uses float16 on the single device `cuda:0`. Numerical
quantization and optimization use float32 before restoring the loaded dtype.
The complete model and quantization workspace must fit in that device's memory.
CPU/disk offloading and meta tensors are rejected before calibration because
offload hooks could discard updated weights. To force CPU on a CUDA machine:

```bash
CUDA_VISIBLE_DEVICES="" python main.py
```

The shared runners save model, tokenizer, and metadata in a sibling temporary
directory, then atomically publish the completed directory. Save failures remove
the staging directory and leave no partial final checkpoint. An existing empty
output directory is usable, but a nonempty output is never overwritten: choose a
new `output_dir`, or move the existing directory aside before retrying.

`main.py` skips AWQ and new-method outputs only when completion metadata and
essential config/tokenizer/weight artifacts exist. Successful older new-method
outputs with valid metadata but no `completed` field are accepted. Nonempty
incomplete outputs produce an actionable error instead of being silently skipped;
their files remain untouched. Legacy AWQ outputs have no metadata and used an
incorrect 4-bit grid, so move them aside and regenerate them. HQQ keeps its legacy
directory-existence skip behavior.

## Implemented numerical behavior

- **GPTQ** (`gptq_core.py`): forms activation second moments, adds diagonal
  damping, and propagates column rounding errors using inverse-Hessian Cholesky
  factors. `block_size=128` approximates the Hessian as independent blocks to
  bound memory; it deliberately drops cross-block covariance. Weight groups
  restart at block boundaries. No activation ordering or integer packing.
- **QuaRot** (`quarot_core.py`): signed normalized Hadamard rotations spread
  weights within input blocks (`block_size=32`, `seed=0`), followed by grouped
  rounding. Non-power-of-two tails use smaller power-of-two blocks. This local
  weight-only proxy does not fuse model-wide residual rotations, rotate the KV
  cache, or quantize activations.
- **SpinQuant** (`spinquant_core.py`): starts from the same signed Hadamard
  blocks, then learns orthogonal rotations using `exp(A-A.T)`, straight-through
  rounding, and calibration output reconstruction loss. Defaults are
  `block_size=32`, `steps=10`, `learning_rate=0.01`, and `seed=0`. This uses a
  layer-local loss rather than the paper's end-to-end language modeling loss and
  Cayley optimization. The best measured candidate includes the initial rotation.
- **FlatQuant** (`flatquant_core.py`): learns invertible Kronecker-factored linear
  preconditioners on input blocks via matrix exponentials and calibration
  reconstruction loss. Defaults are `block_size=16`, `steps=10`, and
  `learning_rate=0.01`. This local weight-only proxy omits activation/KV-cache
  quantization, learned clipping, and the paper's full affine-transform pipeline.
  The best measured candidate includes the identity/round-to-nearest baseline.

For the rotation/affine methods, quantization occurs in the transformed basis,
then the inverse transform restores weights to their original input basis.
This is intentional: outputs remain ordinary Hugging Face checkpoints that can
be loaded without custom modules or runtime activation transforms. In full
precision, applying a transform followed by its inverse preserves the original
linear function; rounding in between introduces the simulated error.

Saved weights remain floats, so these experiments **do not reduce checkpoint
size or demonstrate integer-kernel latency/speedups**. New outputs include
`quantization_simulation.json` recording completion, method, parameters, and affected
layers; this is experiment metadata, not a Hugging Face quantization config.
Upload remains an explicit call to `loader.upload_model` and is never automatic.

The evaluator's existing global unique-value `Weight Check` is only a heuristic.
Per-group scales already yield many distinct floating values; inverse rotations
or affine transforms mix them further. A `Continuous` verdict cannot establish
that these methods were skipped, and a low cardinality is not proof of correct
quantization. Validate the numerical cores and compare model outputs/benchmarks.

## Validation

```bash
python -m pip install pytest
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
```

The tests use synthetic tensors and a tiny randomly initialized local Hugging
Face causal model; no pretrained model download, GPU, or Hub upload is required.
They cover quantization grids/tails, rotation invariance, Hessian dependence,
optimization baselines, calibration cleanup/masking, checkpoint reload, explicit
device placement, offload rejection, transactional save/retry, and pipeline dispatch.
Full-size model accuracy and performance require separate
experiments with representative calibration and benchmark datasets.

## Original methods

- [GPTQ paper implementation](https://github.com/IST-DASLab/gptq)
- [QuaRot paper implementation](https://github.com/spcl/QuaRot)
- [SpinQuant paper implementation](https://github.com/facebookresearch/SpinQuant)
- [FlatQuant paper implementation](https://github.com/ruikangliu/FlatQuant)
