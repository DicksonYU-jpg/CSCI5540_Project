# LeapQuant: Qwen3.5 recurrent-state experiments (start here)

This path runs the new linear-attention state experiment independently of weight
quantization. You do **not** need to run `loader.py`, `main.py`, or install the
root weight-quantizer requirements first. Commands below use Linux/WSL bash and
run from the repository root.

On another computer, get the experiment branch:

```bash
git clone --branch twigs/justin/leapquant-variation https://github.com/DicksonYU-jpg/CSCI5540_Project.git
cd CSCI5540_Project
```

## 1. Install and check the environment

Use Python 3.12 in a separate environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r leapquant/requirements.txt
nvidia-smi
python -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

For an RTX 3060, verify that CUDA reports `True` before using `--device cuda`.
If it reports `False`, install a CUDA-enabled PyTorch build using the
[official installer](https://pytorch.org/get-started/locally/) and check the NVIDIA
driver. For CPU use, omit `nvidia-smi` and replace `--device cuda` with
`--device cpu` below. GPU execution is provided but the recorded validation was
on CPU; RTX 3060 performance and memory requirements have not been measured.

First check the plumbing without downloading a model:

```bash
python scripts/run_leapquant.py --tiny --max-tokens 64 --compensators 0 --output output/leapquant/tiny.json
```

`--tiny` uses random weights and is only an implementation check. The real runs
below download `Qwen/Qwen3.5-0.8B-Base` automatically on first use. They retain
FP32 model arithmetic; 4/6/8 bits refer to recurrent-state residual quantization.

## 2. Calibrate fixed settings per layer

The intended mixed design chooses one window and bit width **per layer offline**;
these remain fixed while tokens are processed. `--dynamic-window` means different
fixed windows across layers. Online changes use separate optional flags.

```bash
python scripts/calibrate_leapquant.py --device cuda --max-tokens 128 --candidate-bits 4 6 8 --candidate-windows 4 8 16 32 --output output/leapquant/layer-policy.json
```

Use `--text "..."` or `--tokens-file calibration-ids.json` to supply representative
calibration text (the default paragraph is only a mechanics demo). Need more than
`2*p` actual tokens for each eligible candidate window `p`; `--max-tokens` is a
cap, not generation or padding. Each layer selects the least modeled packed-memory
candidate meeting its output-error threshold; unmet targets and all candidate
measurements are recorded. This proxy does not guarantee actual VRAM or latency.

## 3. Compare four fixed-policy combinations on held-out data

Create a **different** toy evaluation input with the same tokenizer. This makes
the smoke commands runnable; replace both toy inputs with separate real corpora
for meaningful calibration/evaluation. Keep the evaluation IDs identical across
comparisons:

```bash
python - <<'PYTHON'
import json
from pathlib import Path
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base")
text = "A library keeps books on shelves. Readers find a title, borrow it, and return it later. " * 32
path = Path("output/leapquant/heldout-ids.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(tokenizer.encode(text)))
print(path)
PYTHON
```


```bash
# Fixed global window and bits
python scripts/run_leapquant.py --device cuda --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --max-tokens 128 --output output/leapquant/fixed.json
# Per-layer windows only (constant over time)
python scripts/run_leapquant.py --device cuda --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --max-tokens 128 --dynamic-window --output output/leapquant/layer-windows.json
# Per-layer bits only (constant over time)
python scripts/run_leapquant.py --device cuda --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --max-tokens 128 --mixed-precision --output output/leapquant/layer-bits.json
# Both per-layer settings
python scripts/run_leapquant.py --device cuda --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --max-tokens 128 --dynamic-window --mixed-precision --output output/leapquant/layer-both.json
```

The calibration profile is required for either per-layer flag; it is never learned
silently from evaluation text. `policy.effective_layers` records the resolved
settings; `policy.calibration_input_reused` exposes exact calibration-token reuse.
Profiles must match the checkpoint revision, model/layer shapes and compensator
count. A jointly calibrated profile's single-switch components are not separately
optimized and may perform differently from the combined configuration.

## 4. Diagnose quantization bottlenecks

```bash
python scripts/diagnose_leapquant.py --device cuda --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --windows 4 8 16 32 --max-tokens 128 --output output/leapquant/diagnostics.json
```

This automatically runs all four fixed-policy ablations plus controlled probes:
`layers.*.one_shot` measures single injection and persistence,
`layers.*.repeated` measures repeated/window errors, and
`layers.*.update_retention` probes frozen-grid update distortion.
`variants.*.metrics` contains full-model logits KL, top-1 agreement and NLL.
The local diagnostic probes disable all controllers for a controlled comparison.
Without `--layer-policy`, only the fixed baseline is evaluated and layerwise
variants are explicitly omitted. Input must be long enough for multiple windows
and subsequent readouts; inspect token counts and coverage fields.

To separately experiment with settings changing **during decoding**, use
`--online-window` and/or `--online-precision` without a profile. Those optional
online heuristics are not the fixed per-layer method and may worsen fidelity.

## What this evaluates

These commands evaluate **numerical fidelity**, not tinyMMLU/tinyGSM8k answer
accuracy. Top-1 agreement is agreement with the baseline, not correctness against
gold answers. The existing root `evaluator.py` does not yet support this hybrid
adapter; do not use it to claim LeapQuant task-accuracy results.

This is an unfused PyTorch/SVD reference. At 4/6 bits, codes still occupy int8
containers; `actual_bytes` and hypothetical `logical_packed_bytes` are separate.
Timings do not establish official LeapQuant kernel speedups. Batch size is one,
and inputs are processed one token at a time. See the
[method and supported scope](leapquant/README.md) and
[recorded fixed-policy tests and real-model results](leapquant/VALIDATION_LAYERWISE.md).

# Weight quantization: existing workflow

The remaining steps are for the separate weight-quantizer experiment.

## 1. Install the system venv package (Ubuntu/Debian)
```
sudo apt update && sudo apt install python3-venv -y
```

# 2. Create and activate the virtual environment
```
python3 -m venv qwen-quant-env
source qwen-quant-env/bin/activate
```

# 3. Upgrade packaging tools
```
pip install --upgrade pip setuptools wheel
```

# 4. Install project requirements (excluding evaluation harness for now)
```
pip install -r requirements.txt
```

# 5. Load the base model and create quantization models
```
python loader.py
python main.py
```

`main.py` runs AWQ, HQQ, GPTQ, QuaRot, SpinQuant, and FlatQuant, skipping completed
checkpoints (HQQ retains its directory-existence check). Nonempty incomplete
outputs must be moved aside before retrying; existing files are never overwritten.
AWQ and the new methods load entirely on CPU or a single CUDA GPU; set
`CUDA_VISIBLE_DEVICES=""` to force CPU if the model/workspace will not fit in GPU
memory. CPU/disk offloading is unsupported. To run only one new method, call its
`run_<method>(model_path, output_dir)` function. See
[quantizer details](quantizer/README.md) for options and method limitations.

# 6. Evaluation
### Understanding the "Weight Check" Metric

Our custom quantization pipelines utilize **simulated (fake) quantization**.
Weights are rounded onto low-bit grids and dequantized into floating-point
weights so standard PyTorch and Hugging Face runtimes can execute them. The new
rotation/affine methods also apply the inverse transform before saving. CPU
runners use float32; saved checkpoints are not packed 4-bit artifacts and do not
provide integer-kernel compression or speedups.

The saved floating-point dtype depends on the runner and device, so file size
alone cannot validate the simulated quantization. The evaluation pipeline's
automated **Weight Check** is a heuristic, not proof that an algorithm is correct.

#### How It Works
* **Cardinality Inspection:** The script samples a linear layer (e.g., inside self-attention or MLP blocks) and counts the number of unique floating-point values (`torch.unique`) present in the weight tensor.
* **Continuous vs. Discretized:**
  * **Base Models:** Exhibit high cardinality (typically **4,000+ unique values**), representing continuous high-precision FP16/BF16 distributions.
  * **Quantized Models:** May have fewer unique values, but groupwise scales and
    inverse rotation/affine transforms can yield many unique floating values.
    The evaluator's `Continuous` verdict is therefore not a reliable test for
    these methods; use the numerical tests and benchmark comparisons instead.
```
python evaluator.py
```
