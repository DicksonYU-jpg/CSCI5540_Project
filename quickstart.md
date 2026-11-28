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

## 2. Compare the four independent switch combinations

Start with 64 tokens on the 0.8B model, particularly when VRAM is limited. Each
command also runs a native FP32 baseline on exactly the same input token IDs.
Neither switch is enabled unless its flag is present.

```bash
# Fixed window, fixed 4-bit
python scripts/run_leapquant.py --device cuda --bits 4 --window 16 --max-tokens 64 --output output/leapquant/fixed.json

# Dynamic window only
python scripts/run_leapquant.py --device cuda --bits 4 --window 16 --max-tokens 64 --dynamic-window --output output/leapquant/dynamic-window.json

# Mixed precision only
python scripts/run_leapquant.py --device cuda --bits 4 --window 16 --max-tokens 64 --mixed-precision --output output/leapquant/mixed-precision.json

# Both
python scripts/run_leapquant.py --device cuda --bits 4 --window 16 --max-tokens 64 --dynamic-window --mixed-precision --output output/leapquant/both.json
```

Mixed precision chooses among 4/6/8 bits using local reconstruction error; see
`layers.*.events` for the bits actually selected. Dynamic windows may grow or
shrink, and may worsen fidelity. Use `--bits 6` or `--bits 8` for other fixed-bit
comparisons. For mixed precision, `--bits` is the minimum permitted precision.

## 3. Diagnose quantization bottlenecks

```bash
python scripts/diagnose_leapquant.py --device cuda --bits 4 --window 16 --windows 4 8 16 32 --max-tokens 128 --output output/leapquant/diagnostics.json
```

This runs all four switch combinations automatically, plus controlled per-layer
probes. Read these JSON fields:

- `layers.*.one_shot`: immediate distortion from one quantization and how it
  propagates without further quantization.
- `layers.*.repeated`: state/output error traces for each window size; compare
  these with the one-shot probe to investigate accumulation.
- `layers.*.update_retention`: distortion of small updates using a frozen grid.
- `variants.*.metrics`: logits KL (lower is closer to native), top-1 agreement
  with native (higher is closer), and teacher-forced NLL.
- `variants.*.layers.*.events`: actual bit/window decisions and boundary errors.

The default input is a repeated example paragraph. To study real text, pass
`--text "..."` or `--tokens-file ids.json`; the latter is a JSON array of token
IDs. `--max-tokens` is a cap, not a request to generate or pad tokens. Use enough
actual input tokens for multiple completed windows and later readouts, and check
the reported token count and boundary coverage. Increase to 256 tokens after
the initial run fits. For reproducibility, pass the same `--revision <commit>`
and input to every comparison; the validated model revision is
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.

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
[recorded tests and real-model smoke results](leapquant/VALIDATION.md).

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
