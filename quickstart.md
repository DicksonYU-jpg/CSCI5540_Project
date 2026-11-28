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

## Benchmark calibration and evaluation

The archive under `benchmark_artifacts/` contains preparation scripts and logs,
**not the datasets themselves**. It is used only as reference; no archive code is
executed. Download the pinned native parquet sources first (or let the loader
cache them automatically):

```bash
python scripts/prepare_leapquant_benchmarks.py --root output/leapquant/benchmarks
```

Sources are `tinyBenchmarks/tinyMMLU` at
`cd6a8ee9e1e6f3f18f683535f6c096c386a85da3` (285 dev / 100 test) and
`tinyBenchmarks/tinyGSM8k` at `b870449ed96ee3e308748b550908332450ec4098`
(7473 train / 100 test). `--dataset-root` reads these prepared copies and checks
manifest identity, file hashes and counts. Neither old logs nor Qwen3 results
are reused as Qwen3.5 measurements.

For a short first run, calibrate on separate dev examples and evaluate test
examples. These are **pilots**, not full-benchmark accuracy estimates:

```bash
python scripts/calibrate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --examples 8 --max-tokens 128 --candidate-bits 4 6 8 --candidate-windows 4 8 16 32 --selection-objective budget --budget-window 16 --budget-scope buffer --output output/leapquant/mmlu-policy.json
python scripts/evaluate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --layer-policy output/leapquant/mmlu-policy.json --examples 8 --max-tokens 512 --output output/leapquant/mmlu-pilot.json
```

For all 100 pinned tinyMMLU questions with the current Qwen3.5-0.8B tokenizer,
raw prompts span 31–986 tokens; three exceed 512. The following cap fits those
complete prompts plus label continuations:

```bash
python scripts/evaluate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --layer-policy output/leapquant/mmlu-policy.json --examples 100 --max-tokens 1024 --output output/leapquant/mmlu-full100.json
```

Other tokenizers/checkpoints may need different caps; inspect skip counts.
`--offset` selects a reproducible source-row subset for smoke testing. Always
inspect skipped/failed counts. Increasing the cap raises runtime and CPU logits
storage; this reference retains FP32 prompt logits for numerical comparisons
(1024 × 248320 logits alone occupy about 0.95 GiB before metric temporaries).

Each example starts with a **fresh recurrent state and native cache**; examples
are never concatenated. Calibration defaults to dev for MMLU and train for GSM;
evaluation defaults to test. Prompt protocol is **raw zero-shot question, MMLU
choices and `Answer:`**, without the gold answer or the official
`input_formatted` five-shot demonstrations. Scores therefore are not the archived
five-shot protocol's scores. Calibration can explicitly cap each prompt prefix;
original/actual lengths and truncation are recorded. Evaluation never truncates
a question to score it: overlength items are skipped and counted.

Profiles record dataset revision/split, IDs, file/question/prompt/token hashes,
per-item coverage and reset semantics. Evaluation rejects profiles calibrated on
test or exact normalized calibration/test question overlap. Shared first-128-char
prefixes are reported as template-similarity warnings, **not** automatically
rejected: moral-scenario questions can share boilerplate but differ in content.
This is a practical leakage check, not proof of zero semantic overlap.

The evaluation command runs native FP32 plus all four **fixed** profile
ablations: global/global, layer windows only, layer bits only, and both. For
MMLU, it reports actual answer accuracy by scoring leading-space A-D
continuations and selecting maximum summed loglikelihood. Every continuation is
tokenized against the full prompt and its boundary verified. Single-token labels
reuse one prompt forward per variant; multi-token labels use independent reruns
and sum every label-token log probability. No gold label enters a prompt/cache.
For GSM8k this implementation measures **prompt fidelity only**; generation and
numeric-answer grading are not implemented and GSM accuracy is explicitly absent.

Outputs provide:

- `summary.*`: planned/completed/failed/skipped counts, accuracy among scored
  answers and conservative correct/planned, token-weighted prompt KL and NLL.
  Missing/failed answers are not silently removed from the planned denominator.
- `summary.*.state_storage`: mean/min/max end-of-example recurrent state plus
  pending buffer snapshots and native-payload/mean ratios. Actual int8 containers
  and hypothetical packed bytes are separate; these are not GPU peaks, full-model
  memory or throughput measurements.
- `records[].variants.*`: each independent example's metrics, label scores,
  prediction/gold (output only), per-layer settings/events and storage.
- `.items.jsonl` per-example and `.progress.jsonl` per-variant checkpoints, plus
  flushed progress messages. Choose a fresh output path; files are never silently
  overwritten or automatically resumed.

To measure controlled local quantization errors on the same benchmark:

```bash
python scripts/diagnose_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --layer-policy output/leapquant/mmlu-policy.json --examples 8 --max-tokens 512 --windows 4 8 16 32 --output output/leapquant/mmlu-diagnostics.json
```

Benchmark diagnosis includes the same per-case evaluation and stores isolated
layer probes under `controlled_probes.<item-id>.layers`. `run_leapquant.py` also
defaults to benchmark data, but evaluates only native and the one selected switch
combination. Real calibrate/run/diagnose default to tinyMMLU; `--text` and
`--tokens-file` are **explicit mechanics overrides**, not benchmark accuracy.

## Global fixed-16 buffer budget (primary method)

The primary/default `--selection-objective budget --budget-scope buffer` constrains
**total high-precision update-buffer capacity across all linear layers** to the
uniform reference `--budget-window 16`. `--budget-bits` defaults to `--bits` and
identifies the fixed comparison baseline; bit widths are **not charged** to this
buffer-only cap. Precision-only can therefore select 6/8-bit at every layer while
using exactly the fixed-16 buffer. This does not promise equal total state bytes,
GPU VRAM or runtime across variants.

For batch=1, layer l's buffer cost is `4*H_l*(1+dk_l+dv_l)*p_l` bytes. Sum these
costs and require them <= the sum with every `p_l=16`. This is a global weighted
limit, **not** a per-layer `p<=16` clamp. A layer may use 32 if shorter windows in
other layers pay for it. A simple average of p is valid only for equal shapes.

Calibration saves the same candidate measurements, then solves four separate
multiple-choice knapsack allocations with exact sparse Pareto DP:

- Fixed/fixed: reference bits and window in every layer.
- Layer windows only: reference bits, choose each layer's window.
- Layer bits only: reference window, choose each layer's bits.
- Both: choose each layer's bits and window.

Each minimizes the sum of measured layer output-relative-MSE proxies under the
**same** buffer limit. Tie handling is deterministic. It is optimal only for this
measured grid/additive proxy, not benchmark accuracy, latency or GPU peaks.
`--max-output-relative-mse`/`target_met` remain diagnostic in budget mode; the
resource cap is hard, but that error threshold is not another hard constraint.

The reference pair is automatically added to the measured grid if missing. Every
calibration example must have **more than 2*reference_window tokens**; otherwise
calibration fails with instructions rather than inventing reference evidence or
dropping its coverage requirement. Every candidate is measured on identical
per-example coverage. Infeasible allocations fail without relaxing the cap.

Profiles record `budget.reference_*`, `budget.limit_bytes`, and
`budget.allocations.{fixed,window,precision,joint}` with used/remaining bytes,
ratios, both buffer/state costs and error totals. Runtime selects the mode's
**whole allocation**, not independent parts of the joint result. It recomputes
all costs from actual model shapes and rank before inference, rejects modified
or over-budget allocations, and requires global `--bits`/`--window` to match the
profile reference baseline. `policy.budget` and `budget_variants` expose these
preflight checks in evaluation reports.

Optional `--budget-scope state` instead charges the existing **hypothetical
packed steady-window state+buffer** proxy, including metadata/compensators. Until
codes are packed, it is not allocated memory. Both scopes exclude initial dense
zero state, temporary reconstructions/SVD, native caches/weights and allocator/GPU
peaks. Buffer-only is the user's requested/main comparison. `--selection-objective
memory` or `error` remain explicitly **unconstrained legacy** modes and reject
budget flags; old profiles remain labeled unconstrained, never retroactively
claimed to meet the new cap.

## Explicit mechanics-only inputs

```bash
python scripts/calibrate_leapquant.py --tiny --max-tokens 40 --candidate-windows 2 4 8 --compensators 0 --data-seed 1 --selection-objective budget --budget-window 16 --budget-scope buffer --output output/leapquant/tiny-policy.json
python scripts/diagnose_leapquant.py --tiny --max-tokens 40 --windows 2 4 8 --compensators 0 --data-seed 2 --layer-policy output/leapquant/tiny-policy.json --output output/leapquant/tiny-heldout.json
```

Tiny uses random weights and separate model/data seeds and cannot establish
quality. Explicit real text can be passed with `--text "..."`; no repeated toy
paragraph is silently substituted. Explicit text/token profiles report weaker
content-separation guarantees and cannot be used for benchmark evaluation without
benchmark calibration provenance. Model Hub revisions are resolved and pinned for
config/weights/tokenizer loading. Local directories use path/config hashes, which
do not verify unchanged weights.

## What the numbers mean

MMLU accuracy is answer correctness under the **raw zero-shot likelihood** protocol.
Top-1 logit agreement is fidelity to native output, not answer accuracy. GSM8k
reports prompt fidelity only. The root weight `evaluator.py` is unchanged and
still is not the hybrid recurrent adapter's evaluator. This is an unfused numerical
reference: no actual packed INT4, GPU speedup or benchmark recovery is promised.
See [representation/selection details](leapquant/README.md) and
[buffer-budget validation](leapquant/VALIDATION_BUFFER_BUDGET.md).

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
