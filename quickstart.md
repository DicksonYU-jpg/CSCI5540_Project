# 1. Install the system venv package (Ubuntu/Debian)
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
