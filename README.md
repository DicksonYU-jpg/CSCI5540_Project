# CSCI5540_Project
### Implementation of Quantization Methods
- **Core Functionality:** Load a base model checkpoint (FP16), apply the selected quantization algorithm, and upload the quantized model to the Hugging Face Hub.
- **Supported Methods:** AWQ, GPTQ, QuaRot, SpinQuant, and FlatQuant.
- **Deliverable:** A `Quantizer` class initialized with the following parameters: `Quantizer(model_dir, quantization_method)`.

The current implementation exposes `run_awq`, `run_hqq`, `run_gptq`, `run_quarot`,
`run_spinquant`, and `run_flatquant` in `quantizer/*_core.py`; the `Quantizer` class
above remains a planned interface. Each runner accepts `(model_path, output_dir)`.
`python main.py` runs all six methods against `./model/Qwen3.5-0.8B-base`.

These are **floating-point fake-quantization research experiments**, not packed
4-bit checkpoints. The new GPTQ, QuaRot, SpinQuant, and FlatQuant cores are
weight-only, layer-local implementations/proxies, with explicit simplifications
from the original papers. They do not provide the papers' full activation/KV-cache
quantization or accelerated kernels. See [quantizer details](quantizer/README.md)
for algorithms, usage, and validation, and [quickstart](quickstart.md) for setup.

### Benchmark Evaluation Framework
- **Core Functionality:** Load a quantized model checkpoint and a benchmark dataset from the Hugging Face Hub, then evaluate the model's performance using vLLM or an alternative inference framework.
- **Benchmark Categories:** Mathematics, Coding, and General Knowledge (focusing on reasoning-intensive tasks).
- **Deliverable:** An `Benchmark` class initialized with the following parameters: `Benchmark(model_dir, benchmark_dir)`.

### Evaluate the Quantization Metrics
- **Core Functionality:** Compare the model before and after quantization using certain metrics
- **Metric Types:** Compression Rate, Latency/Speed up
- **Deliverable:**  A `Evaluator` class initialized with the following parameters: `Evaluator(original_model_dir, quant_model_dir, metric)`

### Current Responsibilities
- Dickson
- Kelvin
- Justin
- Qing
