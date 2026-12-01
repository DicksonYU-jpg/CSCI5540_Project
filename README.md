# CSCI5540_Project

For the one-start recurrent-state experiment suite, follow the [setup and outcome table](docs/experiment-runbook.md), then run `.venv/bin/csci5540-study run --config study.toml` from a provisioned clean checkout. The same command resumes; CPU fixtures do not validate Docker or GPU production.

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

### Independent KV cache quantization

`kv_cache/` provides a packed 2/4-bit KIVI runtime cache, independent of weight
quantization. Use it with an existing weight checkpoint to compose AWQ + KIVI or
GPTQ + KIVI; the same boundary supports a future SmoothQuant runner. Qwen3.5
hybrid linear-attention states remain native; only full-attention KV is compressed.
See [KV cache usage and limitations](kv_cache/README.md). This is a portable
reference implementation, not fused KIVI CUDA kernels or a speedup claim.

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

### LeapQuant recurrent-state experiment

`leapquant/` provides a Qwen3.5 numerical reference with independently switchable
globally buffer-budgeted, offline-calibrated fixed per-layer window sizes and mixed 4/6/8-bit state precision, plus controlled one-shot
and repeated-quantization diagnostics and separate tinyMMLU/tinyGSM8k benchmark
calibration/evaluation. tinyMMLU reports raw zero-shot label-likelihood accuracy;
tinyGSM8k currently reports prompt fidelity only. It leaves weights and full-attention KV
unchanged. See [usage, measurement and limitations](leapquant/README.md).

The [Qwen3.5-0.8B tinyBenchmarks experiment](benchmark_artifacts/qwen35_leapquant_tinybench/)
reports generated-answer accuracy, throughput, and peak memory for the H100
LeapQuant window sweep and its baselines.

The resumable Qwen3.5 recurrent-state study has a separate [one-start runbook](docs/experiment-runbook.md).
