# Qwen3.5-0.8B LeapQuant on tinyBenchmarks

[main.tex](main.tex) contains the complete comparison on tinyMMLU and tinyGSM8k.
The 8-bit window sweep adds 400 evaluations across windows of 32 and 64 tokens.
FP32, BF16, and the 8-, 6-, and 4-bit window-16 rows come from the prior H100
run. The measured [window results](published/comparison.json),
[smoke check](published/smoke.json), and [run status](published/run_status.json)
are preserved with the [window-16 summary](baseline-comparison.json).

All configurations use the same BF16 model weights, 100 five-shot questions per
benchmark, reasoning enabled, and a 16,384-token input-plus-output limit. The
runner uses batch size 16 and Qwen's text-thinking sampler (temperature 1.0,
top-p 0.95, top-k 20, presence penalty 1.5). Throughput is generated tokens
divided by summed per-batch generation time on one GPU, including prefill.
Peak memory is the largest PyTorch CUDA allocated peak across the batches.

The experiments use a Transformers recurrent-state adapter with high-precision
buffered updates and INT8 code containers. The 8-bit sweep uses four low-rank
compensators. The archived 6- and 4-bit runs use six each. The adapter and the
repository's separate reference implementation in [`leapquant/`](../../leapquant/)
serve different evaluation protocols.

## Reproduce the window sweep

Run from this directory on Linux with Python 3.11 and an H100 CUDA environment.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu129 'torch==2.11.0+cu129'
.venv/bin/python -m pip install -r requirements-h100-lock.txt pyarrow
.venv/bin/python prepare_inputs.py
bash preflight-h100.sh
bash launch_windows.sh qwen35-leap8-w32-w64
```

`prepare_inputs.py` stages the pinned model and regenerates the benchmark
questions, checking their hashes against the measured runs. Use `--model-dir`
and `--parquet-dir` to point at existing inputs. The launcher checks both
windows with two questions each before starting the full run on up to eight
idle H100s. It writes checkpoints and the aggregate into `results/` and run
logs into `logs/`. Resume an interrupted run with the same run ID and
configuration.

To reproduce the five original arms, use a separate copy of this directory
with the same prepared inputs and an empty `results/`:

```bash
source environment-h100.sh
export LEAP_RUN_ID=qwen35-leap-w16
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u run_official.py
.venv/bin/python aggregate.py --write
```

Compile the comparison with `pdflatex main.tex`.
