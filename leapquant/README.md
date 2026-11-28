# Adaptive LeapQuant reference for Qwen3.5

This experiment asks whether 4-bit recurrent-state errors are better addressed by
less frequent quantization, higher precision, or both. It applies a
LeapQuant-inspired representation to **Qwen3.5 Gated DeltaNet recurrent states**;
weights, convolution states, and full-attention KV caches retain native precision.
It is independent of the existing weight quantizers and KIVI module.

Two independent CLI switches allow four ablations: fixed/fixed (neither switch),
adaptive window only (`--dynamic-window`), adaptive precision only
(`--mixed-precision`), and both. Each layer independently chooses its next
window and boundary-state precision. Decisions are deterministic local heuristics,
not a globally budgeted optimizer or a guarantee of benchmark accuracy.

## Run

From the repository root, in a fresh Python 3.12 environment:

```bash
pip install -r leapquant/requirements.txt
python scripts/run_leapquant.py --tiny --max-tokens 64 --compensators 0
python scripts/run_leapquant.py --model Qwen/Qwen3.5-0.8B-Base --bits 4 --window 16 --max-tokens 128
python scripts/run_leapquant.py --model Qwen/Qwen3.5-0.8B-Base --bits 4 --window 16 --dynamic-window --mixed-precision --max-tokens 128 --output output/leapquant/adaptive.json
python scripts/diagnose_leapquant.py --model Qwen/Qwen3.5-0.8B-Base --bits 4 --windows 4 8 16 32 --max-tokens 128 --output output/leapquant/diagnostics.json
```

Defaults use FP32 model arithmetic on CPU with four CPU threads. Use `--device
cuda` on a compatible GPU; this Python/SVD reference is not a fused decode kernel.
The default repeated paragraph is only a mechanics probe, not a benchmark corpus.
Use `--text` for real text or `--tokens-file ids.json` for a fixed JSON array of
vocabulary IDs, and `--revision <commit>` for reproducible checkpoints. `--tiny`
uses a randomly initialized two-layer hybrid model and cannot establish quality.
Downloads occur only when a requested checkpoint is missing from the HF cache.

`run_leapquant.py` evaluates native FP32 and the selected variant on exactly the
same input token IDs, reporting logits KL, top-1 agreement, teacher-forced NLL,
per-layer boundary decisions, pending updates, and state storage. It does not
perform free generation or task-accuracy evaluation. KL/NLL use FP32 logits;
small negative KL from floating-point cancellation can occur near zero.

## Representation and policy

At each boundary, FP32 truncated SVD preserves `--compensators` rank-one terms.
The residual is row-smoothed then symmetrically quantized per value channel.
Within a window the adapter reconstructs the state from this boundary and the
buffered FP32 `(decay, key, correction)` tuples. Corrections are computed from the
**reconstructed approximate state**, so quantization errors propagate; no exact
shadow state silently replaces it. Readout occurs before boundary quantization.
The first window starts from an exact all-zero state.

Unlike upstream LeapQuant's power-iteration/FP16 implementation, this reference
uses exact SVD and FP32 compensators/updates. Codes occupy **int8 tensors at all
bit widths**, using signed symmetric levels (-7..7 at 4-bit). `actual_bytes`
reports these allocated persistent tensors; `logical_packed_bytes` estimates what
packed residual codes would occupy, including metadata and update buffers. There
is no packed INT4 checkpoint, CUDA speedup, or memory-saving claim for the actual
4/6-bit containers. Temporary dense reconstructions/SVD workspaces, weights, native
caches, diagnostic traces, and allocator overhead are outside these state counts.

* Fixed precision always uses `--bits`.
* With mixed precision, the boundary tests 4/6/8-bit candidates **at least as high
  as `--bits`**, selecting the lowest whose reconstruction relative MSE is at most
  `--target-relative-mse` (default 1e-3). If none meets it, 8-bit is retained and
  `target_met=false` is reported. This threshold measures local state error, not
  output sensitivity. There is no hard average-bit or memory budget.
* Fixed windows use `--window` throughout.
* Dynamic windows compare the completed window's update energy with its actual
  quantization-noise energy. Below `--min-signal-to-noise` (default 10) the next
  window doubles; above four times the threshold it halves, bounded by
  `--min-window`/`--max-window`. This can increase or decrease window length and
  uses only the approximate trajectory. High SNR can shorten windows and worsen
  fidelity in exchange for smaller buffers; adaptive does not mean always better. It does not prove temporal noise
  independence, optimize hardware latency, or recover already lost information.

Changing one switch never implicitly enables the other. Last partial windows
remain unquantized; reports list their pending updates rather than claiming an
unperformed final boundary improved quality.

## Diagnose the bottleneck

`diagnose_leapquant.py` first validates the unquantized adapter against native
FP32 logits, then captures normalized/scaled Q/K, V, log decay, and beta from that
adapter. Each layer is replayed with **identical frozen inputs** for:

1. One-shot quantization after `--inject-after` tokens, followed by high-precision
   recurrence without any further quantization. The injection token's state error
   is measured immediately, while its already computed output is unchanged.
   Subsequent output error measures local distortion persistence.
2. Repeated quantization at each `--windows` size. State and output relative-MSE
   traces distinguish boundary jumps from long-lived errors. A sweep with fewer
   than two completed boundaries is marked `sufficient_boundaries=false` and
   cannot establish accumulated error. Need tokens after a boundary to observe
   its readout effect.
3. Update-retention probes. From a fixed nonzero state, compute actual future
   updates and decay-only propagation. Quantize these two states with the **same**
   frozen scales, smoothing, and compensators, then compare the quantized delta
   with the true delta. Unchanged fraction, relative delta error, and retained
   energy are reported. Retained energy can exceed one due to distortion;
   unchanged values may be legitimate zeros. These metrics are evidence, not an
   automatic causal verdict. Windows without enough future tokens are omitted.

It also runs all four controller combinations end to end on the same token IDs
and reports logits KL. Frozen-input layer replay isolates recurrence but excludes
interlayer and autoregressive feedback; full-model teacher forcing includes
interlayer effects but still excludes free-generation divergence. Short traces
cannot explain a benchmark's 10-point drop by themselves. Use diverse long text,
several checkpoints/positions, and downstream benchmarks before claiming recovery.
The JSON includes actual token count, token/trace hashes, seed, versions,
checkpoint revision, settings and boundary history.

## Verified boundaries

`python -m pytest -q tests/test_leapquant.py` checks direct delta recurrence parity
at multiple window sizes, persistence of injected quantization error, storage
accounting, both independent switches, exception cleanup, and native HF logits
parity on a tiny hybrid model. Test and real-checkpoint smoke outcomes are recorded
in [validation evidence](VALIDATION.md); these are implementation checks, not a claim
that 4-bit accuracy is restored.

Only eager, unpadded, batch=1, single-token text inference is supported. The adapter
is instance-local and restores original forwards on exit. Start a new stream with
`adapter.reset()` **and a fresh native cache**. Do not use beam search, cache
reordering, speculative rollback, `.generate()` with multi-token prefill, model
sharding/offload, torch.compile, training, or concurrent calls on one model. The
adapter owns linear recurrent states; native `cache` alone is not a complete
checkpoint and cannot resume them after adapter exit. Native convolution and
full-attention KV caches remain in the HF cache.

Sources: [LeapQuant](https://arxiv.org/abs/2609.38166),
[upstream implementation](https://github.com/leapquant/LeapQuant),
[Qwen3.5 model](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), and
[HF Qwen3.5 implementation](https://github.com/huggingface/transformers/tree/v5.24.1/src/transformers/models/qwen3_5).
