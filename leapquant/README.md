# Adaptive LeapQuant reference for Qwen3.5

This experiment asks whether 4-bit recurrent-state errors are better addressed by
less frequent quantization, higher precision, or both. It applies a
LeapQuant-inspired representation to **Qwen3.5 Gated DeltaNet recurrent states**;
weights, convolution states, and full-attention KV caches retain native precision.
It is independent of the existing weight quantizers and KIVI module.

The two main switches select **offline-calibrated values fixed for each layer for
the entire run**. `--dynamic-window` is the legacy CLI name for different window
sizes across layers; it does not change a layer's window during decoding.
`--mixed-precision` selects different fixed layer bit widths. Both require
`--layer-policy`. A profile may legitimately select the same pair in every layer.
Online switching exists only as a separate explicitly named experiment below.

## Calibrate, then evaluate on held-out text

From the repository root, in a fresh Python 3.12 environment:

```bash
pip install -r leapquant/requirements.txt
python scripts/calibrate_leapquant.py --model Qwen/Qwen3.5-0.8B-Base --max-tokens 128 --output output/leapquant/layer-policy.json
```

Create a separate toy held-out input (the calibration default is a different
paragraph). These two toy inputs test mechanics only; use separate representative
real corpora for actual experiments:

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
python scripts/diagnose_leapquant.py --model Qwen/Qwen3.5-0.8B-Base --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --max-tokens 128 --output output/leapquant/heldout.json
```

Use a real calibration corpus via `--text` or `--tokens-file ids.json`; the default
repeated paragraph is only a mechanics example. `--max-tokens` caps input tokens,
it does not generate or pad them. Calibration requires more than twice a
candidate's window length for that candidate to be eligible. The default
128-token cap can cover all default candidates if the supplied text is long enough.
The toy held-out input is sufficiently long for the example but has no benchmark validity.

For a download-free mechanics check with separate input RNG seeds:

```bash
python scripts/calibrate_leapquant.py --tiny --max-tokens 40 --candidate-windows 2 4 8 --compensators 0 --data-seed 1 --output output/leapquant/tiny-policy.json
python scripts/diagnose_leapquant.py --tiny --max-tokens 40 --windows 2 4 8 --compensators 0 --data-seed 2 --layer-policy output/leapquant/tiny-policy.json --output output/leapquant/tiny-heldout.json
```

`--tiny` uses a random three-layer hybrid (two linear, one full attention); it is
not quality evidence. `--seed` initializes model weights, while `--data-seed`
changes only tiny input tokens. Real-model token input comes from the supplied
text/IDs. Hub config, weights and tokenizer use the same resolved revision.
Local model directories are identified by path plus configuration hash; this does
not verify that their weights are unchanged.

To run one ablation at a time, pass the same profile and held-out input to each:

```bash
# fixed global window / fixed global bits
python scripts/run_leapquant.py --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --output output/leapquant/fixed.json
# fixed per-layer windows / fixed global bits
python scripts/run_leapquant.py --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --dynamic-window --output output/leapquant/layer-windows.json
# fixed global window / fixed per-layer bits
python scripts/run_leapquant.py --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --mixed-precision --output output/leapquant/layer-bits.json
# both fixed per-layer settings
python scripts/run_leapquant.py --layer-policy output/leapquant/layer-policy.json --tokens-file output/leapquant/heldout-ids.json --bits 4 --window 16 --dynamic-window --mixed-precision --output output/leapquant/layer-both.json
```

These command examples use the separate toy token file; replace it with your real
held-out data consistently. The JSON records calibration token hash reuse in
`policy.calibration_input_reused`; reuse is explicitly visible rather than silently
recalibrating on evaluation inputs. Each layer's resolved config is saved in
`policy.effective_layers` and `layers.*.effective_config`.

Defaults use FP32 CPU arithmetic and four CPU threads. Use `--device cuda` on a
compatible GPU. `run_leapquant.py` compares native FP32 and the chosen fixed policy
on identical input token IDs, reporting logits KL, top-1 agreement, teacher-forced
NLL, pending updates and state storage. This is not free-generation/task accuracy.
Near-zero FP32 KL can be slightly negative from numerical cancellation.

## Offline selection and independent switches

The calibrator captures exact frozen Q/K/V/decay/beta inputs per layer and sweeps
`--candidate-bits` (default 4/6/8) and `--candidate-windows` (default 4/8/16/32).
Every eligible candidate has two completed boundaries plus a later readout. All
candidates are scored on the **same suffix**, beginning at the largest eligible
window. Error is total squared output deviation divided by reference output
energy, not an average diluted by pre-boundary zero errors.

For each layer, among candidates meeting `--max-output-relative-mse` (default
1e-3), select the smallest modeled steady-window packed-memory cost. This proxy
includes a hypothetically packed residual, FP32 scales/smoothing/compensators and
a full FP32 update buffer. It excludes the initial dense zero state, temporary
reconstructions/SVD workspaces, native caches, weights and allocator overhead.
Actual 4/6-bit containers are still int8; the proxy is neither allocated VRAM nor
hardware latency. If no candidate meets the error target, select minimum measured
error and record `target_met=false`. Ineligible candidates retain their rejection
reason. Full candidate evidence is saved in the profile.

The profile stores schema version, checkpoint identity/revision, model shape and
linear layer IDs, rank, calibration hashes and settings. Evaluation rejects
incompatible profiles, missing linear layers, extra/full-attention IDs, or changed
compensator counts. This is independent per-layer selection, **without a global
memory budget or a claim of optimal end-to-end accuracy/latency**.

With neither switch, `--bits`/`--window` apply globally. `--dynamic-window` takes
only profile windows; `--mixed-precision` takes only profile bits. Both take both.
Those single-switch ablations use the jointly selected profile components; they
are not independently reoptimized and need not meet the calibration threshold.
Frozen-layer calibration excludes interlayer feedback, so even the combined
policy requires held-out full-model evaluation. Mixed precision can select below
the global `--bits` value because its choices come from the explicit candidate set.

## Separate online experiment

Only `--online-window` / `--online-precision` change settings during decoding.
They cannot be combined with `--layer-policy` or the main per-layer switches.

```bash
python scripts/run_leapquant.py --bits 4 --window 16 --online-window --online-precision --output output/leapquant/online.json
```

Online precision picks the lowest candidate at least as high as `--bits` meeting
`--target-relative-mse` on each reconstructed boundary, falling back to 8-bit.
Online windows double below `--min-signal-to-noise` and halve above four times
that threshold, within min/max limits. These historical local heuristics can
shorten windows and worsen fidelity in exchange for smaller buffers. They do not
implement the offline per-layer policy and provide no general accuracy guarantee.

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

Last partial windows remain unquantized; reports list pending updates rather than
claiming an unperformed final boundary improved quality.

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

With `--layer-policy`, it also runs all four **fixed per-layer** ablations end to
end on the same token IDs and reports logits KL. Without a profile it runs the
fixed baseline and explicitly reports omitted layerwise variants. Optional online
flags add a separately labeled online experiment; controlled probes always disable
all layerwise/online controls. Frozen-input layer replay isolates recurrence but excludes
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
in [fixed-policy validation](VALIDATION_LAYERWISE.md); these are implementation checks, not a claim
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
