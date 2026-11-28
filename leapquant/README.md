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

## Candidate measurements and legacy modes

The calibrator captures frozen exact layer inputs on independent examples. An
eligible candidate needs two completed boundaries plus a later readout in EVERY
ready example. All candidates use the same examples and same per-example suffix,
beginning at the largest eligible window. Profiles save full candidate errors,
coverage, dataset/shape/rank provenance and the selection objective.

Explicit legacy `memory` chooses the smallest modeled packed state+buffer cost
meeting the local error threshold (else least error); `error` chooses least error
then modeled cost. Neither has a global budget. Memory selection can shorten
windows and worsen quality; error selection can spend more resources. Historical
measurements of these methods are not fixed-16-budget comparisons.

Main switches remain independent: neither chooses the fixed reference mode;
`--dynamic-window` selects the window-only allocation, `--mixed-precision` the
precision-only allocation, and both the joint allocation. These are fixed
per-layer settings throughout decoding, never online changes. For legacy profiles
only, the old component-composition behavior is preserved and explicitly reported
unconstrained. Frozen-layer measurements exclude interlayer/autoregressive
feedback; held-out full-model evaluation is still required.

## Separate online experiment

Only `--online-window` / `--online-precision` change settings during decoding.
They cannot be combined with `--layer-policy` or the main per-layer switches.

```bash
python scripts/run_leapquant.py --text "Explicit mechanics input with enough tokens for multiple windows goes here." --bits 4 --window 16 --online-window --online-precision --output output/leapquant/online.json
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
in [buffer-budget validation](VALIDATION_BUFFER_BUDGET.md); these are implementation checks, not a claim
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
