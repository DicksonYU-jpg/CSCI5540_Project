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
python scripts/calibrate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --examples 8 --max-tokens 128 --candidate-bits 4 6 8 --candidate-windows 4 8 16 32 --selection-objective budget --budget-window 16 --budget-scope buffer --precision-budget-bits 4 6 8 --output output/leapquant/mmlu-policy.json
for b in 4 6 8; do
  python scripts/evaluate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --bits "$b" --window 16 --layer-policy "output/leapquant/mmlu-policy-b${b}.json" --examples 8 --max-tokens 512 --output "output/leapquant/mmlu-pilot-b${b}.json"
done
```

For all 100 pinned tinyMMLU questions with the current Qwen3.5-0.8B tokenizer,
raw prompts span 31–986 tokens; three exceed 512. The following cap fits those
complete prompts plus label continuations:

```bash
python scripts/evaluate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --bits 6 --window 16 --layer-policy output/leapquant/mmlu-policy-b6.json --examples 100 --max-tokens 1024 --output output/leapquant/mmlu-full100-b6.json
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
python scripts/diagnose_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --bits 6 --window 16 --layer-policy output/leapquant/mmlu-policy-b6.json --examples 8 --max-tokens 512 --windows 4 8 16 32 --output output/leapquant/mmlu-diagnostics.json
```

Benchmark diagnosis includes the same per-case evaluation and stores isolated
layer probes under `controlled_probes.<item-id>.layers`. `run_leapquant.py` also
defaults to benchmark data, but evaluates only native and the one selected switch
combination. Real calibrate/run/diagnose default to tinyMMLU; `--text` and
`--tokens-file` are **explicit mechanics overrides**, not benchmark accuracy.

## Explicit mechanics-only inputs

```bash
python scripts/calibrate_leapquant.py --tiny --max-tokens 40 --candidate-windows 2 4 8 --compensators 0 --data-seed 1 --selection-objective budget --budget-window 16 --budget-scope buffer --output output/leapquant/tiny-policy.json
python scripts/diagnose_leapquant.py --tiny --max-tokens 40 --windows 2 4 8 --compensators 0 --data-seed 2 --bits 6 --window 16 --layer-policy output/leapquant/tiny-policy.json --output output/leapquant/tiny-heldout.json
```

Tiny uses random weights and separate model/data seeds and cannot establish
quality. Explicit real text can be passed with `--text "..."`; no repeated toy
paragraph is silently substituted. Explicit text/token profiles report weaker
content-separation guarantees and cannot be used for benchmark evaluation without
benchmark calibration provenance. Model Hub revisions are resolved and pinned for
config/weights/tokenizer loading. Local directories use path/config hashes, which
do not verify unchanged weights.

## Independent window and precision budgets (primary method)

Calibration defaults to an average **6-bit precision cap** plus the global
**fixed-16 high-precision update-buffer cap**. Use
`--precision-budget-bits 4 6 8` to measure candidates once and produce three
profiles: `mmlu-policy-b4.json`, `mmlu-policy-b6.json`, `mmlu-policy-b8.json`.
`mmlu-policy.json` is then an index, not a profile accepted by `--layer-policy`.
For a single cap, for example `--precision-budget-bits 6`, the requested output
path is the profile itself. Existing profiles must be regenerated to enforce the
new precision cap; loading an old buffer-only profile does not add that cap.

For each requested average B, both constraints must hold independently:

- Precision: `sum(N_l*b_l) <= B*sum(N_l)`, where
  `N_l = H_l*dk_l*dv_l`. This is weighted by recurrent-state elements, not layer
  count. The cap charges logical residual-code bits; FP32 scales, smoothing and
  SVD compensators are excluded. Padding estimates are reported separately.
- Buffer: `sum(4*H_l*(1+dk_l+dv_l)*p_l)` cannot exceed the same sum with all
  `p_l=16` (batch 1, FP32 update tuples). This is capacity, not end-snapshot
  occupancy. A layer may use window 32 when other layers save enough buffer.

Savings in either resource cannot pay for exceeding the other. With candidate
bits 4/6/8, a 4-bit cap permits only all-4-bit; a 6-bit cap can mix 4/6/8; an
8-bit cap permits all-8-bit. A cap is an upper bound, not a requirement to spend
all capacity. These caps do not equate total state bytes, GPU VRAM or runtime.
Actual code storage still uses int8 containers; packed-byte values are estimates.

For every B, calibration independently solves four allocations over the shared
measurements: fixed B-bit/window-16, layer windows only at B bits, layer bits only
at window 16, and both layer windows and bits. Evaluation still runs native FP32
plus these four variants. Match `--bits B --window 16` to the selected profile;
thus each sweep has its own uniform baseline. To compare the B sweeps, use the
same evaluation examples, model and representation settings.

The exact sparse two-resource Pareto solver minimizes summed independently
measured layer output-relative-MSE. This is optimal only for the measured grid
and additive proxy, not end-to-end accuracy or GPU latency.
`--max-output-relative-mse`/`target_met` remain diagnostics, not extra constraints.
Reference pairs are added to the shared grid when missing; every calibration
example must have more than `2*reference_window` actual tokens. Infeasible
allocations fail without relaxing either cap.

Schema-2 profiles record buffer use in `budget.allocations.<mode>.used_bytes`,
and precision use in `budget.allocations.<mode>.precision`, including
`weighted_average_bits`, `used_bit_units`, `limit_bit_units` and remaining units.
`budget.precision.cap_average_bits` records B. Runtime recomputes costs from
model shapes, validates both caps and selects the mode's whole allocation;
`policy.budget` and evaluation `budget_variants` expose those checks.

Explicit `--no-precision-budget` retains the old buffer-only behavior, where all
layers may select 8-bit for free under the buffer cap. In that legacy mode only,
`--budget-bits` identifies the baseline, and optional `--budget-scope state`
charges the hypothetical packed state+buffer proxy. Unconstrained legacy
`--selection-objective memory`/`error` reject budget flags. All modes exclude
weights, native caches, temporary reconstructions/SVD and GPU allocator peaks.

## PDF-based theoretical selection

The PDF's section 1.3 objective is available as an alternative to the empirical
layer-output error objective. Default `--error-model empirical` preserves the
existing method. Add `--error-model theoretical --theory-min-snr 10` in budget
mode to select using channel-wise estimated steady-state error:
`sum_l sum_j sigma_q_squared[l,j,b] / (1-rho_eff[l,j]**(2*p))`, with layer weights
one. The weighted average-bit and fixed-16 buffer caps remain independent.

Calibration estimates geometric mean decay from captured log-gates and measures
single-shot noise by applying the actual SVD/smoothing quantizer to exact states.
Noise energy is retained per key channel, summed over value coordinates; slow
channels are scored individually before summing. The same exact-state sample
set is used across candidate bits/windows. This is not a replacement of measured
`output_relative_mse`: both empirical measurements and theory diagnostics remain
in the profile, and the selected error model is recorded explicitly.

Anti-swamping uses measured window-update energy divided by single-shot noise
energy, summed across the layer before comparison with `--theory-min-snr`.
Per-channel SNR remains diagnostic; one weak channel alone does not reject a pair. Window updates include
both gate decay and the GDN delta transition. This directly measured condition
replaces fitting the PDF's unknown `c` and `gamma`; the default threshold 10 is
an experimental setting, not a proven constant. An infeasible reference or
allocation fails with diagnostics; budgets and SNR requirements are never relaxed.

The first eight dev questions contain short prompts that exclude window 32.
For the pinned Qwen3.5-0.8B tokenizer, dev rows 33–40 all exceed 64 tokens
(original lengths 94,114,93,196,104,113,202,108). The following calibration uses
that contiguous subset, capped at 128 per example, so windows 8/16/32 have
coverage. Feasibility still depends on measured layer SNR. This is a pilot,
not evidence of representative calibration quality:

```bash
python scripts/calibrate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --examples 8 --offset 33 --max-tokens 128 --candidate-bits 4 6 8 --candidate-windows 8 16 32 --error-model theoretical --theory-min-snr 10 --precision-budget-bits 4 6 8 --budget-window 16 --budget-scope buffer --output output/leapquant/mmlu-theory-policy.json
for b in 4 6 8; do
  python scripts/evaluate_leapquant.py --device cuda --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks --bits "$b" --window 16 --layer-policy "output/leapquant/mmlu-theory-policy-b${b}.json" --examples 100 --max-tokens 1024 --output "output/leapquant/mmlu-theory-test-b${b}.json"
done
```

Use `--precision-budget-bits 4 6 8` for the three-profile sweep when all
reference pairs pass the chosen layer-SNR condition. A rejected baseline stops
the sweep; it does not produce a complete index. Inspect its reported layer SNR
and do not lower the threshold solely to obtain a desired result.

For a fair comparison, repeat calibration with the same model, examples, offset,
token cap, candidate grid and representation, setting `--error-model empirical`,
omitting `--theory-min-snr` and using distinct output paths. Evaluate both on the same test rows.
Do not compare these longer calibration samples against the old first-eight
profiles as if only the objective changed.

The estimator follows the PDF's objective but is **not a certified error bound**:
geometric gate decay is not a uniform contraction certificate, GDN mixes key
channels, deterministic quantization noise may be correlated, and downstream
layers change their inputs under quantization. The code does not assert the
PDF's necessary-and-sufficient feasibility claim, fit its power-law accumulation
parameters, or guarantee better held-out KL/accuracy.

Implementation tests and the real-model smoke are documented in
[theory validation](VALIDATION_THEORY.md); no held-out quality improvement is established.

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
in [dual-budget validation](VALIDATION_DUAL_BUDGET.md); these are implementation checks, not a claim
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

For the native-prefill F/U/J/P/W/E study, use the [one-start experiment runbook](../docs/experiment-runbook.md).
