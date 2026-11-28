# Global fixed-16 update-buffer budget — 2026-11-28

This historical schema-1 buffer-only experiment charges **only FP32 update-buffer capacity**, as requested.
It does not charge precision or total recurrent-state storage. The cap is the sum
of capacities for all linear layers at uniform window 16, batch size one. A layer
can use window 32 when shorter windows elsewhere pay for its weighted capacity.
This is not a measured GPU allocator/peak-memory or runtime bound.

New calibration defaults also constrain precision; see [dual-budget validation](VALIDATION_DUAL_BUDGET.md). The original measurements below are unchanged.

## Automated verification

```bash
TMPDIR=/private/tmp python -m pytest -q
python -m compileall -q leapquant scripts
```

**116 tests passed, 51 subtests passed**. Eighteen budget test instances cover:

- Exact sparse DP against exhaustive enumeration and a greedy counterexample.
- Heterogeneous head dimensions and valid window-32 redistribution.
- Separate fixed/window/precision/joint allocations under the same cap.
- Precision being free under the primary buffer cap, with optional packed-state
  scope tested separately and never confused with the requested default.
- Tampered reference/usage/error/candidate/mode metadata, missing budget fields,
  reference mismatch, invalid parameters and infeasible limits.
- JSON key reordering and deterministic exact-error tie/dominance behavior.
- Reference-pair auto-measurement and mandatory per-example coverage.
- Actual tiny-HF fixed configurations across time under both budget scopes.
- A real random tiny HF hybrid with **three linear layers plus full attention**,
  72 tokens, and windows **32/8/8**, exactly matching uniform-16 total capacity.
  Both window-only and joint modes preserve these assignments across boundaries.
  Candidate sensitivities in this test are controlled fixtures, not measured
  benchmark quality claims.

Compilation, whitespace and local documentation-link checks passed. Earlier
validation files describe historical **unconstrained** selection and retain their
original numbers; they are not relabeled as budget-constrained experiments.

## Real Qwen3.5 benchmark calibration

Python 3.12.14, PyTorch 2.15.0, Transformers 5.24.1, four CPU threads, seed 0,
FP32 arithmetic. Pinned tinyMMLU dev item 0 supplies 50 complete calibration tokens.

```bash
python scripts/calibrate_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks \
  --examples 1 --offset 0 --max-tokens 64 \
  --candidate-bits 4 6 --candidate-windows 8 16 \
  --selection-objective budget --budget-window 16 --budget-bits 4 \
  --budget-scope buffer --no-precision-budget --compensators 2 \
  --output output/leapquant/buffer-budget-policy-smoke.json
```

All 18 linear layers had eligible reference measurements. The reference update
capacity is **4,737,024 bytes (4.517578125 MiB)**. All four allocations passed
recomputed cost/mode checks and used exactly 100% of this cap on this small grid:
fixed/window selected 4-bit/window16; precision/joint selected 6-bit/window16.
No artificial heterogeneity is imposed. This real grid has no window above 16;
the larger-window redistribution guarantee is tested separately with the
32/8/8 actual tiny-model fixture and the heterogeneous exhaustive fixtures.

The optimizer minimizes the sum of per-layer output-relative-MSE values over the
measured grid. Exact DP is optimal for that additive proxy, not benchmark accuracy.
The error threshold and target_met are diagnostic in budget mode; only resource
capacity is a hard constraint. This buffer-only cap deliberately permits higher
precision without a buffer charge. Total state memory or matched bitwidth is not
part of that promise.

[Complete measured profile and four allocations](evidence/qwen35-08b-buffer-budget-policy-smoke.json).
This smoke uses rank two; evaluation must pass the same compensator count.

## Held-out selected-policy inference

```bash
python scripts/run_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks \
  --examples 1 --offset 7 --max-tokens 128 \
  --layer-policy output/leapquant/buffer-budget-policy-smoke.json \
  --window 16 --bits 4 --compensators 2 --dynamic-window --mixed-precision \
  --output output/leapquant/buffer-budget-evaluation-smoke.json
```

Native and the selected joint policy completed on 68 held-out test tokens with no
failure or skipped item. Calibration/test exact-question overlap was zero. Before
inference, all four allocations were validated; the real-model inference smoke
then ran native plus joint only. All joint boundary histories matched their fixed
6-bit/window16 configuration. Mean prompt KL was **0.0000508304** against native.
Both native and joint chose A where gold was B (**0/1**); this is pipeline evidence,
not a full-benchmark score or accuracy-improvement claim. Actual tiny tests, rather
than this single real-model smoke, exercise all four runtime allocation modes.

[Compact runtime evidence](evidence/qwen35-08b-buffer-budget-evaluation-smoke.json)
includes budget usage, model/data provenance, scores, effective allocations and
storage snapshots. Budget usage describes planned/required **capacity**; the
end-of-example pending buffer can contain fewer updates. State-storage snapshots
also include the low-bit state and compensators, so their size is not the
buffer-only cap. No RTX3060/CUDA latency, allocator peak, packed-code implementation,
full-100-question accuracy, or long-reasoning recovery was verified.
