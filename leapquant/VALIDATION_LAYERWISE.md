# Fixed per-layer validation — 2026-11-28

Historical evidence: these measurements predate the global fixed-16 buffer cap.
They used online or unconstrained offline selection as identified below and must
not be relabeled as budgeted results. New budget profiles/reports carry explicit
`budget` metadata and separately solved per-mode allocations.

This is the corrected offline method: every linear-attention layer receives a
fixed `(bits, window)` pair. No choice changes while processing tokens. Historical
online-controller measurements are preserved separately in [VALIDATION.md](VALIDATION.md).

## Automated checks

```bash
TMPDIR=/private/tmp python -m pytest -q
python -m compileall -q leapquant scripts/calibrate_leapquant.py scripts/run_leapquant.py scripts/diagnose_leapquant.py
```

Outcome: **88 tests passed, 51 subtests passed**. Twenty-two LeapQuant tests now
include heterogeneous windows and bits on a real tiny HF hybrid model (two linear
layers plus one full-attention layer), all four independent switch combinations,
constant event settings over time, profile compatibility/serialization, revision,
layer-ID and representation validation, calibration coverage/selection/fallback,
held-out provenance, and safe adapter restoration. The canonical TMPDIR works
around the pre-existing macOS evaluator path test described in the historical log.
Compilation, whitespace checks and documentation links passed.

A download-free calibration/held-out diagnostic also completed all four combinations
with model seed 0, calibration data seed 101 and evaluation data seed 202. The
single-variant run CLI was separately checked for fixed event histories and
`calibration_input_reused=false`.

## Real-checkpoint calibration

```bash
python scripts/calibrate_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --max-tokens 24 --candidate-bits 4 6 --candidate-windows 4 8 \
  --compensators 2 --max-output-relative-mse 0.0001 \
  --output output/leapquant/layer-policy-smoke.json
```

Used the default calibration paragraph, FP32 CPU arithmetic, four threads, seed 0,
Python 3.12.14, PyTorch 2.15.0 and Transformers 5.24.1. All 18 linear layers were
calibrated, with four eligible candidate pairs each (72 measurements). All selected
pairs met the local output-error target on this short calibration input. Different
layers selected 4 or 6 bits; every layer selected window 4 in this candidate grid.
No artificial heterogeneity was imposed. Independent tests verify that different
window sizes across layers also work and stay constant over time.

[Complete smoke profile and candidate evidence](evidence/qwen35-08b-layer-policy-smoke.json).
This profile uses two compensators; it is an implementation smoke, not a recommended
quality configuration, and must not be loaded with the default rank of four.

## Held-out fixed-policy comparison

```bash
python scripts/diagnose_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --layer-policy output/leapquant/layer-policy-smoke.json \
  --text 'Ocean currents redistribute heat across the planet. Winds and temperature differences influence these currents. Scientists use observations and physical models to predict how the ocean changes over time.' \
  --max-tokens 24 --window 8 --windows 4 8 --inject-after 8 \
  --compensators 2 --output output/leapquant/layerwise-heldout-smoke.json
```

The held-out token hash differs from calibration; `calibration_input_reused=false`.
The resolved Hub revision is recorded and checked. All four combinations completed
on the same 24 held-out tokens. Every layer's boundary history matched its fixed
effective configuration, with both online controllers off. The unquantized adapter
had 100% native top-1 agreement and mean KL 1.78e-8.

Measured mean logits KL against native FP32:

- Global window 8, global 4-bit: 0.0005908613.
- Global window 8, per-layer bits: 0.0001553658.
- Per-layer windows, global 4-bit: 0.0007654305.
- Both per-layer settings: 0.0003016315.

Every combination had 100% top-1 agreement on this short input. The jointly selected
profile minimizes a **modeled steady-window packed-memory proxy**, subject to local
calibration error. It does not minimize held-out full-model KL: the selected shorter
windows worsened KL here, while per-layer precision improved it. The single-switch
ablations are not separately optimized. These observations do not establish task
accuracy or long-context quality recovery.

[Compact held-out evidence](evidence/qwen35-08b-layerwise-heldout-smoke.json) preserves
metadata, resolved per-layer configurations, boundary verification and aggregate
metrics. Run the command for full per-token/local-probe traces. No CUDA/3060 speed,
actual packed-INT4 memory saving, free-generation accuracy or benchmark score was
validated. The implementation still uses int8 code containers for all bit widths.
