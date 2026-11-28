# PDF-based joint precision/window selection — 2026-11-29

The optional theoretical selector implements section 1.3, Eq.22 of the supplied
“Prove of Quantization Error in Linear Attention” as a calibrated surrogate.
It retains the empirical selector as the default comparator and the independent
weighted average-bit and uniform-window-16 buffer caps.

## What enters optimization

For each captured exact GDN trajectory, geometric mean log-gates estimate the
head-wise effective decay, broadcast over key channels. The actual residual
quantizer (FP32 SVD compensators, row smoothing, 4/6/8-bit codes) is applied to
exact boundary states; squared reconstruction noise is summed over value channels
and averaged over a shared sample set. Each key channel contributes its own
`sigma_q_squared / (1-rho_eff**(2*p))`; the layer contributions are summed with
unit weights. The denominator uses `expm1` on log-gates for numerical stability.

The anti-swamping condition follows Eq.20's **aggregate layer Frobenius SNR**:
summed window signal energy must exceed the threshold times summed noise energy.
Channel minimum SNR and weak-channel counts are diagnostics, not extra constraints.
Window signal subtracts the full homogeneous GDN transition from the exact final
state, including both gate decay and delta erasure. Directly measured window
signal replaces fitting the unknown accumulation constants c/gamma.

Every candidate retains empirical output-relative-MSE and separate theoretical
metrics. Profiles retain shared channel estimates, sampling/coverage, quantizer
identity and assumptions. Runtime recomputes theoretical scores, SNR masks and
both resource costs; modified scores, thresholds, shapes, quantizer metadata or
resource usage are rejected. Old empirical profiles still load unchanged.

## Verification

**136 tests and 51 subtests passed**, plus compilation and whitespace checks.
New tests check a closed-form scalar GDN forced update, actual quantizer noise
against independent exact-state replay, slow-channel tails, near-one decay,
zero noise and finite JSON serialization, invalid traces, coverage, objective and
metadata tampering, baseline infeasibility, and a weak channel that passes the
correct aggregate-layer SNR test. Tiny-HF CLI calibration emitted all three
precision-budget profiles; separate held-out mechanics diagnosis exercised all
four switch combinations at every cap on 72 random tokens. Tiny random models
are implementation checks, not accuracy evidence.

## Real pinned checkpoint smoke

Qwen/Qwen3.5-0.8B-Base revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`, FP32, rank-two compensators, four CPU
threads, PyTorch 2.15.0 and Transformers 5.24.1. Pinned tinyMMLU dev row 1 has
74 complete tokens. Exact/native top-1 parity was 100%; mean KL was approximately
4.22e-9 (FP32 numerical differences). States were reset for this independent
example. A saved exact trace and shared candidate measurements supplied both
selectors, with bits 4/6/8 and windows 8/16/32. The theoretical selector used
SNR threshold 10. This was an API calibration smoke, not the eight-example CLI
run in quickstart. Saved shared statistics allowed the SNR mask to be refreshed
without rerunning the model, SVD or empirical measurements.

All four allocation modes at all three precision caps passed final profile
validation for both selectors. The theoretical joint allocations were:

- Average 4-bit: all 18 layers use 4 bits.
- Average 6-bit: four layers use 4 bits, ten use 6 bits, four use 8 bits.
- Average 8-bit: all 18 layers use 8 bits.

Each theoretical joint policy selected eight window-8 layers, six window-16
layers and four window-32 layers. Total buffer capacity was 4,737,024 bytes,
exactly equal to uniform window 16. All precision caps were met exactly. These
are genuine offline allocations, fixed during decoding; no diversity was forced.
The empirical selector on the same traces selected a different allocation,
so the new objective is actually used. Its relative-output-MSE and the theoretical
absolute-state-energy score have different units and must not be compared as
numerical improvements over each other.

A real native-plus-selected-8-bit held-out run completed on tinyMMLU test row 7
(68 prompt tokens) without failure/skips; calibration/test exact question overlap
was zero. Both chose A where gold was B (0/1). Prompt KL was approximately
3.79077e-6. The inference job began before the aggregate-SNR correction; its
complete effective allocation and objective sum were subsequently verified to
match the final allocator exactly. SNR filtering only affects offline selection,
and the recurrent inference implementation did not change.

[Compact real calibration and runtime evidence](evidence/qwen35-08b-theory-validation-smoke.json)
records model/data identity, source-PDF hash, both selectors' allocations,
per-layer candidate diagnostics, resource use and held-out results. Full channel
profiles are reproducible calibration outputs rather than repeated large files
in version control.

## Boundaries

The geometric gate estimate is not a uniform contraction certificate. GDN mixes
key channels, deterministic quantization noise may be correlated and biased, and
quantized upstream layers change downstream inputs. The SNR threshold is an
experimental parameter. This implementation does not certify the PDF's bound or
its necessary-and-sufficient feasibility claim. It does not implement an absolute
output-tolerance constraint from Eq.18 or fit c/gamma. No full-benchmark accuracy
improvement, long-context recovery, CUDA speed, GPU memory peak or packed INT4
kernel has been verified. Match compensator count, model, data and candidate grid
when comparing the selectors; use held-out evaluation for quality conclusions.
