# Independent buffer and average-bit budgets — 2026-11-28

Calibration now enforces two independent limits: FP32 update-buffer capacity no
larger than uniform window 16, and residual-code precision averaging at most
4, 6 or 8 bits, weighted by state element counts. One captured calibration corpus
and one shared candidate grid supply all three profiles. Their four ablations
are allocated independently, with a uniform B-bit/window-16 baseline for cap B.

## Automated verification

`TMPDIR=/private/tmp python -m pytest -q`: **127 tests and 51 subtests passed**.
Compilation and whitespace checks passed. New coverage includes exact two-cap DP
against exhaustive enumeration, heterogeneous layer sizes, independent infeasible
caps, bit-unit enforcement despite byte padding, all three baseline budgets,
metadata tampering and baseline mismatch, and loading unchanged schema-1 evidence.
A forward hook verifies that three-budget calibration captures the model only
once (native plus exact adapter), with identical measured candidates in all
profiles. The index is rejected as an inference profile with an actionable error.

An actual random tiny HF hybrid with three linear layers runs all four modes.
A controlled fixture selects bits 8/6/4 and windows 32/8/8: average 6 bits and
exactly uniform-16 buffer capacity. Settings stay fixed across time. Fixture
sensitivities test runtime allocation; they are not benchmark-quality evidence.

## Real Qwen3.5 calibration smoke

Python 3.12.14, PyTorch 2.15.0, Transformers 5.24.1, FP32, four CPU threads.
Pinned tinyMMLU dev item 0 contains 50 complete input tokens. This was one actual
calibration invocation, measuring 4/6/8 bits and windows 8/16 once across all
18 linear layers:

```bash
python scripts/calibrate_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks \
  --examples 1 --offset 0 --max-tokens 64 \
  --candidate-bits 4 6 8 --candidate-windows 8 16 \
  --selection-objective budget --budget-window 16 --budget-scope buffer \
  --precision-budget-bits 4 6 8 --compensators 2 \
  --output output/leapquant/dual-budget-policy.json
```

All twelve allocations (four modes for three caps) passed runtime profile
validation. Each used 4,737,024 buffer bytes, exactly the fixed-16 cap. Total
state elements are 4,718,592. Precision caps are 18,874,368 / 28,311,552 /
37,748,736 bit-units, equivalent to 2.25 / 3.375 / 4.5 MiB of unpadded residual
codes; metadata and buffers are additional. Actual codes remain int8 containers.

- Average 4: all 18 layers use 4-bit/window16 in all modes. Proxy error sum:
  0.0041570790736989785. Since 4 is the minimum candidate precision, mixing is
  impossible under this cap.
- Average 6: fixed and window-only use all 6-bit/window16, proxy error sum
  0.00022074172819736335. Precision-only and joint use one 4-bit layer, sixteen
  6-bit layers and one 8-bit layer, all window16. Their average is exactly 6 and
  proxy sum is 0.0001916291329558543, about 13.19% lower. This is a local layer
  error proxy reduction, not a benchmark accuracy increase.
- Average 8: all 18 layers use 8-bit/window16 in all modes. Proxy error sum:
  0.00001316142167147989. An upper bound does not force artificial diversity.

Complete measured profiles and validated allocations:
[4-bit cap](evidence/qwen35-08b-dual-budget-b4-policy-smoke.json),
[6-bit cap](evidence/qwen35-08b-dual-budget-b6-policy-smoke.json),
[8-bit cap](evidence/qwen35-08b-dual-budget-b8-policy-smoke.json).
These profiles use two compensators; pass `--compensators 2` at evaluation,
with `--bits B --window 16` matching the profile. The example in quickstart
instead calibrates the default compensator count and evaluates that same count.

This short grid selected no window diversity. Larger-window redistribution is
covered by the controlled tiny-model fixture, not inferred from this smoke.
No held-out accuracy comparison of these three new profiles, CUDA timing, GPU
peak memory, or packed INT4 kernel was measured. Prior
[buffer-only validation](VALIDATION_BUFFER_BUDGET.md) remains historical evidence;
its schema-1 profiles deliberately have no precision cap.
