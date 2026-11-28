# Benchmark pipeline validation — 2026-11-28

Historical evidence: these measurements predate the global fixed-16 buffer cap.
They used online or unconstrained offline selection as identified below and must
not be relabeled as budgeted results. New budget profiles/reports carry explicit
`budget` metadata and separately solved per-mode allocations.

The real-data default is now pinned tinyMMLU (dev calibration, test evaluation),
with tinyGSM8k train/test also available for calibration and prompt fidelity.
Repeated toy paragraphs are no longer implicit real-model inputs. This document
records pipeline checks, not a full-benchmark quality result.

## Automated and data checks

**98 tests passed, 51 subtests passed** with `TMPDIR=/private/tmp python -m pytest -q`.
Compilation and whitespace checks passed. Ten benchmark-specific tests cover split
and hash validation, answer-free prompts, overlap/template checks, calibration
prefix metadata, complete evaluation prompt guards, independent per-case reset,
common candidate coverage, memory/error selection, multi-token likelihood sums,
single-token reuse, skip/failure accounting, progress files, continuation caps,
and end-state storage reporting. Existing weight/KIVI evaluation code is unchanged.

The repository archive contains historical code/logs, not prepared datasets. Its
source revisions were reused without executing archive code. Preparation downloaded
and checked all four native parquet files:

- tinyMMLU `cd6a8ee9e1e6f3f18f683535f6c096c386a85da3`: dev 285, test 100.
- tinyGSM8k `b870449ed96ee3e308748b550908332450ec4098`: train 7473, test 100.

Complete normalized questions have zero intersections between these calibration
and test splits. Some MMLU moral-scenario questions share first-128-character
boilerplate; this is reported as template similarity rather than falsely declared
question leakage. Raw zero-shot prompts omit gold labels/reasoning and official
few-shot demonstrations; scores are not comparable to archived five-shot scores.

All 100 raw MMLU prompts were tokenized with the pinned Qwen3.5 tokenizer: 31–986
tokens, with three exceeding 512. A 1024-token cap covers every prompt plus its
single-token label continuation for this tokenizer. Larger caps increase retained
CPU logits memory; this is not a throughput-optimized evaluator.

## Real-model CPU pilot

Python 3.12.14, PyTorch 2.15.0, Transformers 5.24.1, PyArrow 26.0.1, four CPU
threads, FP32 arithmetic, seed 0. Qwen3.5 model revision was
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.

```bash
python scripts/prepare_leapquant_benchmarks.py --root output/leapquant/benchmarks
python scripts/calibrate_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks \
  --examples 1 --offset 0 --max-tokens 64 \
  --candidate-bits 4 6 --candidate-windows 4 8 \
  --selection-objective error --compensators 2 \
  --output output/leapquant/mmlu-smoke-policy.json
python scripts/evaluate_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --benchmark tinyMMLU --dataset-root output/leapquant/benchmarks \
  --examples 1 --offset 7 --max-tokens 128 \
  --layer-policy output/leapquant/mmlu-smoke-policy.json \
  --window 8 --bits 4 --compensators 2 \
  --output output/leapquant/mmlu-smoke-evaluation.json
```

Calibration used dev item 0 (50 complete tokens); evaluation used test item 7
(68 complete tokens). Test row 7 was selected for a short CPU smoke before scores
were inspected, not as a representative sample. Calibration and evaluation had
zero exact-question overlap and no truncation. All 18 linear layers had four
eligible calibration candidates. The error objective selected `(6 bits, window 8)`
in every layer; profiles are not forced to be heterogeneous.

Native plus all four fixed-policy variants completed with **zero failures and
zero skipped items**. Every recorded boundary matched the fixed layer configuration.
Leading-space A/B/C/D continuations were each one token and were scored against
the same complete prompt without inserting the gold label.

Mean prompt KL against native:

- Global window 8 / global 4-bit: 0.0013402763.
- Profile windows / global 4-bit: 0.0013402763.
- Global window 8 / profile bits: 0.0000697403.
- Both profile settings: 0.0000697403.

The window toggle was a no-op here because every selected window equaled the global
baseline of eight. All five configurations selected A; this question's gold was B,
so **all scored 0/1**, including native. This confirms scoring/execution, not quality
recovery or a benchmark accuracy estimate. No full 100-question run was performed.

End-state snapshots had actual state+buffer compression 2.78x for all quantized
variants because 4/6-bit codes still use int8 containers. Hypothetical packed ratios
were 4.26x at 4-bit and 3.37x at 6-bit, including metadata/compensators and pending
updates. These are end snapshots relative to FP32 recurrent-state payload, not GPU
peaks, whole-model compression or measured packed-INT4 implementations.

## Why the previous window selector can hurt fidelity

Applying the old memory objective to the **same saved candidate measurements** would
select window 4 in all layers: fourteen `(4 bits, 4)` and four `(6 bits, 4)` pairs.
The error objective instead selected `(6 bits, 8)` everywhere. This reselection is
an objective comparison, **not another full-model evaluation**. The old selector
minimizes a modeled memory proxy once local error meets a threshold, so it can
prefer frequent quantization and higher global KL. Local frozen-input errors do
not guarantee end-to-end fidelity; single-switch components also are not
independently reoptimized. Error-first selection can cost more resources and does
not establish superiority at a matched compression/latency budget.

[Calibration profile and all candidates](evidence/qwen35-08b-tinymmlu-policy-smoke.json)
and [compact evaluation evidence](evidence/qwen35-08b-tinymmlu-evaluation-smoke.json)
preserve pinned sources, item/token hashes, decisions, scores, counts and storage.
Run the command for full per-token histories. The pilot started before the final
additive metadata-scope fields; its per-item/corpus provenance remains explicit.

GSM preparation and fixture paths were checked; no GSM answer-generation/grading
or real-model GSM quality experiment was performed. No RTX 3060/CUDA performance,
long-reasoning accuracy, full-benchmark score or packed-memory speedup was validated.
Historical toy-input and online-controller results remain separately labeled in
[fixed-policy validation](VALIDATION_LAYERWISE.md) and [online validation](VALIDATION.md).
