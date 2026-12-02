# Recurrent-state numerical package

The current research pipeline is [`leapquant.study`](study/): a resumable
Qwen3.5 study of per-layer recurrent-state precision and update windows, with
unchanged BF16 weights and native full-attention KV. See the
[study overview](../README.md), [two-stage operator guide](../docs/groupmate-guide.md), [runbook](../docs/experiment-runbook.md),
[configuration](study/example.toml) and [saved metrics](../docs/metrics.md).

The numerical core, Qwen adapter, calibration, budget, theory, policy, benchmark,
evaluation and experiment modules remain available for retained reference tests.
The shared compression/state adapters also remain at their original paths.
Historical usage is preserved byte for byte in the
[archived overview](../archive/legacy/leapquant/README.md); restore its original
commit to reproduce those workflows.

Retained historical evidence and limitations remain at stable paths:
[core](VALIDATION.md), [theory](VALIDATION_THEORY.md),
[layerwise](VALIDATION_LAYERWISE.md), [buffer budget](VALIDATION_BUFFER_BUDGET.md),
[dual budget](VALIDATION_DUAL_BUDGET.md), and [benchmarks](VALIDATION_BENCHMARK.md).
These are historical numerical checks, not current benchmark results. The
previously tested reference-suite subset reported 30 passes and 8 known baseline
failures; this is not a result for all retained tests. Assertions have not been relaxed. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [evidence](evidence/)
for retained licensing, citations and evidence.
