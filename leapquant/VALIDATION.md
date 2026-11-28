# Validation — 2026-11-28

Historical evidence: these measurements predate the global fixed-16 buffer cap.
They used online or unconstrained offline selection as identified below and must
not be relabeled as budgeted results. New budget profiles/reports carry explicit
`budget` metadata and separately solved per-mode allocations.

This file records the **historical online-controller implementation** before the
fixed-per-layer correction. In the commands/results below, old `dynamic-window`
and `mixed-precision` names meant what are now `--online-window` and
`--online-precision`. The numbers are preserved as historical evidence, **not**
comparisons of the current offline fixed-per-layer policies. Use commit `138277b` to reproduce the historical four-way diagnostic command.
Current online flags run explicitly selected online experiments. See
[fixed-policy validation](VALIDATION_LAYERWISE.md) for the corrected method.

This validates implementation mechanics, not benchmark accuracy recovery.

## Automated checks

Python 3.12.14, PyTorch 2.15.0, Transformers 5.24.1, macOS CPU.

```bash
TMPDIR=/private/tmp python -m pytest -q
python -m compileall -q leapquant scripts/run_leapquant.py scripts/diagnose_leapquant.py
```

Outcome: **79 tests passed, 51 subtests passed**. Thirteen new tests cover the
reference recurrence, compressed-error persistence, independent policies, native
tiny-Qwen parity, restoration after exceptions, frozen-grid controls, and a
single injection followed by exact recurrence across subsequent flush boundaries.
The canonical TMPDIR avoids an existing, unchanged evaluator test's `/var` versus
`/private/var` path comparison on macOS. Without this setting the pre-existing
evaluator test fails; evaluator/config files are identical to the base branch.

The independent native-versus-unquantized-adapter check also used grouped value
heads (2 key heads, 4 value heads): maximum logits difference 1.49e-8 over 20 tokens.
Both CLI scripts also ran successfully on a random tiny hybrid model.

## Real Qwen3.5 smoke

```bash
python scripts/diagnose_leapquant.py \
  --model Qwen/Qwen3.5-0.8B-Base \
  --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 \
  --max-tokens 24 --window 8 --min-window 4 --max-window 16 \
  --windows 4 8 --inject-after 8 --compensators 2 \
  --target-relative-mse 0.0001 \
  --output output/leapquant/real-smoke.json
```

Uses the default repeated paragraph, seed 0, four CPU threads, and FP32 model
arithmetic. All 18 Gated DeltaNet layers produced nonzero immediate single-shot
errors, window-sweep traces and frozen-grid update-retention results. Full attention
remained native. All four combinations completed on identical 24-token inputs.
Unquantized adapter top-1 agreement with native was 100%; its mean KL was -2.14e-8
(numerical cancellation around zero).

Mean logits KL against native FP32:

- Fixed window / fixed 4-bit: 0.0005019634.
- Fixed window / mixed precision: 0.0000374052.
- Dynamic window / fixed 4-bit: 0.0008401439.
- Dynamic window / mixed precision: 0.0000644593.

Mixed precision selected 4 and 6 bits. Dynamic windows shortened from 8 to 4,
increasing boundary count from 54 to 90. Its lower-buffer heuristic **worsened**
logits fidelity on this input; enabling it is not a general accuracy improvement.
Every combination had 100% top-1 agreement here, so this short smoke says nothing
about recovering a long-reasoning benchmark's accuracy drop.

[Machine-readable evidence](evidence/qwen35-08b-smoke.json) includes configs,
token/trace hashes, versions, aggregate logits metrics and per-layer diagnostics.
It is a compact projection of the full diagnostic JSON; rerun the command for
per-token traces. The requested checkpoint revision is pinned explicitly because
this Transformers model config returned a null resolved `_commit_hash`.

No CUDA, throughput, packed-INT4 memory, free-generation, or downstream task-accuracy
claim was validated. Codes remain int8 containers and storage accounting excludes
SVD temporaries, dense reconstructions, model weights and native caches.
