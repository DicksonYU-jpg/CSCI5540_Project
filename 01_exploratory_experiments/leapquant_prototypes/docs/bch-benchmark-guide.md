# Run MGSM, MBPP and MBPP+ on Qwen3.5-9B

Each method gets the same 250 MGSM English questions and 378 sanitized coding
tasks, with the same seed per item. One sandbox evaluation per program gives
two scores: base tests (MBPP) and base **and** additional tests (MBPP+).
There are 628 generations per method, not two separate coding runs.

| Study | Methods (use these exact `ARM` values) | Generations excluding canaries |
|---|---|---:|
| Completed comparison | `F` (Native BF16), `LQ4-16-reference`, `BCH-Alt-4-16` | 1,884 |
| Optional ablation plan | `BCH-Alt-4-16`, `BCH-Alt-4-16-NoTemporal`, `Hadamard-4-16`, `Window-INT4-16` | 2,512 planned |

To reproduce the comparison, run only the first row. The second row shares the
BCH-Alt arm and is not a claim that all ablations were completed. LeapQuant
is a local reference, not the official optimized implementation. BCH-Alt uses
a reconstructed constrained solver, FP32 update buffers and packed INT4 state.

## Set up the study environment

Start at the repository root in a fresh shell. **Stay in the study directory**
for the rest of this guide. It has its own Python package and environment;
`03_final_report` and the older Full/Half study are different experiments.

```bash
cd 01_exploratory_experiments/leapquant_prototypes
# First-time setup with network access; use your site's CUDA-compatible PyTorch source.
python3.12 -m venv .venv
.venv/bin/python -m pip install -e . pytest
.venv/bin/python -m pip check
```

If the study environment is already provisioned, skip installation. Check the
[calibration CLI](../leapquant/study/bch_calibration.py) and the
[collection CLI](../leapquant/study/native_baseline.py) before allocating a GPU:

```bash
.venv/bin/python -m leapquant.study.bch_calibration --help
.venv/bin/python -m leapquant.study.native_baseline --help
.venv/bin/python -m pytest -q -rs tests/test_bch_core.py tests/test_study_bch.py \
  tests/test_study_benchmark_panel.py tests/test_study_mbpp_inputs.py \
  tests/test_study_native_baseline.py tests/test_study_tokenizer_inputs.py
```

These offline checks need no model weights or paired data. Tests for the full
MBPP+ fixture and pinned tokenizers skip if their local fixtures are missing.
They do not test GPU inference or sandbox readiness.

## Prerequisites for collection

Use Python 3.12 and the exact dependencies in [pyproject.toml](../pyproject.toml),
including torch 2.11.0 and Transformers 5.6.2, with an already compatible
CUDA/PyTorch installation. Provision local post-trained 9B and 0.8B checkpoints
and tokenizers with resolved revisions; preparation needs both, although this
quality panel collects only 9B. Use the 9B revision in the example below and
the 0.8B revision recorded in the input bank. Collection uses local files only.
Run within your assigned GPU allocation. Keep models, inputs and outputs outside Git.

## Inputs and configuration

The paired input bank and fitted calibration are **not in Git**. Obtain the
authorized bank from its owner, including provenance, tokenizers and calibration
streams. A fit binds model/tokenizer/input identity: inspect it with the exact
configuration below; never reuse a mismatched fit. A newly prepared bank is a
separate experiment until source revisions, memberships, token streams and model
identities have been checked before pooling results.

Choose absolute paths, a future timezone-aware deadline and enough allocated
hours for calibration, canaries and the selected methods. The deadline below is an
operator-supplied argument, not a repository default. The worker checks deadline;
it does not provide the old allocator's hours-based admission forecast.
From the study directory, save the following as `make-panel.py` outside the
checkout (example: `/srv/tools/make-panel.py`). It writes one calibration config
and six single-method configs (including the optional variants)
using [PanelConfig](../leapquant/study/config.py); it does not load a model or
verify the files. Choose a new output directory to avoid replacing prior configs.

```python
import argparse, json
from datetime import datetime
from pathlib import Path
from leapquant.study.config import PanelConfig, Model, BCH_ARMS, BCH_SPEC
p = argparse.ArgumentParser()
for key in ('model9', 'model08', 'revision08', 'inputs', 'output', 'deadline'):
    p.add_argument('--' + key, required=True)
p.add_argument('--hours', type=float, required=True)
a = p.parse_args()
for value in (a.model9, a.model08, a.inputs, a.output):
    assert Path(value).is_absolute()
assert datetime.fromisoformat(a.deadline).tzinfo is not None
assert datetime.fromisoformat(a.deadline).timestamp() > datetime.now().timestamp()
r = Path(a.output); r.mkdir(parents=True, exist_ok=False)
c = PanelConfig(inputs=a.inputs, run_dir=str(r/'run'), device='cuda:0',
    available_hours=a.hours, deadline=a.deadline,
    models={'9B': Model('Qwen/Qwen3.5-9B', a.model9,
                       'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
            '0.8B': Model('Qwen/Qwen3.5-0.8B', a.model08, a.revision08)},
    arms=list(BCH_ARMS), bch=dict(artifact=str(r/'calibration.pt'), spec=BCH_SPEC))
c.validate()
(r/'calibration.json').write_text(json.dumps(c.serialized(), indent=2))
for arm in (*BCH_ARMS, 'F', 'LQ4-16-reference'):
    if arm not in BCH_ARMS:
        c.bch = None  # Native and LeapQuant do not use the BCH fit.
    c.arms = [arm]; c.validate()
    (r/(arm+'.json')).write_text(json.dumps(c.serialized(), indent=2))
```

```bash
export OUT=/srv/results/bch
.venv/bin/python /srv/tools/make-panel.py --model9 /srv/models/9B \
  --model08 /srv/models/0.8B --revision08 YOUR_RESOLVED_REVISION \
  --inputs /srv/inputs/paired.json --output "$OUT" \
  --deadline YOUR_FUTURE_ISO8601_DEADLINE --hours YOUR_ALLOCATED_HOURS
```

These `/srv` paths are examples chosen by the operator. Preserve defaults:
batch 4, cap 16384, thinking enabled, root seed 0, temperature 1, top-p .95,
top-k 20, presence penalty 1.5, and paired per-item seeds. Do not shrink batch
or cap to avoid OOM without scientific approval; stop and resolve capacity.

### If you do not have the paired input file

**Stop before calibration.** Request the paired JSON and tokenizer revisions
from the experiment owner. If you need to prepare a separate bank, see the
[input validator and source definitions](../leapquant/study/tasks.py).
If public input acquisition is separately authorized, the existing preparation
entry point is `.venv/bin/python -m leapquant.study prepare --config
/absolute/path/legacy-preparation.json`, with ordinary `Config`, `prepare=true`,
both local models and the approved sandbox. This performs the older study's
entire preparation stage, not just a dataset download. See the [runbook](experiment-runbook.md)
for its budget and security gates. It prepares MATH-500, not MGSM. There is no
MGSM preparation CLI in this checkout. For input-only preparation the existing
Python API is `tasks.prepare(config, tokenizers)`; explicitly provision local
`AutoTokenizer.from_pretrained(spec.path, local_files_only=True)` for each model
and use ordinary `Config(prepare=True, ...)`. It acquires public datasets and
writes a validated legacy bank. An authorized preparer must separately obtain
the pinned `tasks.MGSM_SOURCE['url']` TSV, replace only the math bank with rows
`MGSM/en/{i:03}` containing `problem`, `answer`, `source_id=str(i)` for all 250
published rows, and record `sources.mgsm=MGSM_SOURCE`,
`sources.revisions['google-research/url-nlp']=MGSM_REVISION`, and
`sources.releases.math='google-research/url-nlp:mgsm:en'`. Run
`tasks.validate_inputs(bank, benchmark='mgsm_en')` before writing a distinct
bank. This is preparation work requiring separate data permissions and identity
review; the offline collection commands below do not perform it. Prefer the
owner's existing authorized paired bank.

## Select a GPU and prepare BCH calibration

The commands use actual parser arguments. Set `OUT` to your generated absolute
output directory. Restrict visibility to your explicitly authorized GPU UUID;
`cuda:0` then refers to that visible GPU.

```bash
export CUDA_VISIBLE_DEVICES='<your authorized UUID>'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For `F` and `LQ4-16-reference`, skip directly to [collection](#collect-one-method-at-a-time).
For BCH-Alt or any ablation, prepare the shared fit once. If you already have
a matching fit at `$OUT/calibration.pt`, skip `calibrate` but still run `inspect`.

```bash
# Only if no matching fit exists; this loads the real local 9B model:
.venv/bin/python -m leapquant.study.bch_calibration calibrate \
  --config "$OUT/calibration.json" --artifact "$OUT/calibration.pt"
.venv/bin/python -m leapquant.study.bch_calibration inspect \
  --config "$OUT/calibration.json" --artifact "$OUT/calibration.pt"
```

Check `ready`, the model and input identity, and solver reports before running the canary:

```bash
.venv/bin/python -m leapquant.study.bch_calibration canary \
  --config "$OUT/calibration.json" --artifact "$OUT/calibration.pt" --output "$OUT/canary"
```

Check startup, all four canary outputs, storage/counters, finiteness,
truncation and `completion.json`. Exit success alone is insufficient acceptance.
A failed fit is preserved; do not overwrite it or fabricate acceptance flags.
For these four configurations, `plan` freezes a copy of `calibration.pt`.
The four short canaries are not full benchmark runs.

## Collect one method at a time

Run `plan`, `worker` and `summarize` for each method in your chosen row.
For the comparison, start with `F`, repeat with `ARM=LQ4-16-reference`, then
complete the BCH calibration and canary checks before using `ARM=BCH-Alt-4-16`.

```bash
ARM=F  # Change this for each method. Each has its own output directory.
.venv/bin/python -m leapquant.study.native_baseline plan \
  --config "$OUT/$ARM.json" --output "$OUT/$ARM" --shard-count 1
```

Expect `planned` to show `math: 250`, `code: 378` and **158 batches** in total.
Check `$OUT/$ARM/plan.json` before starting the GPU worker:

```bash
.venv/bin/python -m leapquant.study.native_baseline worker \
  --config "$OUT/$ARM.json" --output "$OUT/$ARM" --shard-count 1 --shard-index 0
```

## Read the results

```bash
.venv/bin/python -m leapquant.study.native_baseline summarize \
  --config "$OUT/$ARM.json" --output "$OUT/$ARM" --shard-count 1
```

Open `$OUT/$ARM/summary.json`. Before starting the next arm, require
`generation_complete: true`, an empty `reconciliation_issues` list, and
`per_arm[ARM].counts` showing 250 completed math and 378 completed code items.
Inspect truncations, empty answers and failures. MGSM `math.accuracy` divides
`correct` by `n_graded`, not necessarily 250; report both counts and any missing
grades. Preserve `shards/0/` and the frozen inputs. An interrupted or failed
batch needs review, not deletion or an automatic retry.

### Grade MBPP and MBPP+ separately from generation

MBPP generation is **not grading**: `native_baseline` saves extracted solutions
with `pending_sandbox` and `correct=null`. Never execute generated code on the
host. Use the independently reviewed immutable evaluator image and actual
`Evaluator` request contract described in the [sandbox setup and evaluator
instructions](experiment-runbook.md) and [trusted entrypoint](evaluator/evaluator.py).
The native worker does not automatically score MBPP or merge external grades;
arrange accepted sandbox evaluation and reconciliation separately before
claiming code accuracy. The runbook explains the existing `docs/evaluator/`
image setup, resource restrictions and approval requirements.

For the evaluator operator: run `Evaluator.preflight` and known-pass and
known-fail controls first. For each code row in `summary.json`, join its
`generation.id` to `inputs.frozen.json` → `code[id]`. Pass that frozen problem
and the saved `grade.solution` as `problem` and `solution` to `Evaluator.grade`
with a dedicated request path. Keep separate per-arm, per-ID grade records;
check for missing or duplicate IDs against all 378 tasks, and record empty
extractions, timeouts and execution failures explicitly. Do not overwrite the
generation summary: its `evaluation_complete: false` is expected.

For a fully graded method, report MBPP pass@1 as the number of programs passing
`base` divided by 378, and MBPP+ pass@1 as the number passing **both** `base`
and `plus` divided by 378. Use the same saved program for both scores. Report
missing grades separately rather than silently dropping them from the denominator.

## Optional scheduling notes

Two GPUs require coordinated explicit sharding (`--shard-count 2`, indices 0/1,
same arm/output), at most two aggregate workers including existing jobs, and
separate authorized visibility. There is a known nonblocking shared plan-lock
startup race: do not naively launch workers simultaneously. Coordinate startup
through plan initialization before each worker passes its plan phase; a lock
failure needs owner review. Single-GPU sequential collection is the simplest
validated recipe. It is not evidence of real checkpoint/CUDA performance.

`bch_queue` is project-specific, not a generic portable scheduler: its source
hard cutoff is **2026-12-13T11:59+08:00**, even if a portable panel config has a
later deadline. It additionally requires independent source, calibration and
real-canary receipts bound to exact evidence bytes. Do not fabricate receipts,
change flags to bypass gates, or silently inherit that cutoff for a new run.
