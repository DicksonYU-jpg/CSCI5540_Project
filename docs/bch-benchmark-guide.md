# Current BCH four-arm benchmark

This panel runs `BCH-Alt-4-16`, `BCH-Alt-4-16-NoTemporal`, `Hadamard-4-16`,
and `Window-INT4-16`, each on the same MGSM English250 and MBPP+378 items.
It is a reconstructed constrained-solver reference with FP32 update buffers and
packed INT4 state, not the author's original implementation or fused optimized
kernels. Quality and speed are not guaranteed. Native `F` and
`LQ4-16-reference` are optional existing comparators, not additional requested runs.
The older [Full/Half allocator guide](groupmate-guide.md) is a different protocol;
do not run its tier commands for this panel.

Use Python 3.12 and the exact dependencies in [pyproject.toml](../pyproject.toml),
including torch 2.11.0 and Transformers 5.6.2, with an already compatible
CUDA/PyTorch installation. Provision local post-trained 9B and 0.8B checkpoints
and tokenizers with resolved revisions; preparation needs both, although this
quality panel collects only 9B. No command below downloads models. Run from the
agreed source checkout with its provisioned `.venv`; offline installation of the
project itself can use the runbook's `uv pip install --python .venv/bin/python
--no-deps --no-build-isolation --offline --editable .` after dependencies exist.
Respect host/site allocations and coordinate with the current two-GPU run.
This share authorizes no additional Oscar jobs.

## Inputs and configuration

The paired input bank and fitted calibration are **not in Git**. Obtain the
authorized bank from its owner, including provenance, tokenizers and calibration
streams. A fit binds model/tokenizer/input identity: inspect it with the exact
configuration below; never reuse a mismatched fit. A newly prepared bank is a
separate experiment until source revisions, memberships, token streams and model
identities have been checked before pooling results.

Choose absolute paths, a future timezone-aware deadline and enough allocated
hours for calibration, canaries and all four arms. The deadline below is an
operator-supplied argument, not a repository default. The worker checks deadline;
it does not provide the old allocator's hours-based admission forecast.
Save this as `make-panel.py` and invoke with your own values:

```python
import argparse, json
from datetime import datetime
from pathlib import Path
from leapquant.study.config import PanelConfig, Model, BCH_ARMS, BCH_SPEC
p = argparse.ArgumentParser()
for key in ('project', 'model9', 'model08', 'revision08', 'inputs', 'output', 'deadline'):
    p.add_argument('--' + key, required=True)
p.add_argument('--hours', type=float, required=True)
a = p.parse_args()
for value in (a.project, a.model9, a.model08, a.inputs, a.output):
    assert Path(value).is_absolute()
assert datetime.fromisoformat(a.deadline).tzinfo is not None
assert datetime.fromisoformat(a.deadline).timestamp() > datetime.now().timestamp()
r = Path(a.output); r.mkdir(parents=True, exist_ok=True)
c = PanelConfig(inputs=a.inputs, run_dir=str(r/'run'), device='cuda:0',
    available_hours=a.hours, deadline=a.deadline,
    models={'9B': Model('Qwen/Qwen3.5-9B', a.model9,
                       'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
            '0.8B': Model('Qwen/Qwen3.5-0.8B', a.model08, a.revision08)},
    arms=list(BCH_ARMS), bch=dict(artifact=str(r/'calibration.pt'), spec=BCH_SPEC))
c.validate()
(r/'calibration.json').write_text(json.dumps(c.serialized(), indent=2))
for arm in BCH_ARMS:
    c.arms = [arm]; c.validate()
    (r/(arm+'.json')).write_text(json.dumps(c.serialized(), indent=2))
```

```bash
.venv/bin/python make-panel.py --project /srv/project --model9 /srv/models/9B \
  --model08 /srv/models/0.8B --revision08 YOUR_RESOLVED_REVISION \
  --inputs /srv/inputs/paired.json --output /srv/results/bch \
  --deadline YOUR_FUTURE_ISO8601_DEADLINE --hours YOUR_ALLOCATED_HOURS
```

These `/srv` paths are examples chosen by the operator. Preserve defaults:
batch 4, cap 16384, thinking enabled, root seed 0, temperature 1, top-p .95,
top-k 20, presence penalty 1.5, and paired per-item seeds. Do not shrink batch
or cap to avoid OOM without scientific approval; stop and resolve capacity.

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

## Inspect, calibrate, canary, then collect sequentially

The commands use actual parser arguments. Set `OUT` to your generated absolute
output directory. Restrict visibility to your explicitly authorized GPU UUID;
`cuda:0` then refers to that visible GPU.

```bash
export OUT=/srv/results/bch
export CUDA_VISIBLE_DEVICES='<your authorized UUID>'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m leapquant.study --help
.venv/bin/python -m leapquant.study prepare --help
.venv/bin/python -m leapquant.study.native_baseline --help
.venv/bin/python -m leapquant.study.bch_calibration --help
.venv/bin/python -m leapquant.study.bch_queue --help
# Only if no matching fit exists; this loads the real local 9B model:
.venv/bin/python -m leapquant.study.bch_calibration calibrate \
  --config "$OUT/calibration.json" --artifact "$OUT/calibration.pt"
.venv/bin/python -m leapquant.study.bch_calibration inspect \
  --config "$OUT/calibration.json" --artifact "$OUT/calibration.pt"
.venv/bin/python -m leapquant.study.bch_calibration canary \
  --config "$OUT/calibration.json" --artifact "$OUT/calibration.pt" --output "$OUT/canary"
```

Stop for independent inspection of calibration identity, readiness and solver
reports, then startup, all four canary outputs, storage/counters, finiteness,
truncation and `completion.json`. Exit success alone is insufficient acceptance.
A failed fit is preserved; do not overwrite it or fabricate acceptance flags.
`plan` requires the completed `calibration.pt` artifact and freezes its bytes.
After successful calibration and independent canary acceptance, run the following
three commands for **one arm at a time**, replacing `ARM` in registry order above:

```bash
ARM=BCH-Alt-4-16
.venv/bin/python -m leapquant.study.native_baseline plan \
  --config "$OUT/$ARM.json" --output "$OUT/$ARM" --shard-count 1
.venv/bin/python -m leapquant.study.native_baseline worker \
  --config "$OUT/$ARM.json" --output "$OUT/$ARM" --shard-count 1 --shard-index 0
.venv/bin/python -m leapquant.study.native_baseline summarize \
  --config "$OUT/$ARM.json" --output "$OUT/$ARM" --shard-count 1
```

Inspect each arm's terminal status and summary: require complete generation
coverage of math 250 and code 378, no reconciliation issues, and inspect failures
and truncations before advancing. A successful summarize command alone does not
establish coverage. Keep failed attempts and raw artifacts; resolve failures
with the owner, without deleting evidence or bypassing gates. Complete both
benchmarks for each arm before starting the next.

MBPP generation is **not grading**: `native_baseline` saves extracted solutions
with `pending_sandbox` and `correct=null`. Never execute generated code on the
host. Use the independently reviewed immutable evaluator image and actual
`Evaluator` request contract described in the [sandbox setup and evaluator
instructions](experiment-runbook.md) and [trusted entrypoint](evaluator/evaluator.py).
The native worker does not automatically score MBPP or merge external grades;
arrange accepted sandbox evaluation and reconciliation separately before
claiming code accuracy. The runbook explains the existing `docs/evaluator/`
image setup, resource restrictions and approval requirements.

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
