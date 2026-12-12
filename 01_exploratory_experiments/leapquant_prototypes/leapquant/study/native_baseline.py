"""Bounded native 9B collection. MBPP extraction never executes candidate code.

Inspection modes import no GPU runtime. There are no automatic retries.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import time
import traceback

from .config import SAMPLING, PanelConfig, load, quality_tasks, panel_tasks, BCH_ARMS, BCH_SPEC
from .store import atomic, read
from .tasks import validate_inputs, prompt, grade_math, extract_code

SCHEMA = 1


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another worker holds this shard/plan lock') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Immutable identity/settings conflict: {path}')
    else:
        atomic(path, value)


def utc(clock=time.time):
    return datetime.fromtimestamp(clock(), timezone.utc).isoformat()


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite runtime output')
    if isinstance(value, dict):
        for part in value.values():
            finite(part)
    elif isinstance(value, (list, tuple)):
        for part in value:
            finite(part)


def reference_description():
    from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
    return dict(label='LQ4-16-reference', bits=4, window=16, rank=6,
                layers='all runtime.signature linear_layers', compressor_format=FORMAT,
                code_container='int8 (4-bit codes; not packed INT4)',
                buffers='FP32 scales, smoothing, compensators and update buffers',
                implementation='existing local numerical reference; not official LeapQuant packed kernels')


def bch_description(arm, settings):
    return dict(label=arm, **settings, implementation='reconstructed constrained-solver FP32-buffer reference')


def policy_for(runtime, arm, config=None):
    if arm == 'F':
        return None
    if arm in BCH_ARMS:
        settings = getattr(config, 'bch', None)
        if settings is None:
            raise ValueError('Missing calibrated BCH settings')
        return dict(bch_arm=arm, **settings)
    if arm != 'LQ4-16-reference':
        raise ValueError('Unknown panel arm')
    return {str(idx): dict(bits=4, window=16) for idx in runtime.signature['linear_layers']}


def validate_reference(generation, req):
    """StateAdapter.stats itself rejects persistent dense state shadows."""
    if req['policy'] is None:
        return
    state = generation['state']
    if 'bch_arm' in req['policy']:
        arm = req['policy']['bch_arm']
        expected = dict(arm=arm, code_bits=4, window=16, compensators=0, state_quantized=True,
                        recurrent_state_dtype='uint8', format=BCH_SPEC['format'])
        layers = state.get('effective_layers', {})
        steps = generation['actual_cached_decode_forwards']
        if (any(state.get(k) != v for k,v in expected.items()) or not layers
                or any(v != dict(bits=4, window=16) for v in layers.values())
                or state.get('linear_layers') != len(layers) or state.get('decode_steps') != steps
                or state.get('quantization_boundaries') != (1+steps//16)*len(layers)):
            raise ValueError('BCH state/counter identity mismatch')
        memory = generation['memory']
        if (sum(memory[k] for k in ('packed_codes','group_scales','transform_vectors','fp32_update_buffers'))
                != memory['recurrent_actual_bytes'] or memory['recurrent_actual_bytes'] != state['recurrent_state_bytes']
                or memory['fp32_update_buffers'] != state['correction_buffer_bytes']):
            raise ValueError('BCH storage accounting mismatch')
        return
    desc = reference_description()
    expected = dict(code_bits=4, window=16, compensators=6, state_quantized=True,
                    recurrent_state_dtype='int8', format=desc['compressor_format'],
                    effective_layers=req['policy'], linear_layers=len(req['policy']))
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError('Selected reference policy/state identity mismatch')
    steps = generation['actual_cached_decode_forwards']
    if (state.get('decode_steps') != steps
            or state.get('quantization_boundaries') != (1 + steps // 16) * len(req['policy'])):
        raise ValueError('Selected reference boundary/update counters mismatch')
    memory = generation['memory']
    if (sum(memory[k] for k in ('int8_containers', 'scales', 'smoothing', 'compensators', 'fp32_update_buffers'))
            != memory['recurrent_actual_bytes'] or memory['fp32_update_buffers'] != state['correction_buffer_bytes']):
        raise ValueError('Selected reference storage accounting mismatch')


def generate_request(runtime, req, cutoff, clock, *, panel=False):
    extra = dict(sampling_settings=req['sampling']) if panel else {}
    return runtime.generate(req['items'], req['policy'], max_tokens=req['max_new_tokens'],
                            cutoff=cutoff, clock=clock, **extra)


def make_plan(config, data, shard_count):
    config.validate()
    if type(shard_count) is not int or not 1 <= shard_count <= 4:
        raise ValueError('shard-count must be 1..4')
    if config.prepare:
        raise ValueError('Use already prepared inputs; preparation is forbidden here')
    if any(not spec.path or not spec.revision for spec in config.models.values()):
        raise ValueError('Both configured model specifications must be pinned')
    panel = isinstance(config, PanelConfig)
    if panel:
        validate_inputs(data, benchmark=config.benchmark)
    else:
        validate_inputs(data)
    for name, spec in config.models.items():
        if data['sources'].get('tokenizers', {}).get(name) != dict(identifier=spec.identifier, revision=spec.revision):
            raise ValueError('Prepared tokenizer/model identity mismatch')
    tasks = (panel_tasks(list(data['math']), list(data['code']), config.arms) if panel else
             [t for t in quality_tasks(list(data['math']), list(data['code']), 'full')
              if t['model'] == '9B' and t['arm'] == 'F'])
    batches = []
    for arm in (config.arms if panel else ['F']):
        arm_index = 0
        for workload in ('math', 'code'):
            subset = [t for t in tasks if t['workload'] == workload and t['arm'] == arm]
            for offset in range(0, len(subset), config.batch_size):
                index = len(batches)
                batch = dict(index=index, shard=arm_index % shard_count, workload=workload,
                             tasks=subset[offset:offset + config.batch_size])
                if panel:
                    batch['arm'] = arm
                batches.append(batch)
                arm_index += 1
    result = dict(schema=SCHEMA, phase='native_generation_with_math_grading_mbpp_pending_sandbox',
                config=config.serialized() if panel else asdict(config), sampling=config.sampling() if panel else dict(SAMPLING), sources=data['sources'],
                inputs_source=str(Path(config.inputs).resolve()), inputs_snapshot='inputs.frozen.json',
                tasks=tasks, batches=batches, shard_count=shard_count,
                planned={w: sum(t['workload'] == w for t in tasks) for w in ('math', 'code')},
                canary=dict(max_new_tokens=512, benchmark=False))
    if panel:
        result.update(panel=config.panel, benchmark=config.benchmark,
                      phase='benchmark_panel_generation_with_math_grading_mbpp_pending_sandbox',
                      reference=reference_description() if 'LQ4-16-reference' in config.arms else None,
                      planned_per_arm={a: {w: sum(t['arm'] == a and t['workload'] == w for t in tasks)
                                           for w in ('math', 'code')} for a in config.arms})
        if config.bch is not None:
            result['bch'] = config.bch
    return result


def plan(config, output, shard_count):
    root = Path(output)
    raw = Path(config.inputs).read_bytes()
    data = json.loads(raw)
    expected = make_plan(config, data, shard_count)
    with lock(root / 'plan.lock'):
        if isinstance(config, PanelConfig) and config.bch is not None:
            # Bind actual artifact bytes on first plan, and every resume. Do not
            # accept a replaced artifact merely because its pathname is stable.
            import shutil
            artifact = Path(config.bch['artifact'])
            frozen_artifact = root / 'calibration.frozen.pt'
            if frozen_artifact.exists():
                with artifact.open('rb') as a, frozen_artifact.open('rb') as b:
                    while True:
                        left, right = a.read(1024*1024), b.read(1024*1024)
                        if left != right:
                            raise ValueError('Calibration artifact bytes changed on resume')
                        if not left: break
            else:
                if (root / 'plan.json').exists():
                    raise ValueError('Missing frozen calibration artifact')
                with artifact.open('rb') as a, frozen_artifact.open('xb') as b:
                    shutil.copyfileobj(a, b); b.flush(); os.fsync(b.fileno())
        snapshot = root / 'inputs.frozen.json'
        if (root / 'plan.json').exists():
            if read(root / 'plan.json') != expected or not snapshot.exists() or snapshot.read_bytes() != raw:
                raise ValueError('Immutable plan or prepared input bytes changed on resume')
        else:
            if snapshot.exists() and snapshot.read_bytes() != raw:
                raise ValueError('Prepared snapshot conflict')
            if not snapshot.exists():
                with snapshot.open('xb') as stream:
                    stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            immutable(root / 'plan.json', expected)
    return expected, data


def request(runtime, batch, data, config=None):
    items = []
    for task in batch['tasks']:
        text = prompt(data[task['workload']][task['id']], task['workload'])
        items.append(dict(task, prompt=text, prompt_ids=runtime.tokens(text)))
    if isinstance(config, PanelConfig):
        result = dict(batch=batch, sampling=config.sampling(), max_new_tokens=config.max_new_tokens,
                      policy=policy_for(runtime, batch['arm'], config), items=items, benchmark=config.benchmark)
        if result['policy'] is not None:
            result['reference'] = (bch_description(batch['arm'], config.bch) if batch['arm'] in BCH_ARMS else reference_description())
        return result
    return dict(batch=batch, sampling=dict(SAMPLING), max_new_tokens=8192, policy=None, items=items)


def validate_generation(generation, req):
    finite(generation)
    if generation.get('sampling') != req['sampling']:
        raise ValueError('Runtime sampling identity mismatch')
    rows = generation['rows']
    if len(rows) != len(req['items']):
        raise ValueError('Generation row count mismatch')
    for row, item in zip(rows, req['items']):
        if any(row.get(key) != value for key, value in item.items()):
            raise ValueError('Generation row identity/input IDs mismatch')
        if row.get('finish_reason') not in ('eos', 'length', 'budget'):
            raise ValueError('Unknown generation finish reason')
        if row.get('generation_status') != ('budget' if row['finish_reason'] == 'budget' else 'ok'):
            raise ValueError('Inconsistent generation status')
        if bool(row['truncated']) != (row['finish_reason'] == 'length'):
            raise ValueError('Inconsistent truncation status')
    if bool(generation['aborted']) != any(r['finish_reason'] == 'budget' for r in rows):
        raise ValueError('Inconsistent batch abort status')
    validate_reference(generation, req)
    return generation


def grades_for(generation, data, clock, cutoff):
    rows = []
    started = time.monotonic()
    for row in generation['rows']:
        identity = {k: row[k] for k in ('model', 'arm', 'workload', 'id', 'seed')}
        if row['generation_status'] != 'ok' or row['finish_reason'] == 'budget':
            result = dict(grading_status='generation_partial', correct=None)
        elif clock() >= cutoff:
            result = dict(grading_status='deadline_ungraded', correct=None)
        elif row['workload'] == 'math':
            result = grade_math(row['text'], data['math'][row['id']]['answer'])
            result['grading_status'] = result.pop('status')
        else:
            result = dict(solution=extract_code(row['text'], data['code'][row['id']]['entry_point']),
                          grading_status='pending_sandbox', correct=None)
        rows.append(dict(identity, **result))
    return dict(rows=rows, evaluation_seconds=time.monotonic() - started)


def canary(runtime, data, directory, cutoff, clock, config=None, arm='F'):
    panel = isinstance(config, PanelConfig)
    if panel:
        directory = directory / 'canaries' / arm
    path = directory / 'canary.json'
    items = []
    for workload in ('math', 'code'):
        dev = next(d for d in data['dev'] if d['workload'] == workload)
        text = prompt(dev, workload)
        items.append(dict(id=dev['id'], workload=workload, seed=0,
                          prompt=text, prompt_ids=runtime.tokens(text)))
    req = dict(items=items, max_new_tokens=512, sampling=dict(SAMPLING), policy=None, benchmark=False)
    if panel:
        req.update(sampling=config.sampling(512), policy=policy_for(runtime, arm, config), arm=arm)
        if req['policy'] is not None:
            req['reference'] = bch_description(arm, config.bch) if arm in BCH_ARMS else reference_description()
    immutable(directory / 'canary-request.json', req)
    if path.exists():
        saved = read(path)
        validate_generation(saved['generation'], req)
        if saved['status'] != 'passed':
            raise RuntimeError('Saved canary failed; no automatic retry')
        return
    start = directory / 'canary-start.json'
    if start.exists():
        raise RuntimeError('Interrupted canary; no automatic retry')
    immutable(start, dict(utc=utc(clock), request=req))
    if clock() >= cutoff:
        raise TimeoutError('Deadline before development canary')
    generated = generate_request(runtime, req, cutoff, clock, panel=panel)
    # Preserve raw output before any parsing/control failures.
    immutable(directory / 'canary-generation.json', generated)
    validate_generation(generated, req)
    if generated['aborted'] or any(r['generation_status'] != 'ok' for r in generated['rows']):
        immutable(path, dict(status='failed', benchmark=False, generation=generated))
        raise RuntimeError('Development canary budget-aborted or failed')
    controls = dict(correct=grade_math(r'\boxed{2}', '2'), wrong=grade_math(r'\boxed{3}', '2'),
                    extracted=extract_code('def native_canary():\n    return 2\n', 'native_canary'))
    if controls['correct']['correct'] is not True or controls['wrong']['correct'] is not False or not controls['extracted']:
        raise RuntimeError('Development grader/extraction controls failed')
    code_row = next(r for r in generated['rows'] if r['workload'] == 'code')
    immutable(path, dict(status='passed', benchmark=False, generation=generated, controls=controls,
                         development_code_extraction=extract_code(code_row['text'], None)))


def worker(config, output, shard_count, shard_index, limit_batches=None, *, runtime_factory=None, clock=time.time):
    if type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError('Invalid shard-index')
    if limit_batches is not None and (type(limit_batches) is not int or limit_batches < 1):
        raise ValueError('limit-batches must be positive')
    frozen, data = plan(config, output, shard_count)
    root = Path(output); directory = root / 'shards' / str(shard_index)
    cutoff = datetime.fromisoformat(config.deadline).timestamp()
    with lock(directory / 'worker.lock'):
        runtime = None
        run_index = 0
        while (directory / f'run-{run_index:04}.json').exists():
            run_index += 1
        run_path = directory / f'run-{run_index:04}.json'
        immutable(run_path, dict(status='started', utc=utc(clock), shard=shard_index, limit_batches=limit_batches))
        state = 'partial'
        try:
            batches = [b for b in frozen['batches'] if b['shard'] == shard_index]
            for batch in batches:
                base = directory / f'batch-{batch["index"]:04}'
                if base.with_suffix('.start.json').exists() and not base.with_suffix('.generation.json').exists():
                    raise RuntimeError('Interrupted batch; explicit owner resolution required, no automatic retry')
                if base.with_suffix('.error.json').exists():
                    raise RuntimeError('Failed batch; no automatic retry')
            if all((directory / f'batch-{b["index"]:04}.generation.json').exists() for b in batches):
                result = summarize(config, output, shard_count, shard_index=shard_index)
                if result['reconciliation_issues']:
                    raise RuntimeError('Saved batch reconciliation failed; no automatic retry')
                if any(read(directory / f'batch-{b["index"]:04}.generation.json')['aborted'] for b in batches):
                    raise RuntimeError('Saved partial batch; no automatic retry')
                # Missing grades can be derived from saved text, without model/tokenizer loading.
                for batch in batches:
                    base = directory / f'batch-{batch["index"]:04}'
                    if not base.with_suffix('.grades.json').exists():
                        immutable(base.with_suffix('.grades.json'), grades_for(read(base.with_suffix('.generation.json')), data, clock, cutoff))
                state = 'generation_complete'
                return summarize(config, output, shard_count)
            if clock() >= cutoff:
                state = 'deadline'
                return summarize(config, output, shard_count)
            if runtime_factory is None:
                from .runtime import Runtime
                runtime_factory = Runtime.load
            load_started = time.monotonic()
            runtime = runtime_factory(config, '9B')
            facts = runtime.facts()
            if isinstance(config, PanelConfig):
                facts = dict(facts, panel=config.panel, selected_arms=config.arms, reference=frozen['reference'])
            immutable(directory / f'load-{run_index:04}.json', dict(seconds=time.monotonic()-load_started, facts=facts))
            immutable(directory / 'facts.json', facts)
            if clock() >= cutoff:
                state = 'deadline'
                return summarize(config, output, shard_count)
            startup = runtime.startup_check(native_only=True)
            immutable(directory / f'startup-{run_index:04}.json', startup)
            if startup.get('status') != 'passed':
                raise RuntimeError('Native startup gate did not pass')
            if clock() >= cutoff:
                state = 'deadline'
                return summarize(config, output, shard_count)
            if isinstance(config, PanelConfig):
                for arm in config.arms:
                    canary(runtime, data, directory, cutoff, clock, config, arm)
            else:
                canary(runtime, data, directory, cutoff, clock)
            executed = 0
            for batch in batches:
                base = directory / f'batch-{batch["index"]:04}'
                req = request(runtime, batch, data, config)
                immutable(base.with_suffix('.request.json'), req)
                generated_path = base.with_suffix('.generation.json')
                if generated_path.exists():
                    generated = validate_generation(read(generated_path), req)
                    if generated['aborted'] or any(r['generation_status'] != 'ok' for r in generated['rows']):
                        raise RuntimeError('Saved partial batch; no automatic retry')
                else:
                    if (limit_batches is not None and executed >= limit_batches) or clock() >= cutoff:
                        break
                    immutable(base.with_suffix('.start.json'), dict(utc=utc(clock), request=req))
                    try:
                        generated = generate_request(runtime, req, cutoff, clock, panel=isinstance(config, PanelConfig))
                        immutable(generated_path, generated)
                        validate_generation(generated, req)
                    except BaseException as exc:
                        immutable(base.with_suffix('.error.json'), dict(error=type(exc).__name__, message=str(exc), utc=utc(clock)))
                        raise
                    executed += 1
                grade_path = base.with_suffix('.grades.json')
                if not grade_path.exists():
                    immutable(grade_path, grades_for(generated, data, clock, cutoff))
                if generated['aborted']:
                    break
            result = summarize(config, output, shard_count, shard_index=shard_index)
            state = 'generation_complete' if result['generation_complete'] else 'partial'
            return summarize(config, output, shard_count)
        except BaseException as exc:
            state = 'failed'
            immutable(directory / f'error-{run_index:04}.json', dict(error=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(), utc=utc(clock)))
            raise
        finally:
            if runtime is not None:
                try:
                    cleanup = runtime.close()
                    immutable(directory / f'cleanup-{run_index:04}.json', dict(result=cleanup))
                except Exception as exc:
                    immutable(directory / f'cleanup-{run_index:04}.json', dict(error=str(exc)))
            atomic(directory / f'run-{run_index:04}-terminal.json', dict(status=state, utc=utc(clock)))
            atomic(directory / 'completion.json', dict(status=state, shard=shard_index,
                   evaluation_phase=('MGSM English graded where available; MBPP pending sandbox' if isinstance(config, PanelConfig) else 'MATH graded where available; MBPP pending sandbox'), utc=utc(clock)))
            # Summary stays usable after errors/cutoff, with no GPU imports.
            atomic(directory / 'summary.json', summarize(config, output, shard_count, shard_index=shard_index))


def shard_status(directory):
    """Distinguish a live owner from an abandoned start using the existing lock."""
    starts = sorted(directory.glob('run-[0-9][0-9][0-9][0-9].json'))
    if not starts:
        return 'unstarted'
    terminal = starts[-1].with_name(starts[-1].stem + '-terminal.json')
    if terminal.exists():
        return read(terminal)['status']
    with (directory / 'worker.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 'in_flight'
        fcntl.flock(stream, fcntl.LOCK_UN)
    return 'interrupted'


def summarize(config, output, shard_count, *, shard_index=None):
    frozen, data = plan(config, output, shard_count)
    root = Path(output); issues = []; seen = set(); rows_out = []
    batches = [b for b in frozen['batches'] if shard_index is None or b['shard'] == shard_index]
    panel = isinstance(config, PanelConfig)
    planned = {w: sum(len(b['tasks']) for b in batches if b['workload'] == w) for w in ('math', 'code')}
    counts = {w: dict(planned=n, completed=0, graded=0, pending=0, failed=0,
                     truncated=0, empty=0, extracted=0, extraction_empty=0, partial=0, started=0, correct=0)
              for w, n in planned.items()}
    if panel:
        counts = {(a, w): dict(counts[w], planned=sum(len(b['tasks']) for b in batches if b['arm'] == a and b['workload'] == w))
                  for a in config.arms for w in ('math', 'code')}
    totals = dict(generated_tokens=0, generation_seconds=0., decode_seconds=0., padded_decode_token_work=0,
                  prefill_seconds=0., evaluation_seconds=0.)
    peaks = {}; expected_files = set()
    worker_states = {str(i): shard_status(root / 'shards' / str(i)) for i in range(shard_count)
                     if shard_index is None or i == shard_index} if panel else {}
    if panel:
        for c in counts.values():
            c['in_flight'] = 0
    for shard in range(shard_count):
        if shard_index is not None and shard != shard_index:
            continue
        facts_path = root / 'shards' / str(shard) / 'facts.json'
        if facts_path.exists():
            checkpoint = read(facts_path).get('checkpoint', {})
            spec = frozen['config']['models']['9B']
            if any(checkpoint.get(k) != spec[k] for k in ('identifier', 'revision')):
                issues.append(dict(shard=shard, error='Runtime checkpoint identity mismatch'))
    for batch in batches:
        base = root / 'shards' / str(batch['shard']) / f'batch-{batch["index"]:04}'
        expected_files.update(base.with_suffix(f'.{kind}.json')
                              for kind in ('generation', 'request', 'start', 'grades', 'error'))
        c = counts[(batch['arm'], batch['workload']) if panel else batch['workload']]
        started = base.with_suffix('.start.json').exists()
        if started:
            c['started'] += len(batch['tasks'])
        path = base.with_suffix('.generation.json')
        if not path.exists():
            if started or base.with_suffix('.error.json').exists():
                active = panel and worker_states[str(batch['shard'])] == 'in_flight' and not base.with_suffix('.error.json').exists()
                c['in_flight' if active else 'failed'] += len(batch['tasks'])
                issues.append(dict(batch=batch['index'], error='In-flight attempt' if active else 'Started/failed attempt without generation terminal; no retry'))
            if base.with_suffix('.grades.json').exists():
                issues.append(dict(batch=batch['index'], error='Grades without saved generation'))
            continue
        try:
            req = read(base.with_suffix('.request.json'))
            if panel:
                facts = read(base.parent / 'facts.json')
                layers = facts['signature']['linear_layers']
                expected_policy = (dict(bch_arm=batch['arm'], **config.bch) if batch['arm'] in BCH_ARMS else
                                   None if batch['arm'] == 'F' else {str(i): dict(bits=4, window=16) for i in layers})
                expected_reference = (bch_description(batch['arm'], config.bch) if batch['arm'] in BCH_ARMS else frozen['reference'])
                if (req.get('benchmark') != config.benchmark or req['policy'] != expected_policy
                        or (expected_policy is not None and req.get('reference') != expected_reference)):
                    raise ValueError('Request selected policy identity mismatch')
            else:
                expected_policy = None
            if (req['batch'] != batch or req['sampling'] != frozen['sampling']
                    or req['max_new_tokens'] != frozen['sampling']['max_new_tokens'] or req['policy'] != expected_policy):
                raise ValueError('Request/plan identity mismatch')
            if len(req['items']) != len(batch['tasks']) or any(any(item.get(k) != v for k, v in task.items()) for item, task in zip(req['items'], batch['tasks'])):
                raise ValueError('Request task identity mismatch')
            if not started or read(base.with_suffix('.start.json')).get('request') != req:
                raise ValueError('Missing or mismatched durable start request')
            if any(item['prompt'] != prompt(data[item['workload']][item['id']], item['workload']) for item in req['items']):
                raise ValueError('Request prompt differs from frozen prepared inputs')
            generated = validate_generation(read(path), req)
            if panel and batch['arm'] in BCH_ARMS:
                if generated['state']['effective_layers'] != {str(i): dict(bits=4,window=16) for i in layers}:
                    raise ValueError('BCH state layer coverage differs from runtime facts')
            grade_path = base.with_suffix('.grades.json')
            grades = read(grade_path) if grade_path.exists() else dict(rows=[])
            grade_map = {(g['workload'], g['id']): g for g in grades['rows']}
            if len(grade_map) != len(grades['rows']) or any(k not in {(t['workload'], t['id']) for t in batch['tasks']} for k in grade_map):
                raise ValueError('Duplicate/unexpected grade IDs')
            for task in batch['tasks']:
                grade = grade_map.get((task['workload'], task['id']))
                if grade and any(grade.get(k) != v for k, v in task.items()):
                    raise ValueError('Grade identity mismatch')
                if grade and task['workload'] == 'code' and (grade.get('correct') is not None or grade.get('grading_status') not in ('pending_sandbox', 'generation_partial', 'deadline_ungraded')):
                    raise ValueError('MBPP grading must remain pending sandbox')
            if base.with_suffix('.error.json').exists():
                issues.append(dict(batch=batch['index'], error='Saved batch error requires owner review'))
            for row, task in zip(generated['rows'], batch['tasks']):
                key = (row['workload'], row['id'])
                seen_key = (row['arm'], *key) if panel else key
                if seen_key in seen:
                    raise ValueError('Duplicate generated ID')
                seen.add(seen_key)
                grade = grade_map.get(key)
                ok = row['generation_status'] == 'ok' and row['finish_reason'] != 'budget'
                c['completed' if ok else 'partial'] += 1
                c['truncated'] += bool(row['truncated'])
                c['empty'] += not bool(row['text'].strip())
                if grade and type(grade['correct']) is bool:
                    c['graded'] += 1; c['correct'] += grade['correct']
                else:
                    c['pending'] += 1
                if grade and 'solution' in grade:
                    c['extracted'] += bool(grade['solution'])
                    c['extraction_empty'] += not bool(grade['solution'])
                rows_out.append(dict(generation=row, grade=grade, batch=batch['index'], shard=batch['shard']))
            for key in totals:
                totals[key] += grades.get(key, 0) if key == 'evaluation_seconds' else generated.get(key, 0)
            for key, value in generated.get('memory', {}).items():
                if value is not None and key.startswith('peak_'):
                    peaks[key] = max(peaks.get(key, 0), value)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            c['failed'] += len(batch['tasks'])
            issues.append(dict(batch=batch['index'], error=str(exc)))
    for path in root.glob('shards/*/batch-*.json'):
        if shard_index is not None and path.parent.name != str(shard_index):
            continue
        if path not in expected_files:
            issues.append(dict(path=str(path), error='Unexpected batch/IDs'))
    for c in counts.values():
        c['unstarted'] = c['planned'] - c['started']
    if panel:
        per_arm = {}
        for arm in config.arms:
            arm_counts = {w: counts[arm, w] for w in ('math', 'code')}
            m = arm_counts['math']
            per_arm[arm] = dict(counts=arm_counts, benchmark=config.benchmark,
                math=dict(benchmark=config.benchmark, correct=m['correct'], n_graded=m['graded'], planned=m['planned'],
                          denominator=f"successfully graded MGSM English generations only; planned={m['planned']}",
                          accuracy=m['correct']/m['graded'] if m['graded'] else None),
                mbpp=dict(benchmark='sanitized_mbpp_plus', pass_at_1=None, grading_status='pending_sandbox', planned=arm_counts['code']['planned']))
        return dict(schema=SCHEMA, phase=frozen['phase'], benchmark=config.benchmark, shard_index=shard_index,
                    canonical_planned=frozen['planned_per_arm'], per_arm=per_arm, worker_states=worker_states,
                    reconciliation_issues=issues,
                    generation_complete=not issues and all(c['completed'] == c['planned'] for c in counts.values()),
                    evaluation_complete=False, totals=totals, max_memory_peaks=peaks, rows=rows_out,
                    timing_note='Sums of measured batch times; canary/load/startup excluded; no equal-work speedup claim.')
    math_counts = counts['math']
    return dict(schema=SCHEMA, phase=frozen['phase'], shard_index=shard_index, canonical_planned=frozen['planned'],
                counts=counts, reconciliation_issues=issues,
                generation_complete=not issues and all(c['completed'] == c['planned'] for c in counts.values()),
                evaluation_complete=False, math=dict(correct=math_counts['correct'], n_graded=math_counts['graded'],
                denominator='successfully graded MATH generations only; planned=500',
                accuracy=math_counts['correct']/math_counts['graded'] if math_counts['graded'] else None),
                mbpp=dict(pass_at_1=None, base_pass_at_1=None, plus_pass_at_1=None, grading_status='pending_sandbox', planned=378),
                totals=totals, max_memory_peaks=peaks,
                generated_tokens_per_generation_second=totals['generated_tokens']/totals['generation_seconds'] if totals['generation_seconds'] else None,
                padded_decode_work_per_decode_second=totals['padded_decode_token_work']/totals['decode_seconds'] if totals['decode_seconds'] else None,
                timing_note='Sums of measured batch times across workers; not elapsed wall time or equal-work speedup. Canary/load/startup excluded.', rows=rows_out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'worker', 'summarize'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True, help='Artifact directory, including plan.json and summary.json')
    parser.add_argument('--shard-count', required=True, type=int)
    parser.add_argument('--shard-index', type=int)
    parser.add_argument('--limit-batches', type=int, help='Worker smoke limit; never changes canonical plan')
    args = parser.parse_args(argv)
    config = load(args.config)
    if args.mode != 'worker' and (args.shard_index is not None or args.limit_batches is not None):
        parser.error('shard-index and limit-batches apply only to worker')
    if args.mode == 'plan':
        frozen, _ = plan(config, args.output, args.shard_count)
        print(json.dumps(dict(planned=frozen['planned'], batches=len(frozen['batches']), shard_count=args.shard_count)))
    elif args.mode == 'worker':
        if args.shard_index is None:
            parser.error('worker requires --shard-index')
        worker(config, args.output, args.shard_count, args.shard_index, args.limit_batches)
    else:
        result = summarize(config, args.output, args.shard_count)
        atomic(Path(args.output) / 'summary.json', result)
        print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))
        return 1 if result['reconciliation_issues'] else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
