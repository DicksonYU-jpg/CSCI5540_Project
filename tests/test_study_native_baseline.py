"""CPU-only runner tests. FakeRuntime is NOT real model acceptance evidence."""
from dataclasses import asdict
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from leapquant.study import native_baseline as nb
from leapquant.study.config import Config, Model, SAMPLING, quality_tasks
from leapquant.study.tasks import SOURCE_RELEASES


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    # Runner unit fixture intentionally bypasses unrelated PG19 preparation validation.
    monkeypatch.setattr(nb, 'validate_inputs', lambda data: data)
    models = {'9B': Model('Qwen/Qwen3.5-9B', '/provisioned/9b', 'revision9'),
              '0.8B': Model('Qwen/Qwen3.5-0.8B', '/provisioned/08b', 'revision08')}
    data = dict(math={f'm{i:03}': dict(problem=f'What is {i}+2?', answer='2') for i in range(500)},
                code={f'Mbpp/{i}': dict(prompt='def add(a, b):\n    """Add."""', entry_point='add') for i in range(378)},
                sources=dict(releases=SOURCE_RELEASES, tokenizers={k: dict(identifier=v.identifier, revision=v.revision) for k,v in models.items()}),
                dev=[dict(id='dev-math', workload='math', problem='What is 1+1?'),
                     dict(id='dev-code', workload='code', prompt='Write a function that adds.')])
    inputs = tmp_path / 'inputs.json'; inputs.write_text(json.dumps(data))
    config = Config(inputs=str(inputs), models=models, deadline='2099-01-01T00:00:00+00:00')
    return config, data, tmp_path / 'run'


class FakeRuntime:
    calls = []
    abort = False
    crash = False
    token_change = False

    def __init__(self, config, name):
        assert name == '9B'
        self.config = config

    def facts(self):
        return dict(checkpoint=dict(identifier=self.config.models['9B'].identifier, revision=self.config.models['9B'].revision))

    def startup_check(self, native_only=False):
        assert native_only is True
        return dict(status='passed')

    def tokens(self, text):
        return [ord(c) for c in text] + ([99] if self.token_change else [])

    def generate(self, items, policy, *, max_tokens, cutoff, clock):
        assert policy is None and max_tokens in (512, 8192)
        self.calls.append((max_tokens, copy.deepcopy(items)))
        if self.crash and max_tokens == 8192:
            raise InterruptedError('injected')
        aborted = self.abort and max_tokens == 8192
        rows = [dict(i, output_ids=[1,2], text=r'\boxed{2}' if i['workload'] == 'math' else 'def add(a, b):\n    return a+b\n',
                     finish_reason='budget' if aborted else 'eos', truncated=False,
                     generation_status='budget' if aborted else 'ok') for i in items]
        return dict(rows=rows, aborted=aborted, sampling=dict(SAMPLING), generated_tokens=2*len(items),
                    generation_seconds=4., prefill_seconds=1., decode_seconds=3., padded_decode_token_work=12,
                    memory=dict(peak_allocated_bytes=100, peak_reserved_bytes=200))

    def close(self):
        return []


@pytest.fixture(autouse=True)
def reset_runtime():
    FakeRuntime.calls = []; FakeRuntime.abort = False; FakeRuntime.crash = False; FakeRuntime.token_change = False


def run(prepared, shard=0, shards=2, limit=1, **kwargs):
    c, _, out = prepared
    return nb.worker(c, out, shards, shard, limit, runtime_factory=FakeRuntime, **kwargs)


@pytest.mark.parametrize('shards', [2,4])
def test_canonical_membership_seeds_disjoint_whole_batch_sharding(prepared, shards):
    config, data, out = prepared
    plan, _ = nb.plan(config, out, shards)
    expected = [t for t in quality_tasks(list(data['math']), list(data['code']), 'full') if t['model']=='9B' and t['arm']=='F']
    assert plan['tasks'] == expected and len(expected) == 878
    assigned = [[t for b in plan['batches'] if b['shard']==s for t in b['tasks']] for s in range(shards)]
    assert sum(map(len, assigned)) == 878
    keys = [{(t['workload'],t['id']) for t in group} for group in assigned]
    for i in range(shards):
        for j in range(i):
            assert keys[i].isdisjoint(keys[j])
    assert {t['seed'] for t in expected if t['workload']=='math'} == set(range(500))
    assert {t['seed'] for t in expected if t['workload']=='code'} == set(range(10000,10378))
    assert all(len({t['workload'] for t in b['tasks']})==1 and b['shard']==b['index']%shards for b in plan['batches'])


@pytest.mark.parametrize('change', ['shards','config','inputs','sources'])
def test_immutable_plan_resume_rejects_changes(prepared, change):
    config, _, out = prepared
    nb.plan(config, out, 2)
    if change == 'config': config.deadline='2098-01-01T00:00:00+00:00'
    if change in ('inputs','sources'):
        data = json.loads(Path(config.inputs).read_text())
        if change=='inputs': data['math']['m000']['answer']='3'
        else: data['sources']['extra']='changed'
        Path(config.inputs).write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Immutable'):
        nb.plan(config, out, 4 if change=='shards' else 2)


def test_successful_batch_byte_unchanged_no_regeneration_and_changed_ids_refused(prepared):
    config, _, out = prepared
    result = run(prepared)
    path = out/'shards/0/batch-0000.generation.json'; raw = path.read_bytes()
    assert result['counts']['math']['completed']==4 and result['math']['n_graded']==4
    run(prepared)
    assert path.read_bytes()==raw
    benchmark_calls=[items for cap,items in FakeRuntime.calls if cap==8192]
    assert len(benchmark_calls)==2  # Second run advances to the next previously unstarted batch.
    assert {r['id'] for r in benchmark_calls[0]}.isdisjoint({r['id'] for r in benchmark_calls[1]})
    assert len([cap for cap,_ in FakeRuntime.calls if cap==512])==1
    FakeRuntime.token_change=True
    with pytest.raises(ValueError, match='Immutable'):
        run(prepared)
    assert path.read_bytes()==raw


def test_interrupted_attempt_refused_without_loading(prepared):
    config, _, out = prepared
    nb.plan(config,out,2)
    nb.atomic(out/'shards/0/batch-0000.start.json', dict(status='started'))
    with pytest.raises(RuntimeError, match='Interrupted batch'):
        run(prepared)
    assert not FakeRuntime.calls
    result=nb.summarize(config,out,2)
    assert result['counts']['math']['failed']==4 and result['math']['n_graded']==0


def test_failed_generation_is_never_retried(prepared):
    FakeRuntime.crash=True
    with pytest.raises(InterruptedError): run(prepared)
    calls=len(FakeRuntime.calls)
    with pytest.raises(RuntimeError, match='Interrupted batch|Failed batch'): run(prepared)
    assert len(FakeRuntime.calls)==calls


def test_shard_lock_is_nonblocking_and_retained(prepared):
    _,_,out=prepared
    with nb.lock(out/'shards/0/worker.lock'):
        with pytest.raises(RuntimeError, match='Another worker'):
            run(prepared)
    assert not FakeRuntime.calls


def test_deadline_before_load_partial_accounting(prepared):
    config,_,out=prepared
    result=run(prepared,clock=lambda: 5e9)
    assert not FakeRuntime.calls
    assert result['counts']['math']['completed']==0
    assert result['counts']['math']['unstarted']==500
    assert result['math']['accuracy'] is None and result['mbpp']['pass_at_1'] is None
    assert not result['generation_complete']
    assert nb.read(out/'shards/0/completion.json')['status']=='deadline'


def test_budget_aborted_rows_preserved_and_never_claimed_success(prepared):
    FakeRuntime.abort=True
    result=run(prepared)
    assert result['counts']['math']['partial']==4 and result['math']['n_graded']==0
    assert result['counts']['math']['pending']==4 and result['totals']['generated_tokens']==8
    assert not result['generation_complete']
    with pytest.raises(RuntimeError, match='Saved partial batch'): run(prepared)


def test_canonical_math_pending_mbpp_and_aggregate_denominators(prepared):
    config,data,out=prepared
    plan,_=nb.plan(config,out,2)
    runtime=FakeRuntime(config,'9B')
    for workload in ('math','code'):
        batch=next(b for b in plan['batches'] if b['workload']==workload)
        base=out/'shards'/str(batch['shard'])/f'batch-{batch["index"]:04}'
        req=nb.request(runtime,batch,data)
        generated=runtime.generate(req['items'],None,max_tokens=8192,cutoff=float('inf'),clock=time.time)
        if workload=='math':
            generated['rows'][1]['text']=r'\boxed{3}'
            generated['rows'][2]['text']=''
            generated['rows'][3]['truncated']=True
            generated['rows'][3]['finish_reason']='length'
        nb.atomic(base.with_suffix('.request.json'),req)
        nb.atomic(base.with_suffix('.start.json'),dict(request=req))
        nb.atomic(base.with_suffix('.generation.json'),generated)
        nb.atomic(base.with_suffix('.grades.json'),nb.grades_for(generated,data,time.time,float('inf')))
    result=nb.summarize(config,out,2)
    assert result['math']['correct']==2 and result['math']['n_graded']==4 and result['math']['accuracy']==.5
    assert result['counts']['math']['empty']==1 and result['counts']['math']['truncated']==1
    assert result['counts']['code']['pending']==4 and result['counts']['code']['graded']==0
    assert result['mbpp']['pass_at_1'] is None
    code=[r for r in result['rows'] if r['generation']['workload']=='code']
    assert all(r['grade']['correct'] is None and r['grade']['grading_status']=='pending_sandbox' and r['grade']['solution'] for r in code)
    assert result['totals']['generated_tokens']==16 and result['totals']['generation_seconds']==8
    assert result['generated_tokens_per_generation_second']==2 and result['padded_decode_work_per_decode_second']==4
    assert result['max_memory_peaks']['peak_reserved_bytes']==200
    assert result['counts']['math']['unstarted']==496
    assert len(result['rows'])==8


def test_unexpected_and_mismatched_records_flagged(prepared):
    config,_,out=prepared
    run(prepared)
    path=out/'shards/0/batch-0000.generation.json'
    generated=nb.read(path); generated['rows'][1]['id']=generated['rows'][0]['id']; nb.atomic(path,generated)
    nb.atomic(out/'shards/3/batch-9999.generation.json',generated)
    result=nb.summarize(config,out,2)
    assert len(result['reconciliation_issues'])==2 and not result['generation_complete']


def test_canary_controls_and_native_caps(prepared):
    _,_,out=prepared
    run(prepared)
    saved=nb.read(out/'shards/0/canary.json')
    assert saved['benchmark'] is False and saved['controls']['correct']['correct'] is True
    assert saved['controls']['wrong']['correct'] is False
    assert [cap for cap,_ in FakeRuntime.calls]==[512,8192]
    assert all(i['id'].startswith('dev-') for i in FakeRuntime.calls[0][1])


def test_cli_help_does_not_import_gpu_runtime():
    # The pre-existing leapquant package __init__ imports torch; inspection never imports Runtime.
    code="import sys; from leapquant.study.native_baseline import main; assert 'leapquant.study.runtime' not in sys.modules; main(['--help'])"
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert result.returncode==0 and '--shard-count' in result.stdout


@pytest.mark.parametrize('dtype', ['float32','bfloat16'])
def test_native_only_startup_never_constructs_compression_adapter(dtype):
    import torch
    from leapquant.study.runtime import Runtime
    from leapquant.study.smoke import tiny_model, TinyTokenizer
    torch.set_num_threads(1)
    runtime=Runtime(tiny_model().to(getattr(torch,dtype)),TinyTokenizer(),'cpu')
    original=runtime.adapter
    def native_adapter(policy=None, capture=None):
        assert policy is None and capture is None
        return original(policy,capture)
    runtime.adapter=native_adapter
    result=runtime.startup_check(native_only=True)
    assert result['status']=='passed' and 'U' not in result and 'U_memory' not in result


def test_cli_plan_worker_summarize_with_fake_runtime(prepared, monkeypatch, capsys):
    config,_,out=prepared
    config_path=out.parent/'config.json'; config_path.write_text(json.dumps(asdict(config)))
    args=['--config',str(config_path),'--output',str(out),'--shard-count','2']
    assert nb.main(['plan',*args])==0
    original=nb.worker
    def fake_worker(*a,**kw):
        return original(*a,**kw,runtime_factory=FakeRuntime)
    monkeypatch.setattr(nb,'worker',fake_worker)
    assert nb.main(['worker',*args,'--shard-index','0','--limit-batches','1'])==0
    assert nb.main(['summarize',*args])==0
    assert nb.read(out/'summary.json')['counts']['math']['completed']==4
    shard=nb.read(out/'shards/0/summary.json')
    assert shard['shard_index']==0 and shard['counts']['math']['planned']==252
    assert shard['canonical_planned']==dict(math=500,code=378)
    assert len(capsys.readouterr().out)>0


@pytest.mark.parametrize('failure', ['aborted','nonfinite','generation_error'])
def test_failed_canary_prevents_all_benchmark_generation(prepared, failure):
    config,_,out=prepared
    class BadCanary(FakeRuntime):
        def generate(self,*args,**kwargs):
            if failure=='generation_error':
                raise RuntimeError('canary generation error')
            result=super().generate(*args,**kwargs)
            if failure=='nonfinite':
                result['decode_seconds']=float('nan')
            else:
                result['aborted']=True
                for row in result['rows']:
                    row.update(finish_reason='budget',generation_status='budget')
            return result
    with pytest.raises((RuntimeError,ValueError)):
        nb.worker(config,out,2,0,1,runtime_factory=BadCanary)
    assert all(cap==512 for cap,_ in FakeRuntime.calls)
    assert not list(out.glob('shards/*/batch-*.generation.json'))
    calls=len(FakeRuntime.calls)
    with pytest.raises(RuntimeError,match='canary'):
        run(prepared)
    assert len(FakeRuntime.calls)==calls


def test_checkpoint_identity_mismatch_is_flagged(prepared):
    config,_,out=prepared
    run(prepared)
    path=out/'shards/0/facts.json'
    facts=nb.read(path); facts['checkpoint']['revision']='other'; nb.atomic(path,facts)
    summary=nb.summarize(config,out,2)
    assert any('checkpoint identity' in i['error'] for i in summary['reconciliation_issues'])
    assert summary['generation_complete'] is False
