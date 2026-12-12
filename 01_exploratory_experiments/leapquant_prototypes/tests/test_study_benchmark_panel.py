"""Bounded panel contracts; fake lifecycle evidence is not GPU acceptance."""
from dataclasses import asdict
from contextlib import nullcontext
import copy
import json
import time

import pytest

from leapquant.study import native_baseline as nb
from leapquant.study.config import Config, Model, PanelConfig, SAMPLING, load, quality_tasks
from leapquant.study.tasks import MGSM_SOURCE, MGSM_REVISION, SOURCE_RELEASES, validate_inputs


@pytest.fixture
def panel(tmp_path, monkeypatch):
    models = {k: Model(f'Qwen/Qwen3.5-{k}', f'/local/{k}', f'rev-{k}') for k in ('9B', '0.8B')}
    books = [dict(id=f'pg19:{split}/{i}', key=f'{split}/{i}', generation='1', etag='e')
             for split, count in [('train', 4), ('test', 8)] for i in range(count)]
    cal = [dict(id=f'pg19:train/{i}', kind='natural', tokens=[1]*2080) for i in range(4)]
    cal += [dict(id=f'gsm8k:train:packed:{i}', kind='reasoning', tokens=[1]*2080,
                 constituents=[dict(id=str(10+i))]) for i in range(4)]
    test = [dict(id=f'pg19:test/{i}', kind='natural', tokens=[1]*8448) for i in range(8)]
    data = dict(math={f'MGSM/en/{i:03}': dict(problem=f'Compute {i}+2', answer='2', source_id=str(i)) for i in range(250)},
                code={f'Mbpp/{i}': dict(task_id=f'Mbpp/{i}', prompt='def add(a, b):\n    """Add."""',
                      canonical_solution='def add(a,b): return a+b', entry_point='add', base_input=[[1,2]], plus_input=[], atol=0.) for i in range(378)},
                sources=dict(releases=dict(SOURCE_RELEASES, math='google-research/url-nlp:mgsm:en'),
                     revisions={'HuggingFaceH4/MATH-500': 'math-rev', 'openai/gsm8k': 'gsm-rev',
                                'google-research-datasets/mbpp': 'mbpp-rev', 'google-research/url-nlp': MGSM_REVISION},
                     mgsm=dict(MGSM_SOURCE), books=books,
                     tokenizers={k: dict(identifier=v.identifier, revision=v.revision) for k,v in models.items()}),
                tokens={k: dict(calibration=cal, test=test) for k in models},
                dev=[dict(id=f'gsm8k/train/{i}', source_id=str(i), workload='math', problem='1+1?') for i in range(10)] +
                    [dict(id=f'mbpp/train/{i}', source_id=str(i), workload='code', prompt='Write add') for i in range(1000,1010)])
    path = tmp_path/'inputs.json'; path.write_text(json.dumps(data))
    config = PanelConfig(inputs=str(path), models=models, deadline='2099-01-01T00:00:00+00:00')
    # Keep lifecycle tests about runner behavior; parser controls have legacy coverage.
    monkeypatch.setattr(nb, 'grade_math', lambda text, answer: dict(status='correct', correct=text == r'\boxed{2}'))
    PanelRuntime.calls = []
    return config, data, tmp_path/'run'


class PanelRuntime:
    calls = []
    signature = dict(linear_layers=[0, 2])

    def __init__(self, config, name):
        assert name == '9B'
        self.config = config

    def facts(self):
        return dict(signature=self.signature, checkpoint=dict(identifier=self.config.models['9B'].identifier,
                                                             revision=self.config.models['9B'].revision))

    def tokens(self, text):
        return [1, 2, len(text)]

    def startup_check(self, native_only=False):
        assert native_only is True
        return dict(status='passed')

    def generate(self, items, policy, *, max_tokens, cutoff, clock, sampling_settings):
        assert sampling_settings == dict(SAMPLING, max_new_tokens=max_tokens)
        self.calls.append(dict(policy=copy.deepcopy(policy), cap=max_tokens, items=copy.deepcopy(items)))
        generation = dict(rows=[dict(i, output_ids=[2], text=r'\boxed{2}' if i['workload']=='math' else 'def add(a,b): return a+b',
                            finish_reason='eos', truncated=False, generation_status='ok') for i in items],
                          aborted=False, sampling=dict(sampling_settings), actual_cached_decode_forwards=16,
                          generated_tokens=len(items), generation_seconds=1., decode_seconds=.5, memory={})
        if policy is not None:
            assert policy == {'0': dict(bits=4, window=16), '2': dict(bits=4, window=16)}
            generation['state'] = dict(code_bits=4, window=16, compensators=6, state_quantized=True,
                 recurrent_state_dtype='int8', format=nb.reference_description()['compressor_format'],
                 effective_layers=copy.deepcopy(policy), linear_layers=2, decode_steps=16,
                 quantization_boundaries=4, correction_buffer_bytes=0)
            generation['memory'] = dict(int8_containers=10, scales=2, smoothing=2, compensators=2,
                                        fp32_update_buffers=0, recurrent_actual_bytes=16)
        return generation

    def close(self):
        return []


@pytest.mark.parametrize('shards', [2,4])
@pytest.mark.parametrize('batch_size', [1,2,4])
def test_paired_plan(panel, shards, batch_size):
    c,d,_ = panel; c.arms=['F','LQ4-16-reference']; c.batch_size=batch_size
    p=nb.make_plan(c,d,shards)
    assert len(p['tasks'])==1256 and p['planned_per_arm']=={a: dict(math=250,code=378) for a in c.arms}
    arms=[[{k:v for k,v in t.items() if k!='arm'} for t in p['tasks'] if t['arm']==a] for a in c.arms]
    assert arms[0]==arms[1]
    groups=[[(b['shard'],b['workload'],[(t['id'],t['seed']) for t in b['tasks']]) for b in p['batches'] if b['arm']==a] for a in c.arms]
    assert groups[0]==groups[1]
    assigned=[{(t['arm'],t['workload'],t['id']) for b in p['batches'] if b['shard']==s for t in b['tasks']} for s in range(shards)]
    assert len(set.union(*assigned))==sum(map(len,assigned))==1256
    legacy=[t for t in quality_tasks([str(i) for i in range(500)], list(d['code']), 'full') if t['model']=='9B' and t['arm']=='F' and t['workload']=='code']
    assert [(t['id'],t['seed']) for t in p['tasks'] if t['arm']=='F' and t['workload']=='code']==[(t['id'],t['seed']) for t in legacy]
    c.arms=['LQ4-16-reference']
    solo=nb.make_plan(c,d,shards)
    assert len(solo['tasks'])==628 and solo['tasks']==[t for t in p['tasks'] if t['arm']==c.arms[0]]
    assert p['sampling']==dict(SAMPLING,max_new_tokens=16384) and SAMPLING['max_new_tokens']==8192


@pytest.mark.parametrize('change', ['ids','source_id','answer','release','revision','provenance','mbpp','dev','calibration'])
def test_strict_inputs(panel, change):
    _,d,_=panel; d=copy.deepcopy(d)
    validate_inputs(d,benchmark='mgsm_en')
    with pytest.raises(ValueError): validate_inputs(d)
    if change=='ids': d['math']['random']=d['math'].pop('MGSM/en/000')
    elif change=='source_id': d['math']['MGSM/en/000']['source_id']='1'
    elif change=='answer': d['math']['MGSM/en/000']['answer']=' '
    elif change=='release': d['sources']['releases']['math']='random'
    elif change=='revision': d['sources']['revisions']['google-research/url-nlp']='random'
    elif change=='provenance': d['sources']['mgsm']['selection']='random subset'
    elif change=='mbpp': d['code']['Mbpp/0']['base_input']=[]
    elif change=='dev': d['dev'][10]['source_id']='0'
    else: d['tokens']['9B']['calibration'][-1]['constituents']=[dict(id='0')]
    with pytest.raises(ValueError): validate_inputs(d,benchmark='mgsm_en')


def test_config_load_legacy_and_panel(panel, tmp_path):
    c,_,_=panel; path=tmp_path/'config.json'
    path.write_text(json.dumps(asdict(c))); assert isinstance(load(path),PanelConfig)
    legacy=asdict(Config()); assert 'panel' not in legacy and 'max_new_tokens' not in legacy
    path.write_text(json.dumps(legacy)); assert type(load(path)) is Config
    for value in [0,-1,True,1.5]:
        c.max_new_tokens=value
        with pytest.raises(ValueError): c.validate()


@pytest.mark.parametrize('change',['cap','arms','source','bytes','shards'])
def test_resume_identity(panel, change):
    c,d,out=panel; nb.plan(c,out,2)
    if change=='cap': c.max_new_tokens=16383
    elif change=='arms': c.arms=['LQ4-16-reference']
    elif change=='source': d['sources']['extra']='changed'
    if change in ('source','bytes'):
        from pathlib import Path
        Path(c.inputs).write_text(json.dumps(d,indent=2))
    with pytest.raises(ValueError,match='Immutable'): nb.plan(c,out,4 if change=='shards' else 2)


@pytest.mark.parametrize('arms', [['F'],['LQ4-16-reference'],['F','LQ4-16-reference']])
def test_lifecycle_caps_canaries_resume_and_separate_metrics(panel, arms):
    c,d,out=panel; c.arms=arms
    first=nb.worker(c,out,2,0,1,runtime_factory=PanelRuntime)
    assert not first['reconciliation_issues'] and set(first['per_arm'])==set(arms)
    assert [r['cap'] for r in PanelRuntime.calls]==[512]*len(arms)+[16384]
    for arm in arms:
        saved=nb.read(out/f'shards/0/canaries/{arm}/canary.json')
        req=nb.read(out/f'shards/0/canaries/{arm}/canary-request.json')
        assert saved['benchmark'] is False and saved['generation']['sampling']['max_new_tokens']==512
        assert (req['policy'] is None)==(arm=='F')
    path=out/'shards/0/batch-0000.generation.json'; raw=path.read_bytes()
    nb.worker(c,out,2,0,1,runtime_factory=PanelRuntime)
    assert path.read_bytes()==raw
    assert len([x for x in PanelRuntime.calls if x['cap']==512])==len(arms)
    # Persist one code batch and one math batch for each arm through the same schema.
    p,_=nb.plan(c,out,2); runtime=PanelRuntime(c,'9B')
    for arm in arms:
        for w in ('math','code'):
            b=next(b for b in p['batches'] if b['arm']==arm and b['workload']==w and b['shard']==0)
            base=out/'shards/0'/f"batch-{b['index']:04}"
            if base.with_suffix('.generation.json').exists(): continue
            req=nb.request(runtime,b,d,c); g=nb.generate_request(runtime,req,float('inf'),time.time,panel=True)
            if arm=='LQ4-16-reference':
                for row in g['rows']:
                    if w=='math': row['text']=r'\boxed{3}'
            nb.atomic(base.with_suffix('.request.json'),req); nb.atomic(base.with_suffix('.start.json'),dict(request=req))
            nb.atomic(base.with_suffix('.generation.json'),g); nb.atomic(base.with_suffix('.grades.json'),nb.grades_for(g,d,time.time,float('inf')))
    result=nb.summarize(c,out,2)
    assert not result['reconciliation_issues'] and 'math' not in result
    for arm in arms:
        m=result['per_arm'][arm]
        assert m['counts']['code']['pending']>0 and m['counts']['code']['graded']==0
        assert m['mbpp']['pass_at_1'] is None and m['math']['planned']==250
    if len(arms)==2:
        assert result['per_arm']['F']['math']['accuracy']==1.
        assert result['per_arm']['LQ4-16-reference']['math']['accuracy']==0.


def test_complete_resume_no_model_load(panel):
    c,d,out=panel
    result=nb.worker(c,out,1,0,runtime_factory=PanelRuntime)
    assert result['generation_complete']
    raws={p:p.read_bytes() for p in out.glob('shards/0/batch-*.json')}
    def forbidden(*args): raise AssertionError('completed shard loaded model')
    result=nb.worker(c,out,1,0,runtime_factory=forbidden)
    assert result['generation_complete'] and all(p.read_bytes()==raw for p,raw in raws.items())


@pytest.mark.parametrize('other_status', ['in_flight', 'interrupted'])
def test_complete_worker_status_is_local(panel, other_status):
    c,_,out=panel
    frozen,_=nb.plan(c,out,2)
    other=out/'shards/1'
    batch=next(b for b in frozen['batches'] if b['shard']==1)
    nb.atomic(other/'run-0000.json',dict(status='started'))
    nb.atomic(other/f"batch-{batch['index']:04}.start.json",dict(started=True))
    with nb.lock(other/'worker.lock') if other_status=='in_flight' else nullcontext():
        result=nb.worker(c,out,2,0,runtime_factory=PanelRuntime)
        assert not result['generation_complete'] and result['reconciliation_issues']
        assert result['worker_states']['1']==other_status
        assert result['shard_index'] is None
        local=nb.summarize(c,out,2,shard_index=0)
        assert local['generation_complete'] and not local['reconciliation_issues']
        assert local['worker_states']=={'0':'generation_complete'}
        assert nb.read(out/'shards/0/completion.json')['status']=='generation_complete'
        assert nb.read(out/'shards/0/run-0000-terminal.json')['status']=='generation_complete'
        assert nb.read(out/'shards/0/summary.json')['generation_complete']


@pytest.mark.parametrize('failure',['interrupted','crash','budget','nonfinite','wrong_policy','counters'])
def test_failures_refuse_retry(panel,failure):
    c,_,out=panel; c.arms=['LQ4-16-reference']
    class Bad(PanelRuntime):
        def generate(self,*args,**kw):
            if failure=='crash' and kw['max_tokens']==16384: raise RuntimeError('injected crash')
            g=super().generate(*args,**kw)
            if failure=='budget':
                g['aborted']=True
                for r in g['rows']: r.update(finish_reason='budget',generation_status='budget')
            elif failure=='nonfinite': g['decode_seconds']=float('nan')
            elif failure=='wrong_policy': g['state']['code_bits']=6
            elif failure=='counters': g['state']['quantization_boundaries']=1
            return g
    if failure=='interrupted':
        nb.plan(c,out,2); nb.atomic(out/'shards/0/batch-0000.start.json',dict(started=True))
    with pytest.raises((RuntimeError,ValueError)):
        nb.worker(c,out,2,0,1,runtime_factory=Bad)
    count=len(PanelRuntime.calls)
    with pytest.raises((RuntimeError,ValueError)):
        nb.worker(c,out,2,0,1,runtime_factory=PanelRuntime)
    assert len(PanelRuntime.calls)==count


def test_real_tiny_optional_metadata_native_consistency_and_reference_state():
    import torch
    from leapquant.study.runtime import Runtime
    from leapquant.study.smoke import tiny_model, TinyTokenizer
    torch.set_num_threads(1)
    runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu')
    items=[dict(id='tiny',seed=0,prompt_ids=[2,3,4])]
    old=runtime.generate(items,None,max_tokens=20)
    settings=dict(SAMPLING,max_new_tokens=20)
    actual=runtime.generate(items,None,max_tokens=20,sampling_settings=settings)
    assert old['rows']==actual['rows'] and old['state']==actual['state']
    assert old['sampling']==SAMPLING and actual['sampling']==settings and SAMPLING['max_new_tokens']==8192
    policy=nb.policy_for(runtime,'LQ4-16-reference')
    g=runtime.generate(items,policy,max_tokens=20,sampling_settings=settings)
    req=dict(items=items,policy=policy,sampling=settings)
    nb.validate_generation(g,req)
    with pytest.raises(ValueError,match='sampling settings'):
        runtime.generate(items,None,max_tokens=20,sampling_settings=dict(settings,temperature=.9))
    with pytest.raises(ValueError,match='context'):
        runtime.generate(items,None,max_tokens=16384,sampling_settings=dict(SAMPLING,max_new_tokens=16384))
    runtime.model.config.get_text_config().max_position_embeddings=20000
    capped=runtime.generate(items,None,max_tokens=16384,sampling_settings=dict(SAMPLING,max_new_tokens=16384),cutoff=-1)
    assert capped['sampling']['max_new_tokens']==16384 and capped['aborted'] is True


@pytest.mark.parametrize('steps', [0,16,32,17])
def test_real_tiny_reference_allocated_buffers_at_boundaries(steps):
    import torch
    from leapquant.study.runtime import Runtime
    from leapquant.study.smoke import tiny_model, TinyTokenizer
    torch.set_num_threads(1)
    runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu')
    runtime.eos=[]
    items=[dict(id='tiny-boundary',seed=0,prompt_ids=[2,3,4])]
    policy=nb.policy_for(runtime,'LQ4-16-reference')
    settings=dict(SAMPLING,max_new_tokens=steps+1)
    g=runtime.generate(items,policy,max_tokens=steps+1,sampling_settings=settings)
    req=dict(items=items,policy=policy,sampling=settings)
    assert g['eos_ids']==[] and len(g['rows'][0]['output_ids'])==steps+1
    assert g['actual_cached_decode_forwards']==g['state']['decode_steps']==steps
    assert g['state']['quantization_boundaries']==(1+steps//16)*len(policy)
    assert g['state']['compensators']==6
    # Full-capacity buffers persist at prefill and after every window flush.
    assert g['state']['correction_buffer_bytes']==g['memory']['fp32_update_buffers']==6528
    assert nb.validate_generation(g,req) is g
    for section,key,match in [
        ('state','quantization_boundaries','boundary/update counters'),
        ('state','decode_steps','boundary/update counters'),
        ('state','code_bits','policy/state identity'),
        ('memory','int8_containers','storage accounting'),
        ('state','correction_buffer_bytes','storage accounting'),
    ]:
        bad=copy.deepcopy(g)
        bad[section][key]+=1
        with pytest.raises(ValueError,match=match):
            nb.validate_generation(bad,req)
    runtime.close()


def test_live_partial_failed_summary_states(panel):
    c,_,out=panel
    nb.plan(c,out,2)
    directory=out/'shards/0'
    nb.atomic(directory/'run-0000.json',dict(status='started'))
    nb.atomic(directory/'batch-0000.start.json',dict(started=True))
    with nb.lock(directory/'worker.lock'):
        result=nb.summarize(c,out,2)
        assert result['worker_states']['0']=='in_flight'
        assert result['per_arm']['F']['counts']['math']['in_flight']==4
    result=nb.summarize(c,out,2)
    assert result['worker_states']['0']=='interrupted'
    assert result['per_arm']['F']['counts']['math']['failed']==4
    nb.atomic(directory/'run-0000-terminal.json',dict(status='failed'))
    assert nb.summarize(c,out,2)['worker_states']['0']=='failed'
