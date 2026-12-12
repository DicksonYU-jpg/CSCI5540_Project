import copy
from dataclasses import replace
from datetime import datetime,timezone
import json
from pathlib import Path
import pytest
from leapquant.study.config import Config,quality_tasks,membership,profile_cells,error_policies,load
from leapquant.study.store import Store,choose_tier,BudgetStop,atomic
from leapquant.study.tasks import validate_inputs,SOURCE_RELEASES,pack_reasoning


def inputs():
    cal=[dict(id=f'pg19:train/{i}.txt',kind='natural',tokens=[1]*2080) for i in range(4)]
    cal += [dict(id=f'gsm8k:train:packed:{i}',kind='reasoning',tokens=[1]*2080,
                 constituents=[dict(id=str(10+i),start_token=0,end_token=2080)]) for i in range(4)]
    test=[dict(id=f'pg19:test/{i}.txt',tokens=[1]*8448) for i in range(8)]
    return dict(sources=dict(releases=SOURCE_RELEASES,
        revisions={n:'synthetic-source-fixture' for n in ('HuggingFaceH4/MATH-500','openai/gsm8k','google-research-datasets/mbpp')},
        books=[dict(id=s['id'],key=s['id'][5:],generation='synthetic',etag='synthetic') for s in cal[:4]+test]),
        math={f'm{i:03}':dict(problem=str(i),answer='1') for i in range(500)},
        code={f'Mbpp/{i}':dict(task_id=f'Mbpp/{i}',prompt='prompt',entry_point='f',canonical_solution='synthetic text',atol=0.,base_input=[[1]],plus_input=[[2]]) for i in range(378)},
        dev=[dict(id=f'gsm/{i}',source_id=str(i),workload='math',problem='q') for i in range(10)]+
            [dict(id=f'mbpp/{i+400}',source_id=str(i+400),workload='code',prompt='p') for i in range(10)],
        tokens={m:dict(calibration=copy.deepcopy(cal),test=copy.deepcopy(test)) for m in ('9B','0.8B')})


@pytest.mark.parametrize('tier,count,nested,main',[('full',3834,100,(500,378)),('half',1917,50,(250,189))])
def test_exact_memberships_and_no_duplicate_nested_generations(tier,count,nested,main):
    data=inputs();tasks=quality_tasks(list(data['math']),list(data['code']),tier)
    assert len(tasks)==count and len({tuple(t.items()) for t in tasks})==count
    for workload,large in zip(('math','code'),main):
        groups={(m,a):[t['id'] for t in tasks if t['model']==m and t['arm']==a and t['workload']==workload]
                for m,arms in [('9B','FUJPWE'),('0.8B','FUJ')] for a in arms}
        assert all(len(groups['9B',a])==large for a in 'FUJ')
        assert all(groups['0.8B',a]==groups['9B','P'] for a in 'FUJ')
        assert groups['9B','P']==groups['9B','F'][:nested]
        assert groups['9B','P']==groups['9B','W']==groups['9B','E']
    assert len(profile_cells())==12 and sum(c['repeats'] for c in profile_cells())==60
    assert len(error_policies('9B',0))==8 and len(error_policies('9B',7))==7
    assert len(error_policies('0.8B',1))==3 and not error_policies('0.8B',2)
    half=quality_tasks(list(data['math']),list(data['code']),'half')
    full=quality_tasks(list(data['math']),list(data['code']),'full')
    assert all(t in full for t in half)


def test_input_disjointness_shortfall_and_deterministic_packing():
    data=inputs();assert validate_inputs(data) is data
    mutations=[lambda d:d['dev'][10].update(source_id='1'),
        lambda d:d['tokens']['9B']['calibration'][0].update(tokens=[1]*2079),
        lambda d:d['tokens']['0.8B']['test'][0].update(tokens=[1]*8223),
        lambda d:d['tokens']['9B']['calibration'][4]['constituents'][0].update(id='0'),
        lambda d:d['tokens']['0.8B']['test'][0].update(id='other')]
    for mutate in mutations:
        bad=copy.deepcopy(data);mutate(bad)
        with pytest.raises(ValueError):validate_inputs(bad)
    class Tokens:
        def encode(self,text,**kwargs):return list(range(1200))
    rows=[dict(question='q',answer='a') for _ in range(30)]
    packed=pack_reasoning(rows,Tokens())
    assert packed==pack_reasoning(rows,Tokens())
    assert all(len(s['tokens'])==2080 for s in packed)
    assert not any(int(x['id'])<10 for s in packed for x in s['constituents'])
    with pytest.raises(ValueError):pack_reasoning(rows[:10],Tokens())


@pytest.mark.parametrize('remaining,result',[(1000,'full'),(999,'half'),(700,'half'),(699,None)])
def test_budget_full_half_neither_and_equality(remaining,result):
    assert choose_tier(dict(full=750,half=500),remaining,safety=1.2,reserve=100)==result


def test_clock_cumulative_failed_crash_cost_deadline_reserve_and_extension(tmp_path):
    now=[1000000.];store=Store(tmp_path,clock=lambda:now[0])
    config=Config(run_dir=str(tmp_path),available_hours=3,reserve_hours=1,task_seconds=300,
                  deadline=datetime.fromtimestamp(now[0]+7200,timezone.utc).isoformat())
    with store.writer():
        state=store.configure(config)
        with store.attempt('success',config,seconds=100):now[0]+=30
        with pytest.raises(ValueError):
            with store.attempt('failed',config,seconds=100):now[0]+=40;raise ValueError('injected')
        assert store.spending()['measured_seconds']==70
        store.journal(dict(event='start',attempt='crash',key='crash',reservation=200))
        assert store.spending()['unclosed_conservative_seconds']==200
        assert store.remaining(config)==7200-70
        assert store.spending()['charged_seconds']==270
        with pytest.raises(ValueError,match='Scientific'):
            store.configure(replace(config,batch_size=2))
        with pytest.raises(ValueError,match='explicit'):
            store.configure(replace(config,available_hours=4))
        store.configure(replace(config,available_hours=4),extend=True)
        assert store.spending()['charged_seconds']==270
        now[0]+=4000
        with pytest.raises(BudgetStop):
            with store.attempt('reserve',config,seconds=1):pass
        now[0]+=4000
        assert store.remaining(config)==0


def test_atomic_immutable_record_resume_and_writer_lock(tmp_path):
    store=Store(tmp_path)
    with store.writer():
        store.configure(Config(run_dir=str(tmp_path)))
        store.put('generation/b0',dict(raw_ids=[1,2,3]))
        original=store.path('generation/b0').read_bytes()
        store.put('generation/b0',dict(raw_ids=[1,2,3]))
        with pytest.raises(ValueError):store.put('generation/b0',dict(raw_ids=[]))
        with pytest.raises(RuntimeError):
            with Store(tmp_path).writer():pass
        assert store.path('generation/b0').read_bytes()==original
    assert Store(tmp_path).has('generation/b0')
    with pytest.raises(ValueError):store.path('../escape')
    assert load('leapquant/study/example.toml').scientific()==Config().scientific()


def test_stratified_measured_projection_ragged_batches_and_pilot_costs(tmp_path,monkeypatch):
    from leapquant.study.suite import Suite
    from leapquant.study.config import ARMS,MODELS
    store=Store(tmp_path);config=Config(run_dir=str(tmp_path))
    data=inputs()
    with store.writer():
        state=store.configure(config)
        state['resolved']=dict(batch_size=4,prompt_ids={m:{w:{i:[1,2,3,4] for i in data[w]} for w in ('math','code')} for m in MODELS})
        for model in MODELS:
            for arm in ARMS[model]:
                store.put(f'pilotwork/b4/{model}/{arm}',dict(prefill_seconds=1.,decode_seconds=1.))
                store.put(f'pilotprofile/b4/{model}/{arm}',dict(prefill_seconds=.1,decode_seconds=.2))
                for workload in ('math','code'):
                    store.put(f'pilots/b4/{model}/{arm}/{workload}',dict(prefill_seconds=.1,decode_seconds=2.,padded_prompt_tokens=8,actual_cached_decode_forwards=511))
            stages=[(f'capture/{model}/diagnostic-pilot-0',2.),(f'load/{model}',3.)]
            stages += [(f'pilotreplay/{model}/{arm.replace(":","-")}/layer-0',1.) for arm in error_policies(model,0)]
            for stage,seconds in stages:
                store.journal(dict(event='start',attempt=stage,key=stage,reservation=5))
                store.journal(dict(event='end',attempt=stage,key=stage,seconds=seconds,outcome='ok'))
        from leapquant.study.config import candidate_pairs
        store.put('geometry/9B',dict(signature=dict(linear_layers={'0':{}})))
        for b,p in candidate_pairs():
            key=f'pilot-theory-grid/9B/book-0/{b}-{p}/layer-0'
            store.put(key,dict(bits=b,window=p,steps=256))
            store.journal(dict(event='start',attempt=key,key=key,reservation=5))
            store.journal(dict(event='end',attempt=key,key=key,seconds=1.,outcome='ok'))
        from leapquant.study.tasks import probe_ids
        for workload in ('math','code'):
            for item_id in probe_ids(data[workload]):
                store.put(f'grader-cost/{workload}/{item_id}',dict(workload=workload,id=item_id,whole_request_seconds=1.,status='canonical-accepted',source=data['sources']['releases'][workload]))
        result=Suite(config,store=store).estimate(data,state)
        assert result['components']['full']['strata']['9B/F/code']['batches']==95
        assert result['components']['half']['strata']['9B/F/code']['batches']==48
        for key in ('diagnostics','profiles','model_loads','theory_grid'):
            assert result['components']['half'][key]==result['components']['full'][key]>0
        assert result['seconds']['full']>result['seconds']['half']
        assert choose_tier(result['seconds'],120*3600)=='full'
        assert result['components']['full']['grading']==3834*2
        required_full=result['seconds']['full']*1.2+43200
        required_half=result['seconds']['half']*1.2+43200
        assert choose_tier(result['seconds'],required_full)== 'full'
        assert choose_tier(result['seconds'],required_half)== 'half'
        assert choose_tier(result['seconds'],required_half-1) is None
        assert store.spending()['measured_seconds']==33
        assert result['components']['full']['theory_grid']==12*2*2048/256
        events=store.events();key='pilot-theory-grid/9B/book-0/4-8/layer-0'
        # A committed cell with an unclosed attempt uses its full reservation.
        monkeypatch.setattr(store,'events',lambda:[e for e in events if not (e['event']=='end' and e['key']==key)])
        unclosed=Suite(config,store=store).estimate(data,state)
        assert unclosed['components']['full']['theory_grid']==(11+5)*2*2048/256
        assert unclosed['components']['full']['theory_grid']==unclosed['components']['half']['theory_grid']
        monkeypatch.setattr(store,'events',lambda:[e for e in events if e['key']!=key])
        with pytest.raises(ValueError,match='Missing measured theory-grid'):Suite(config,store=store).estimate(data,state)


def test_torn_journal_tail_and_budget_settings_rejected(tmp_path):
    store=Store(tmp_path)
    with store.writer():
        store.journal(dict(event='start',attempt='a',key='first',reservation=7))
        with (tmp_path/'attempts.jsonl').open('ab') as f:f.write(b'{"event":"end"')
        assert store.spending()['unclosed_conservative_seconds']==7
        store.journal(dict(event='start',attempt='b',key='second',reservation=9))
        assert store.spending()['unclosed_conservative_seconds']==16
    for changes in (dict(available_hours=True),dict(reserve_hours=float('nan')),dict(batch_size=True)):
        with pytest.raises(ValueError):replace(Config(),**changes).validate()


def test_preparation_cannot_be_enabled_by_truthy_text():
    with pytest.raises(ValueError,match='explicit booleans'):replace(Config(),prepare='false').validate()


def test_native_f_semantics_reject_old_frozen_protocol(tmp_path):
    from leapquant.study.config import protocol,candidate_pairs,ARMS
    config=Config(run_dir=str(tmp_path));store=Store(tmp_path)
    state=store.configure(config)
    semantics=protocol()['inference_semantics']
    assert 'native' in semantics['F'] and semantics['replay_control']=='FP32-reference'
    assert ARMS['9B']==('F','U','J','P','W','E') and len(candidate_pairs())==12
    for model in ('9B','0.8B'):
        assert 'FP32-reference' in error_policies(model,0) and 'F' not in error_policies(model,0)
    state['scientific']['protocol'].pop('inference_semantics');store.save(state)
    before=(tmp_path/'state.json').read_bytes()
    with pytest.raises(ValueError,match='Scientific configuration changed'):store.configure(config)
    assert (tmp_path/'state.json').read_bytes()==before
