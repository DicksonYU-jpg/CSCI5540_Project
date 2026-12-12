"""Bounded correction regressions: mocks, random CPU models and benign helpers only."""
import copy
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import pytest
import torch
from leapquant.study.config import Config,Sandbox,error_policies
from leapquant.study.store import Store,atomic
from leapquant.study.tasks import Evaluator,EvaluatorInfrastructureError,validate_inputs,probe_ids
from leapquant.study.suite import Suite
from leapquant.study.smoke import tiny_model,TinyTokenizer
from leapquant.study.runtime import Runtime,validate_assignment


class Engine:
    """In-memory engine lifecycle. No commands are executed."""
    def __init__(self,path):
        self.path=path;self.calls=[];self.container=None;self.removal_error=None
        self.launch_error=None;self.list_error=None;self.confirm_present=False
    def __call__(self,argv,*_):
        self.calls.append(argv)
        if argv[1]=='run':
            owned=json.loads(self.path.read_text())
            assert owned['name']==argv[argv.index('--name')+1]
            assert 'csci5540.owner='+owned['marker'] in argv
            self.container=dict(Id='a'*64,Name='/'+owned['name'],Config=dict(Image=owned['image'],Labels={'csci5540.owner':owned['marker']}))
            if self.launch_error:raise self.launch_error
            return json.dumps(dict(status='correct',correct=True))
        if argv[1:3]==['container','ls']:
            if self.list_error:raise self.list_error
            return json.dumps(dict(Names=self.container['Name'][1:])) if self.container else ''
        if argv[1:3]==['container','inspect']:return json.dumps([self.container])
        if argv[1:3]==['rm','--force']:
            assert argv[-1]==self.container['Id']
            if self.removal_error:raise self.removal_error
            if not self.confirm_present:self.container=None
            return 'removed'
        raise AssertionError(argv)


def sandbox():return Sandbox(approved=True,image='sha256:'+'1'*64)


@pytest.mark.parametrize('failure',[TimeoutError('cleanup timeout'),RuntimeError('engine failed')])
def test_successful_evaluation_cleanup_failure_blocks_and_reconciles(tmp_path,failure):
    marker=tmp_path/'owned.json';engine=Engine(marker);engine.removal_error=failure
    evaluator=Evaluator(sandbox(),launcher=engine,ownership_path=marker)
    with pytest.raises(EvaluatorInfrastructureError):evaluator.grade({},tmp_path/'request.json')
    owned=json.loads(marker.read_text());assert owned['container_id']=='a'*64
    launched=sum(c[1]=='run' for c in engine.calls)
    with pytest.raises(EvaluatorInfrastructureError):evaluator.grade({},tmp_path/'request.json')
    assert sum(c[1]=='run' for c in engine.calls)==launched
    engine.removal_error=None;evaluator.reconcile()
    assert not marker.exists() and engine.container is None
    assert engine.calls[-1][1:3]==['container','ls']


def test_evaluation_timeout_is_distinct_from_cleanup_timeout_and_unknown_absence(tmp_path):
    marker=tmp_path/'owned.json';engine=Engine(marker);engine.launch_error=TimeoutError('evaluation')
    evaluator=Evaluator(sandbox(),launcher=engine,ownership_path=marker)
    assert evaluator.grade({},tmp_path/'input.json')==dict(status='timeout',correct=False)
    assert not marker.exists()
    engine.removal_error=TimeoutError('cleanup')
    with pytest.raises(EvaluatorInfrastructureError):evaluator.grade({},tmp_path/'input.json')
    engine.removal_error=None;engine.list_error=RuntimeError('daemon unavailable')
    with pytest.raises(EvaluatorInfrastructureError):evaluator.reconcile()
    assert marker.exists()
    engine.list_error=None;engine.confirm_present=True
    with pytest.raises(EvaluatorInfrastructureError):evaluator.reconcile()
    assert marker.exists()
    engine.confirm_present=False;evaluator.reconcile();assert not marker.exists()


def test_previous_host_death_marker_reconciles_only_owned_container_before_model(tmp_path):
    marker=tmp_path/'evaluator-owned.json';engine=Engine(marker)
    marker_id='2'*32;owned=dict(name='csci5540-eval-'+marker_id,marker=marker_id,image=sandbox().image)
    atomic(marker,owned)
    engine.container=dict(Id='b'*64,Name='/'+owned['name'],Config=dict(Image=owned['image'],Labels={'csci5540.owner':marker_id}))
    evaluator=Evaluator(sandbox(),launcher=engine,ownership_path=marker)
    # Fresh instance after host death uses persisted name/label, with no launcher state.
    evaluator.reconcile();assert not marker.exists() and not engine.container
    atomic(marker,owned)
    engine.container=dict(Id='c'*64,Name='/'+owned['name'],Config=dict(Image=owned['image'],Labels={'csci5540.owner':'foreign'}))
    before=len([c for c in engine.calls if c[1]=='rm'])
    with pytest.raises(EvaluatorInfrastructureError):evaluator.reconcile()
    assert len([c for c in engine.calls if c[1]=='rm'])==before and marker.exists()
    suite=Suite(Config(run_dir=str(tmp_path)),runtime_factory=lambda *_:pytest.fail('model work while cleanup uncertain'))
    suite.evaluator=evaluator
    with pytest.raises(EvaluatorInfrastructureError):suite.model('9B')
    engine.container=None;evaluator.reconcile();assert not marker.exists()


def test_supervisor_deadline_and_benign_descendant_cleanup(tmp_path):
    root=Path(__file__).resolve().parents[1];supervisor=root/'docs/evaluator/supervisor.py'
    # Only this known-benign helper and its sleeping child execute on the host.
    helper=tmp_path/'sleeping_helper.py'
    helper.write_text('import subprocess,sys,time,os\nfrom pathlib import Path\n'
        'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(10)"])\n'
        'Path(sys.argv[1]).write_text(str(os.getpid())+" "+str(p.pid))\ntime.sleep(10)\n')
    harness=tmp_path/'trusted_harness.py'
    harness.write_text('import runpy,sys\ns=runpy.run_path(sys.argv[1])\ns["protect_supervisor"]()\n'
        'raise SystemExit(s["supervise"]([sys.executable,sys.argv[2],sys.argv[3]],.3))\n')
    pidfile=tmp_path/'pids';started=time.monotonic()
    result=subprocess.run([sys.executable,str(harness),str(supervisor),str(helper),str(pidfile)],timeout=5)
    assert result.returncode==124 and time.monotonic()-started<3
    assert all(not Path(f'/proc/{pid}').exists() for pid in pidfile.read_text().split())
    spec=importlib.util.spec_from_file_location('trusted_supervisor',supervisor);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.supervise([sys.executable,'-c','pass'],1)==0
    for invalid in (True,0,float('inf'),7201):
        with pytest.raises(ValueError):module.supervise([sys.executable,'-c','pass'],invalid)


def test_host_sigterm_journals_unwinds_and_cleans_mock_container(tmp_path):
    store=Store(tmp_path);config=Config(run_dir=str(tmp_path));marker=tmp_path/'owned.json';engine=Engine(marker)
    evaluator=Evaluator(sandbox(),launcher=engine,ownership_path=marker)
    original=engine.__call__
    def launcher(argv,*args):
        result=original(argv,*args)
        if argv[1]=='run':os.kill(os.getpid(),signal.SIGTERM)
        return result
    evaluator.launcher=launcher
    with store.writer():
        with pytest.raises(InterruptedError):
            with store.attempt('benign-sigterm',config,seconds=10):evaluator.grade({},tmp_path/'request.json')
    assert not marker.exists() and engine.container is None
    assert store.events()[-1]['outcome']=='InterruptedError' and not store.spending()['unclosed_attempts']


@pytest.mark.parametrize('atol',[None,True,False,-1,float('nan'),float('inf'),'0'])
def test_atol_schema_rejected_without_execution(atol):
    from test_study_protocol import inputs
    data=inputs();data['code']['Mbpp/0']['atol']=atol
    with pytest.raises(ValueError,match='atol'):validate_inputs(data)


@pytest.mark.parametrize('field,value',[('task_id','wrong'),('entry_point','f()'),('canonical_solution',''),('base_input',[]),('plus_input',None),('base_input',[1])])
def test_consumed_code_schema_rejected(field,value):
    from test_study_protocol import inputs
    data=inputs();data['code']['Mbpp/0'][field]=value
    with pytest.raises(ValueError):validate_inputs(data)


@pytest.mark.parametrize('batch,count,sizes',[(1,2,[1,1]),(2,2,[2]),(4,2,[2]),(2,3,[2,1]),(4,5,[4,1])])
def test_pilot_actual_batches_seed_identity_and_elapsed_reconciliation(tmp_path,batch,count,sizes):
    suite=Suite(Config(run_dir=str(tmp_path)));calls=[]
    class Fake:
        def tokens(self,text):return [1,2]
        def generate(self,items,policy,**kwargs):
            calls.append(items)
            return dict(rows=items,prefill_seconds=2.,decode_seconds=3.,generation_seconds=5.,
                padded_prompt_tokens=len(items)*2,actual_cached_decode_forwards=4,
                padded_decode_token_work=len(items)*4,generated_tokens=len(items)*5,aborted=False)
    bank=[dict(id=str(i),problem='q') for i in range(count)]
    result=suite.workload_pilot(Fake(),bank,'9B','F','math',None,batch)
    assert [len(call) for call in calls]==sizes==result['physical_batch_sizes']
    assert [r['seed'] for r in result['rows']]==list(range(count))
    assert result['generation_seconds']==5*len(sizes)
    assert result['decode_seconds']==3*len(sizes) and result['padded_decode_token_work']==count*4
    assert len([e for e in suite.store.events() if e['event']=='end'])==len(sizes)
    assert suite.workload_pilot(Fake(),bank,'9B','F','math',None,batch)==result and len(calls)==len(sizes)


def test_planned_zero_pair_and_partial_cross_four_way_export(tmp_path):
    from test_study_scheduler import raw
    from leapquant.study.report import export
    store=Store(tmp_path);state=store.configure(Config(run_dir=str(tmp_path)))
    state['resolved']['quality_tasks']=[dict(model=m,arm=a,workload='math',id=i) for m in ('9B','0.8B') for a in ('F','U','J') for i in ('a','b','c')]
    store.save(state)
    for model,arm,ids in [('9B','F','abc'),('9B','U','ab'),('0.8B','F','ab'),('0.8B','U','a')]:
        store.put(f'quality/{model}/{arm}/math/batch',dict(rows=[raw(model,arm,i) for i in ids],generated_tokens=1,generation_seconds=1))
        store.put(f'grades/{model}/{arm}/math/batch',dict(rows=[raw(model,arm,i,True) for i in ids]))
    store.put('grades/9B/J/math/unmatched',dict(rows=[raw('9B','J','a',True)]))
    report=export(store)
    zero=next(r for r in report['paired'] if r['model']=='9B' and r['left']=='F' and r['right']=='J')
    assert zero['planned_common_ids']==list('abc') and zero['paired_graded_n']==0 and zero['missing_ids']==list('abc') and zero['uncertainty'] is None
    cross=next(r for r in report['cross_model'] if r['workload']=='math' and r['arm']=='U')
    four=next(r for r in report['cross_model_degradation'] if r['workload']=='math' and r['arm']=='U')
    for row in (cross,four):
        assert row['planned_common_n']==3 and row['paired_graded_ids']==['a'] and row['missing_ids']==['b','c']
        assert 'Observed' in row['interval_scope']
    assert (tmp_path/'exports/paired.csv').read_text().count('method')==6


def production_geometry(name):
    n,heads=(24,16) if name=='0.8B' else (32,32)
    types=['full_attention' if i%4==3 else 'linear_attention' for i in range(n)]
    return dict(layer_types=types,linear_layers={str(i):dict(num_value_heads=heads,key_dim=128,value_dim=128) for i,k in enumerate(types) if k=='linear_attention'})


def test_required_geometry_assignment_rejects_wrong_model_and_dimensions():
    for name in ('0.8B','9B'):
        geometry=production_geometry(name);assert validate_assignment(geometry,name) is geometry
        with pytest.raises(ValueError):validate_assignment(geometry,'9B' if name=='0.8B' else '0.8B')
        for field in ('num_value_heads','key_dim','value_dim'):
            bad=copy.deepcopy(geometry);bad['linear_layers']['0'][field]=1
            with pytest.raises(ValueError):validate_assignment(bad,name)


def tiny_wrapper():
    from transformers import Qwen3_5Config,Qwen3_5VisionConfig,Qwen3_5ForConditionalGeneration
    text=tiny_model().config
    vision=Qwen3_5VisionConfig(depth=1,hidden_size=16,intermediate_size=24,num_heads=2,patch_size=2,
        temporal_patch_size=1,spatial_merge_size=1,out_hidden_size=32,num_position_embeddings=16)
    config=Qwen3_5Config(text_config=text,vision_config=vision,image_token_id=90,video_token_id=91,vision_start_token_id=92,vision_end_token_id=93)
    config._attn_implementation='eager'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44);model=Qwen3_5ForConditionalGeneration(config).eval()
    model.generation_config.eos_token_id=[95,96];model.generation_config.pad_token_id=0
    return model


@pytest.mark.parametrize('wrapper,dtype',[(False,torch.float32),(False,torch.bfloat16),(True,torch.float32),(True,torch.bfloat16)])
def test_real_startup_gate_on_random_cpu_models_and_conditional_wrapper(wrapper,dtype):
    torch.set_num_threads(1)
    model=(tiny_wrapper() if wrapper else tiny_model()).to(dtype)
    result=Runtime(model,TinyTokenizer(),'cpu').startup_check()
    assert result['status']=='passed' and result['cached_steps']==40
    assert result['U']['quantization_boundaries']==3*3 and result['U']['decode_steps']==40
    assert (result['atol'],result['rtol'])==((1e-5,1e-5) if dtype==torch.float32 else (.05,.01))


@pytest.mark.parametrize('corruption',['offset','nonfinite'])
def test_deliberate_startup_parity_corruption_fails(corruption):
    runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu');original=runtime.model.forward
    caches=[];corrupted=[]
    def forward(*args,**kwargs):
        cache=kwargs['past_key_values']
        if all(cache is not seen for seen in caches):caches.append(cache)
        result=original(*args,**kwargs)
        if len(caches)==2:
            corrupted.append(cache)
            result.logits=result.logits+(1 if corruption=='offset' else float('nan'))
        return result
    runtime.model.forward=forward
    with pytest.raises(ValueError,match='parity|Nonfinite'):runtime.startup_check()
    assert len(caches)==2 and len(corrupted)==41
    assert all(cache is caches[1] for cache in corrupted)


def test_wrong_checkpoint_config_fails_before_tokenizer_or_weights(tmp_path,monkeypatch):
    import transformers
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(transformers.AutoConfig,'from_pretrained',lambda *a,**k:tiny_model().config)
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:pytest.fail('tokenizer/pilot reached'))
    config=Config();config.models['9B'].path=str(tmp_path);config.models['9B'].revision='declared'
    with pytest.raises(ValueError,match='geometry'):Runtime.load(config,'9B')


def test_source_identity_real_git_checkout():
    import leapquant.study.source as source
    implementation=Path(source.__file__).resolve()
    try:
        root=subprocess.check_output(['git','-C',str(implementation.parent),'rev-parse','--show-toplevel'],
            text=True,stderr=subprocess.DEVNULL,timeout=5).strip()
    except (OSError,subprocess.SubprocessError):
        pytest.skip('No discoverable Git checkout (portable archive)')
    commit=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True,timeout=5).strip()
    result=source.identity()
    assert result['verified_checkout'] is True
    assert result['commit']==commit
    # Compare the nested implementation path with Git's repository-root view.
    status=subprocess.check_output(['git','-C',root,'status','--porcelain','--untracked-files=all','--',*source.SCOPES],
        text=True,timeout=5)
    changes=[line for line in status.splitlines() if line[3:].endswith('.py')
        or line[3:] in ('pyproject.toml','MANIFEST.in','leapquant/study/example.toml','docs/evaluator/Dockerfile')]
    assert result['clean']==(not changes)
    if changes:
        with pytest.raises(ValueError,match='clean tracked'):source.identity(required=True)
    else:
        assert source.identity(required=True)==result


def test_source_revision_dirty_imported_path_and_provider_free_report(tmp_path,monkeypatch):
    import leapquant.study.source as source
    actual=source.Path(source.__file__).resolve();root=actual.parents[2]
    commit=['opaque-revision-one'];dirty=[''];tracked=[True]
    def git(argv,**kwargs):
        args=argv[3:]
        if args==['rev-parse','--show-toplevel']:return str(root)+'\n'
        if args==['rev-parse','HEAD']:return commit[0]+'\n'
        if args[0]=='ls-files':return args[-1]+'\n' if tracked[0] else ''
        if args[0]=='status':return dirty[0]
        raise AssertionError(args)
    monkeypatch.setattr(source.subprocess,'check_output',git)
    store=Store(tmp_path);state=store.configure(Config(run_dir=str(tmp_path)))
    identity=source.execution_identity(store,state);assert identity['commit']==commit[0] and identity['clean']
    state['freeze']=True
    commit[0]='opaque-revision-two'
    with pytest.raises(ValueError,match='revision'):source.execution_identity(store,state)
    commit[0]='opaque-revision-one';dirty[0]=' M leapquant/study/runtime.py\n'
    with pytest.raises(ValueError,match='clean'):source.execution_identity(store,state)
    for local in ('?? leapquant/study/operator.toml\n','?? leapquant/local.json\n'):
        dirty[0]=local;assert source.identity(required=True)['clean']
    tracked[0]=False
    with pytest.raises(ValueError,match='clean'):source.identity(required=True)
    assert source.identity()['commit'] is None
    # Report never asks for execution cleanliness and preserves the frozen provenance.
    state['freeze']=False;store.save(state)
    from leapquant.study.report import summarize
    report=summarize(store)
    assert report['execution_source']==identity and report['report_source']['verified_checkout'] is False
    assert store.state()['execution_source']==identity


def test_reference_cost_probes_are_fixed_timing_only_charged_and_missing_blocks(tmp_path,monkeypatch):
    from test_study_protocol import inputs
    import leapquant.study.suite as module
    data=inputs();now=[1000000.];store=Store(tmp_path,clock=lambda:now[0])
    config=Config(run_dir=str(tmp_path));store.configure(config);suite=Suite(config,store=store)
    monotonic=[100.]
    monkeypatch.setattr(module.time,'monotonic',lambda:monotonic[0])
    seen=[]
    def harmless_math(text,answer):
        assert text=='\\boxed{'+answer+'}';now[0]+=.2;monotonic[0]+=.2
        return dict(status='correct',correct=True)
    monkeypatch.setattr(module,'grade_math',harmless_math)
    class MockEvaluator:
        def grade(self,request,path):
            assert request.get('reference_only') is True and 'solution' not in request
            seen.append(request['problem']['task_id']);now[0]+=.3;monotonic[0]+=.3
            return dict(status='correct',correct=True)
    suite.evaluator=MockEvaluator()
    with pytest.raises(ValueError,match='Missing'):suite.grading_forecast(data)
    suite.grader_probes(data);assert seen==probe_ids(data['code'])
    assert len(seen)==8 and len(set(seen))==8
    assert store.spending()['measured_seconds']==pytest.approx(4.)
    for workload in ('math','code'):
        for item_id in probe_ids(data[workload]):
            row=store.get(f'grader-cost/{workload}/{item_id}')
            assert set(row)=={'workload','id','whole_request_seconds','status','purpose','source'}
            assert 'correct' not in row and 'quality' in row['purpose']
    costs=suite.grading_forecast(data);assert costs==pytest.approx(dict(math=.4,code=.6))
    # Completed probes resume without any further parser/container calls.
    suite.grader_probes(data);assert len(seen)==8
    from leapquant.study.report import summarize
    assert not summarize(store)['quality']
    store.path('grader-cost/code/'+seen[0]).unlink()
    with pytest.raises(ValueError,match='Missing'):suite.grading_forecast(data)


def diagnostic_book_fixture(tmp_path):
    """Actual tiny capture/replay/curve/tensors, with a shortened frozen synthetic plan."""
    from leapquant.study.replay import Trace,replay,calibrate
    from test_study_replay import capture_fixture
    store=Store(tmp_path);state=store.configure(Config(run_dir=str(tmp_path)))
    trace_path=tmp_path/'trace';capture_fixture(trace_path)
    manifest=json.loads((trace_path/'manifest.json').read_text());geometry=manifest['signature']
    # Match actual capture layer geometry and all prescribed arms, not file-existence markers.
    steps=32;state['scientific']['protocol']['error']['steps']=steps
    state['resolved']=dict(policies={'9B':{'J':{idx:dict(bits=6,window=16) for idx in geometry['linear_layers']}}},
        inputs=dict(test={'9B':['synthetic-numerical']}))
    store.put('geometry/9B',dict(signature=geometry))
    calibrated=calibrate([trace_path],geometry)
    rows=[]
    for arm in error_policies('9B',0):
        bits,window=(None,16) if arm=='FP32-reference' else (6,16) if arm=='J' else tuple(map(int,arm.split(':')))
        for idx in geometry['linear_layers']:
            curve=tmp_path/'curves'/arm.replace(':','-')/f'{idx}.jsonl';evidence=curve.with_suffix('.pt')
            result=replay(Trace(trace_path,idx,steps),bits,window,curve_path=curve,selected=int(idx)<2,evidence_path=evidence,
                theory=calibrated['layers'][idx]['theory'] if bits else None,
                curve_identity=dict(model='9B',source='synthetic-numerical',layer=idx,arm=arm))
            result['curves']=str(curve.relative_to(tmp_path))
            if result['evidence']:result['evidence']=str(evidence.relative_to(tmp_path))
            store.put(f'error/9B/book-0/{arm.replace(":","-")}/layer-{idx}',result)
            rows.append(dict(layer=idx,arm=arm,**result))
    store.put('error/9B/book-0/summary',dict(model='9B',source='synthetic-numerical',layers=rows))
    return store,state,rows


def test_diagnostic_evidence_missing_malformed_membership_and_steps(tmp_path):
    from leapquant.study.inventory import error_book_missing
    store,state,rows=diagnostic_book_fixture(tmp_path)
    assert error_book_missing(store,state,'9B',0)==[]
    row=rows[0];curve=tmp_path/row['curves'];saved=curve.read_bytes();curve.unlink()
    assert any(':curve' in item for item in error_book_missing(store,state,'9B',0))
    curve.write_bytes(saved)
    evidence=tmp_path/row['evidence'];tensor=evidence.read_bytes();evidence.write_bytes(b'invalid tensor')
    assert any(':tensor-evidence' in item for item in error_book_missing(store,state,'9B',0))
    evidence.write_bytes(tensor)
    evidence.unlink()
    assert any(':tensor-evidence' in item for item in error_book_missing(store,state,'9B',0))
    evidence.write_bytes(tensor)
    wrong=json.loads(saved.splitlines()[0]);wrong['identity']['arm']='wrong'
    curve.write_bytes(json.dumps(wrong).encode()+b'\n'+b'\n'.join(saved.splitlines()[1:])+b'\n')
    assert any(':curve' in item for item in error_book_missing(store,state,'9B',0))
    curve.write_bytes(saved.replace(b'"step": 1,',b'"step": 2,',1))
    assert any(':curve' in item for item in error_book_missing(store,state,'9B',0))
    curve.write_bytes(saved)
    summary=store.get('error/9B/book-0/summary');summary['layers'][0]['arm']='wrong'
    atomic(store.path('error/9B/book-0/summary'),summary)
    assert any('membership' in item for item in error_book_missing(store,state,'9B',0))
    summary['layers'][0]['arm']=row['arm'];summary['layers'][0]['steps']=31
    atomic(store.path('error/9B/book-0/summary'),summary)
    assert any('summary-fields/steps' in item for item in error_book_missing(store,state,'9B',0))


def test_released_trace_chunks_not_required_and_same_report_status_validation(tmp_path):
    from leapquant.study.inventory import error_book_missing,missing_inventory
    from leapquant.study.replay import release_trace
    from leapquant.study.report import summarize
    store,state,rows=diagnostic_book_fixture(tmp_path)
    release_trace(tmp_path/'trace',store.path('error/9B/book-0/summary'))
    assert error_book_missing(store,state,'9B',0)==[]
    state.update(freeze=True,tier='half',status='complete')
    state['resolved'].update(batch_size=4,quality_tasks=[]);store.save(state)
    (tmp_path/rows[0]['curves']).unlink()
    missing=missing_inventory(store,state)
    report=summarize(store)
    assert report['missing_records']==missing and not report['complete'] and report['status']=='incomplete'
    assert any(':curve' in item for item in missing)


def test_wholly_absent_f_baseline_keeps_zero_coverage_comparison(tmp_path):
    from test_study_scheduler import raw
    from leapquant.study.report import summarize
    store=Store(tmp_path);state=store.configure(Config(run_dir=str(tmp_path)))
    state['resolved']['quality_tasks']=[dict(model='9B',arm=a,workload='math',id=i) for a in ('F','J') for i in ('a','b')]
    store.save(state)
    store.put('quality/9B/J/math/batch',dict(rows=[raw('9B','J','a')],generated_tokens=1,generation_seconds=1))
    store.put('grades/9B/J/math/batch',dict(rows=[raw('9B','J','a',True)]))
    pair=summarize(store)['paired'][0]
    assert (pair['left'],pair['right'])==('F','J')
    assert pair['planned_common_ids']==['a','b'] and pair['missing_ids']==['a','b']
    assert pair['paired_graded_n']==0 and pair['uncertainty'] is None


@pytest.mark.parametrize('invalid',[True,0,-1,float('nan'),float('inf')])
def test_invalid_reference_timing_is_rejected_before_admission(tmp_path,invalid):
    from test_study_protocol import inputs
    data=inputs();suite=Suite(Config(run_dir=str(tmp_path)))
    for workload in ('math','code'):
        for item_id in probe_ids(data[workload]):
            suite.store.put(f'grader-cost/{workload}/{item_id}',dict(workload=workload,id=item_id,source=data['sources']['releases'][workload],
                status='canonical-accepted',whole_request_seconds=.1))
    key='grader-cost/math/'+probe_ids(data['math'])[0];row=suite.store.get(key)
    # JSON persistence itself rejects NaN/inf. Imported invalid timing still fails validation.
    original=suite.store.get
    suite.store.get=lambda k:dict(row,whole_request_seconds=invalid) if k==key else original(k)
    with pytest.raises(ValueError,match='timing'):suite.grading_forecast(data)


def test_forecast_caps_do_not_change_hard_execution_deadlines(tmp_path):
    from test_study_protocol import inputs
    data=inputs();suite=Suite(Config(run_dir=str(tmp_path)))
    for workload in ('math','code'):
        for item_id in probe_ids(data[workload]):
            suite.store.put(f'grader-cost/{workload}/{item_id}',dict(workload=workload,id=item_id,source=data['sources']['releases'][workload],
                status='canonical-accepted',whole_request_seconds=500.))
    assert suite.grading_forecast(data)==dict(math=20,code=240)
    marker=tmp_path/'owned.json';engine=Engine(marker);timings=[]
    def launcher(argv,timeout,limit):
        if argv[1]=='run':timings.append(timeout)
        return engine(argv,timeout,limit)
    evaluator=Evaluator(sandbox(),launcher=launcher,ownership_path=marker)
    evaluator.grade({},tmp_path/'request.json')
    assert timings==[180]
    launch=next(c for c in engine.calls if c[1]=='run');assert 'STUDY_WALL_SECONDS=180' in launch


def test_pid1_expiry_tears_down_without_child_cooperation(tmp_path,monkeypatch):
    supervisor=Path(__file__).resolve().parents[1]/'docs/evaluator/supervisor.py'
    spec=importlib.util.spec_from_file_location('trusted_pid1_fixture',supervisor)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module.os,'getpid',lambda:1)
    exited=[]
    def exit_fixture(status):
        exited.append(status);raise SystemExit(status)
    monkeypatch.setattr(module.os,'_exit',exit_fixture)
    with pytest.raises(SystemExit) as result:
        module.supervise([sys.executable,'-c','import time;time.sleep(2)'],.05)
    assert result.value.code==124 and exited==[124]


def test_provider_free_cli_report_and_status_expose_malformed_curve(tmp_path,monkeypatch,capsys):
    from leapquant.study.__main__ import main
    store,state,rows=diagnostic_book_fixture(tmp_path)
    state.update(freeze=True,tier='half',status='complete')
    state['resolved'].update(batch_size=4,quality_tasks=[]);store.save(state)
    path=tmp_path/rows[0]['curves'];lines=path.read_text().splitlines()
    line=json.loads(lines[0]);line['state_error']=None;lines[0]=json.dumps(line);path.write_text('\n'.join(lines)+'\n')
    config=tmp_path/'operator.json';config.write_text(json.dumps(dict(run_dir=str(tmp_path))))
    monkeypatch.setattr(Runtime,'load',lambda *a:pytest.fail('report loaded model'))
    monkeypatch.setattr(Evaluator,'preflight',lambda *a:pytest.fail('report launched evaluator'))
    before=(tmp_path/'state.json').read_bytes()
    assert main(['status','--config',str(config)])==0
    status=json.loads(capsys.readouterr().out)
    assert status['status']=='incomplete' and any(':curve' in key for key in status['missing_panel_records'])
    assert main(['report','--config',str(config)])==0
    capsys.readouterr()
    report=json.loads((tmp_path/'exports/report.json').read_text())
    assert not report['complete'] and any(':curve' in key for key in report['missing_records'])
    assert before==(tmp_path/'state.json').read_bytes()
