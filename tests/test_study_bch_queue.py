"""Queue safety tests use injected inventory/processes; no GPU evidence."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import runpy
import subprocess
import sys
import pytest
from leapquant.study.config import PanelConfig,Model,BCH_ARMS,BCH_SPEC
from leapquant.study import bch_queue as bq


@pytest.fixture
def queue_config(tmp_path):
    source=tmp_path/'source';source.mkdir()
    # Match deployment's isolated source and lexical symlink into the existing venv.
    (source/'.venv').symlink_to(Path.cwd()/'.venv',target_is_directory=True)
    base=source/'output';base.mkdir()
    models={k:Model(f'Qwen/Qwen3.5-{k}',str(source/'models'/k),
             'c202236235762e1c871ad0ccb60c8ee5ba337b9a' if k=='9B' else 'pinned') for k in ('9B','0.8B')}
    for model in models.values():Path(model.path).mkdir(parents=True)
    inputs=base/'inputs.json';inputs.write_text('{}')
    paths=[]
    for i,arm in enumerate(BCH_ARMS):
        c=PanelConfig(inputs=str(inputs),models=models,arms=[arm],deadline=bq.CUTOFF,
                      bch=dict(artifact=str(base/'calibration.pt'),spec=BCH_SPEC))
        p=base/f'arm-{i}.json';p.write_text(json.dumps(asdict(c)));paths.append(str(p))
    return dict(source=str(source),python=str(source/'.venv/bin/python'),root=str(base/'queue'),inputs=str(inputs),
           configs=paths,calibration_config=paths[0],artifact=str(base/'calibration.pt'),deadline=bq.CUTOFF,
           source_receipt=str(base/'source.json'),calibration_receipt=str(base/'cal.json'),canary_receipt=str(base/'can.json'))


@pytest.fixture(autouse=True)
def forbid_gpu_probe(monkeypatch):
    popen=subprocess.Popen
    def offline_popen(argv,*args,**kwargs):
        assert argv[0]!='nvidia-smi','Tests must inject GPU inventory'
        return popen(argv,*args,**kwargs)
    monkeypatch.setattr(subprocess,'Popen',offline_popen)


def set_model_paths(q,paths):
    for path in set(q['configs']+[q['calibration_config']]):
        c=json.loads(Path(path).read_text())
        for name,model_path in paths.items():c['models'][name]['path']=str(model_path)
        Path(path).write_text(json.dumps(c))


def snap(idle=True,known=True):
    return dict(known=known,devices=[dict(uuid=f'GPU-{i}',name='NVIDIA RTX PRO 6000',utilization=0,memory_mib=128,temperature=55) for i in range(4)],
                processes=[] if idle else [dict(uuid=f'GPU-{i}',pid=i+10,name='unrelated',memory_mib='80000') for i in range(4)])


class Clock:
    def __init__(self):self.now=datetime.fromisoformat('2026-12-12T12:00:00+08:00').timestamp();self.sleeps=[]
    def time(self):return self.now
    def sleep(self,n):self.sleeps.append(n);self.now+=n


class Process:
    def __init__(self,pid,code=0):self.pid,self.code=pid,code
    def poll(self):return self.code


class Runner:
    def __init__(self,codes=None):self.calls=[];self.kills=[];self.codes=codes or [0]*8
    def spawn(self,argv,env,cwd,stdout,stderr):
        self.calls.append((argv,env,cwd));return Process(100+len(self.calls),self.codes[len(self.calls)-1])
    def terminate(self,p,force=False):self.kills.append((p.pid,force));p.code=-15
    def rss_bytes(self,p):return 0
    def resources(self):return dict(available_ram_bytes=256*1024**3,owned_ram_limit_bytes=128*1024**3)


def test_busy_unknown_hot_memory_compute_query():
    assert bq.idle_uuids(snap(False))==[]
    assert bq.idle_uuids(snap(known=False))==[]
    s=snap();s['devices'][0]['temperature']=70;s['devices'][1]['memory_mib']=257
    s['devices'][2]['utilization']=3
    assert bq.idle_uuids(s)==['GPU-3']
    def bad(*a,**k):raise subprocess.CalledProcessError(1,a)
    assert bq.inventory(bad)['known'] is False
    count=0
    def unknown(*a,**k):
        nonlocal count;count+=1
        return type('Result',(),{'stdout':'GPU-1, NVIDIA RTX PRO 6000, 0, 0, 50' if count==1 else '[Not Supported]'})()
    assert bq.inventory(unknown)['known'] is False


def test_waiting_and_exact_two_admission(queue_config):
    clock=Clock();states=iter([snap(False),snap()])
    queue=bq.Queue(queue_config,probe=lambda:next(states),clock=clock.time,sleep=clock.sleep)
    queue.root.mkdir(parents=True)
    queue.admit()
    assert queue.state['selected_uuids']==['GPU-0','GPU-1'] and clock.sleeps==[60]
    logs=sorted((queue.root/'inventory').glob('*.json'))
    assert len(logs)==2 and json.loads(logs[0].read_text())['processes']


def test_sequential_workers_failure_and_deadline(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    monkeypatch.setattr(bq,'accepted_science',lambda *a:None)
    clock=Clock();runner=Runner();coverage=[]
    def cover(c,out):coverage.append(c);return dict(status='complete',tasks=628,shards=2)
    queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep,coverage=cover)
    queue.run()
    assert queue.state['status']=='COMPLETED' and len(runner.calls)==8 and len(coverage)==4
    assert [call[1]['CUDA_VISIBLE_DEVICES'] for call in runner.calls]==['GPU-0','GPU-1']*4
    assert all(call[1]['OMP_NUM_THREADS']=='4' and call[1]['HF_HUB_OFFLINE']=='1' for call in runner.calls)
    assert not runner.kills
    # Completed queue only rechecks coverage; never regenerates.
    again=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep,coverage=cover)
    again.run();assert len(runner.calls)==8


def test_failed_child_halts_and_terminates_only_owned(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    monkeypatch.setattr(bq,'accepted_science',lambda *a:None)
    runner=Runner([1,None]);clock=Clock()
    queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep)
    with pytest.raises(RuntimeError,match='Child failed'):queue.run()
    assert queue.state['status']=='FAILED' and len(runner.calls)==2
    assert all(pid in (101,102) for pid,_ in runner.kills)
    assert (queue.root/'processes'/BCH_ARMS[0]/'shard-0'/'exit.json').exists()
    with pytest.raises(RuntimeError,match='owner resolution'):queue.run()
    assert len(runner.calls)==2


def test_cutoff_never_launches(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    runner=Runner();clock=Clock();clock.now=datetime.fromisoformat(bq.CUTOFF).timestamp()
    queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep)
    with pytest.raises(TimeoutError):queue.run()
    assert queue.state['status']=='DEADLINE' and not runner.calls


def test_receipt_is_required_and_bytes_bound(queue_config):
    clock=Clock();runner=Runner();queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep)
    with pytest.raises(FileNotFoundError):queue.run()
    assert not runner.calls and queue.state['status']=='FAILED'
    source=Path(queue_config['source']);base=Path(queue_config['source_receipt']).parent
    current=base/'current.txt';snapshot=base/'accepted.txt';current.write_text('a');snapshot.write_text('a')
    evidence=base/'evidence.txt';evidence.write_text('synthetic receipt fixture')
    receipt=base/'receipt.json';receipt.write_text(json.dumps(dict(schema=1,kind='source-correctness',status='accepted',reviewer='test fixture',
        evidence=[str(evidence)],files={str(current):str(snapshot)})))
    bq.accepted_receipt(receipt,'source-correctness',[current],source)
    current.write_text('b')
    with pytest.raises(ValueError,match='bytes changed'):bq.accepted_receipt(receipt,'source-correctness',[current],source)
    receipt.write_text('{"status":"accepted"}')
    with pytest.raises(ValueError):bq.accepted_receipt(receipt,'source-correctness',[current],source)


def test_inspection_no_gpu_imports(queue_config):
    path=Path(queue_config['root']).parent/'queue.json';path.write_text(json.dumps(queue_config))
    code='import sys, runpy; module=runpy.run_path("leapquant/study/bch_queue.py"); module["main"](["inspect","--config",sys.argv[1]]); assert "torch" not in sys.modules; assert "transformers" not in sys.modules'
    result=subprocess.run([queue_config['python'],'-c',code,str(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '"launches": false' in result.stdout


def test_stop_and_config_limits(queue_config):
    q=dict(queue_config);q['configs']=q['configs'][:3]
    with pytest.raises(ValueError):bq.validate_config(q)
    q=dict(queue_config);q['deadline']='2026-12-14T00:00:00+08:00'
    with pytest.raises(ValueError):bq.validate_config(q)
    path=Path(queue_config['root']).parent/'queue.json';path.write_text(json.dumps(queue_config))
    bq.main(['stop','--config',str(path)])
    queue=bq.Queue(queue_config,clock=Clock().time)
    with pytest.raises(InterruptedError):queue.check_stop()


def test_wait_cutoff_and_two_uuid_resume_limit(queue_config):
    clock=Clock();clock.now=datetime.fromisoformat(bq.CUTOFF).timestamp()-61
    queue=bq.Queue(queue_config,probe=lambda:snap(False),clock=clock.time,sleep=clock.sleep)
    queue.root.mkdir(parents=True)
    with pytest.raises(TimeoutError):queue.admit()
    assert queue.state['status']=='WAITING_FOR_GPUS' and clock.sleeps==[60,1]
    clock=Clock();queue=bq.Queue(queue_config,probe=snap,clock=clock.time,sleep=clock.sleep)
    queue.state['selected_uuids']=['GPU-0','GPU-1','GPU-2']
    with pytest.raises(ValueError,match='Exactly two'):queue.admit()


def test_prepare_stops_for_independent_acceptance(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    runner=Runner();clock=Clock()
    queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep)
    queue.run('prepare')
    assert queue.state['status']=='PENDING_INDEPENDENT_ACCEPTANCE' and len(runner.calls)==2
    assert all(call[1]['CUDA_VISIBLE_DEVICES']=='GPU-0' for call in runner.calls)
    assert runner.calls[0][0][3]=='calibrate' and runner.calls[1][0][3]=='canary'
    assert not Path(queue_config['calibration_receipt']).exists()
    assert not Path(queue_config['canary_receipt']).exists()


def test_midrun_deadline_censors_queue_only_owned_groups(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    monkeypatch.setattr(bq,'accepted_science',lambda *a:None)
    runner=Runner([None,None]);clock=Clock();clock.now=datetime.fromisoformat(bq.CUTOFF).timestamp()-1
    queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep)
    with pytest.raises(TimeoutError):queue.run()
    assert queue.state['status']=='DEADLINE' and len(runner.calls)==2
    assert {pid for pid,_ in runner.kills}=={101,102}
    assert not queue.state['arms']


def test_model_root_and_lexical_interpreter(queue_config,tmp_path):
    q=queue_config;model_root=tmp_path/'models';model_root.mkdir()
    paths={k:model_root/name for k,name in [('9B','qwen35-9b'),('0.8B','qwen35-08b')]}
    for path in paths.values():path.mkdir()
    set_model_paths(q,paths)
    with pytest.raises(ValueError,match='checkpoint base'):bq.validate_config(q)
    q['model_root']=str(model_root)
    assert bq.validate_config(q) is q
    assert q['python']==str(Path(q['source'])/'.venv/bin/python')
    assert not Path(q['python']).resolve().is_relative_to(Path(q['source']))
    assert sorted(p.name for p in model_root.iterdir())==['qwen35-08b','qwen35-9b']
    assert all(not list(p.iterdir()) for p in paths.values())


@pytest.mark.parametrize('bad_root',['relative','missing','file'])
def test_invalid_model_root(queue_config,tmp_path,bad_root):
    path=tmp_path/bad_root
    if bad_root=='file':path.write_text('not a directory')
    queue_config['model_root']='models' if bad_root=='relative' else str(path)
    with pytest.raises(ValueError,match='absolute existing directory'):bq.validate_config(queue_config)


@pytest.mark.parametrize('declared',[False,True])
@pytest.mark.parametrize('bad_path',['relative','missing','file','symlink_escape','outside'])
def test_model_directory_containment(queue_config,tmp_path,declared,bad_path):
    source=Path(queue_config['source']);base=source
    if declared:
        base=tmp_path/'models';base.mkdir();queue_config['model_root']=str(base)
        valid=base/'valid';valid.mkdir()
        set_model_paths(queue_config,{'9B':valid,'0.8B':valid})
    bad=base/'bad'
    outside=tmp_path/'outside';outside.mkdir()
    if bad_path=='file':bad.write_text('not a checkpoint directory')
    elif bad_path=='symlink_escape':bad.symlink_to(outside,target_is_directory=True)
    elif bad_path=='outside':bad=outside
    elif bad_path=='relative':bad=Path('models/9B')
    set_model_paths(queue_config,{'9B':bad})
    with pytest.raises(ValueError,match='checkpoint base'):bq.validate_config(queue_config)


@pytest.mark.parametrize('key',['root','inputs','configs','calibration_config','artifact',
                               'source_receipt','calibration_receipt','canary_receipt'])
@pytest.mark.parametrize('symlink',[False,True])
def test_model_root_never_extends_queue_paths(queue_config,tmp_path,key,symlink):
    model_root=tmp_path/'models';model_root.mkdir();queue_config['model_root']=str(model_root)
    valid=model_root/'checkpoint';valid.mkdir()
    set_model_paths(queue_config,{'9B':valid,'0.8B':valid})
    path=model_root/'queue-owned'
    if symlink:
        link=Path(queue_config['source'])/'output'/'escape'
        link.symlink_to(model_root,target_is_directory=True);path=link/'queue-owned'
    queue_config[key]=[str(path)]+queue_config['configs'][1:] if key=='configs' else str(path)
    with pytest.raises(ValueError,match='inside project source'):bq.validate_config(queue_config)


@pytest.mark.parametrize('field',['evidence','current','snapshot'])
def test_model_root_never_extends_acceptance_paths(queue_config,tmp_path,field):
    model_root=tmp_path/'models';model_root.mkdir();queue_config['model_root']=str(model_root)
    source=Path(queue_config['source']);base=source/'output'
    paths={name:(model_root if name==field else base)/name for name in ('evidence','current','snapshot')}
    for path in paths.values():path.write_text('same fixture bytes')
    receipt=base/'receipt.json'
    receipt.write_text(json.dumps(dict(schema=1,kind='source-correctness',status='accepted',reviewer='fixture',
        evidence=[str(paths['evidence'])],files={str(paths['current']):str(paths['snapshot'])})))
    with pytest.raises(ValueError,match='inside project source'):
        bq.accepted_receipt(receipt,'source-correctness',[paths['current']],source)


def test_sign_rng_metadata_exact():
    assert BCH_SPEC['sign_rng']=='CPU torch.Generator seed=5540+1000003*layer; key then value randint(0,2)*2-1'


@pytest.mark.parametrize('direct',[False,True])
@pytest.mark.parametrize('math_count,code_count',[(250,378),(249,378),(250,377),(251,378),(250,379)])
def test_coverage_requires_exact_per_arm_counts(queue_config,monkeypatch,direct,math_count,code_count):
    arm=BCH_ARMS[0];output=Path(queue_config['root'])/'arms'/arm;output.mkdir(parents=True)
    summary=dict(generation_complete=True,reconciliation_issues=[],
                 worker_states={'0':'generation_complete','1':'generation_complete'},
                 per_arm={arm:dict(counts=dict(math=dict(completed=math_count),code=dict(completed=code_count)))})
    if direct:
        module=runpy.run_path(str(Path(bq.__file__)))
        queue=module['Queue'](queue_config)
        def summarize_child(argv,**kwargs):
            assert argv==[queue_config['python'],'-m','leapquant.study.native_baseline','summarize',
                          '--config',queue_config['configs'][0],'--output',str(output),'--shard-count','2']
            assert kwargs['cwd']==Path(queue_config['source'])
            assert kwargs['env']['HF_HUB_OFFLINE']=='1' and kwargs['env']['TRANSFORMERS_OFFLINE']=='1'
            (output/'summary.json').write_text(json.dumps(summary))
            return subprocess.CompletedProcess(argv,0)
        monkeypatch.setattr(subprocess,'run',summarize_child)
    else:
        from leapquant.study import native_baseline as nb
        monkeypatch.setattr(nb,'summarize',lambda *args:summary)
        monkeypatch.setattr(nb,'shard_status',lambda *args:'generation_complete')
        queue=bq.Queue(queue_config)
    if (math_count,code_count)==(250,378):
        assert queue._coverage(queue_config['configs'][0],output)==dict(status='complete',tasks=628,shards=2)
    else:
        with pytest.raises(RuntimeError,match='Incomplete canonical arm membership'):
            queue._coverage(queue_config['configs'][0],output)
        assert not (output/'queue-coverage.json').exists()


@pytest.mark.parametrize('failure',['hot','unknown','refused','probe_timeout','missing','nan'])
def test_running_health_failure_is_resource_only_owned_groups(queue_config,monkeypatch,failure):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    monkeypatch.setattr(bq,'accepted_science',lambda *a:None)
    runner=Runner([None,None]);clock=Clock();times=[];cover=[]
    def probe():
        if not runner.calls:return snap()
        times.append(clock.time())
        # Our busy GPUs and unrelated hot GPUs must pass the first check.
        health=snap(False)
        for device in health['devices']:
            device.update(utilization=100,memory_mib=80000,temperature=69.9 if device['uuid'] in ('GPU-0','GPU-1') else 95)
        if len(times)==1:return health
        if failure=='hot':health['devices'][0]['temperature']=70
        elif failure=='unknown':health.update(known=False,reason='unsupported compute query')
        elif failure=='refused':raise OSError('probe refused')
        elif failure=='probe_timeout':raise subprocess.TimeoutExpired('injected probe',15)
        elif failure=='missing':health['devices']=health['devices'][1:]
        else:health['devices'][0]['temperature']=float('nan')
        return health
    queue=bq.Queue(queue_config,probe=probe,runner=runner,clock=clock.time,sleep=clock.sleep,
                   coverage=lambda *args:cover.append(args))
    with pytest.raises(bq.ResourceFailure,match='resource failure'):queue.run()
    assert times[1]-times[0]==30 and len(times)==2
    assert queue.state['status']=='FAILED' and queue.state['failure_kind']=='resource'
    assert not queue.state['arms'] and not cover and len(runner.calls)==2
    saved=json.loads((queue.root/'state.json').read_text())
    assert saved['failure_kind']=='resource' and 'ResourceFailure' in saved['reason']
    assert {pid for pid,_ in runner.kills}=={101,102}
    assert all(pid not in (10,11,12,13) for pid,_ in runner.kills)
    assert all((directory/'terminal.json').exists() for _,directory in queue.children)
    with pytest.raises(RuntimeError,match='owner resolution'):queue.run()
    assert len(runner.calls)==2


def test_running_health_probe_duration_within_interval(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    monkeypatch.setattr(bq,'accepted_science',lambda *a:None)
    runner=Runner([None,None]);clock=Clock();times=[]
    def probe():
        if not runner.calls:return snap()
        times.append(clock.time())
        if len(times)==2:return snap(known=False)
        clock.sleep(30)  # Existing inventory bounds two queries to 15 seconds each.
        return snap(False)
    queue=bq.Queue(queue_config,probe=probe,runner=runner,clock=clock.time,sleep=clock.sleep)
    with pytest.raises(bq.ResourceFailure):queue.run()
    assert times[1]-times[0]==30


def test_owned_ram_guard_preserved(queue_config,monkeypatch):
    monkeypatch.setattr(bq.Queue,'source_acceptance',lambda s:None)
    monkeypatch.setattr(bq,'accepted_science',lambda *a:None)
    runner=Runner([None,None]);clock=Clock()
    monkeypatch.setattr(runner,'rss_bytes',lambda *args:128*1024**3+1)
    queue=bq.Queue(queue_config,probe=snap,runner=runner,clock=clock.time,sleep=clock.sleep)
    with pytest.raises(MemoryError,match='128GiB'):queue.run()
    assert queue.state['status']=='FAILED' and not queue.state['arms']
    assert {pid for pid,_ in runner.kills}=={101,102}
