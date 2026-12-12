import json
from pathlib import Path
from dataclasses import replace
import pytest
from leapquant.study.config import Sandbox
from leapquant.study.tasks import Evaluator,grade_math,final_answer,extract_code,_book_keys,EVALUATOR_LABEL,EVALUATOR_ENTRYPOINT


def config():return Sandbox(approved=True,image='sha256:'+'1'*64)


def test_fail_closed_limits_commands_and_mocked_launch(tmp_path):
    with pytest.raises(ValueError,match='approved'):Evaluator(Sandbox())
    for changes in (dict(image='latest'),dict(engine='host'),dict(memory_mb=0),dict(pids=0),dict(wall_seconds=0)):
        with pytest.raises(ValueError):Evaluator(replace(config(),**changes))
    calls=[]
    def launcher(argv,timeout,limit):
        calls.append(argv)
        if argv[1]=='info':return json.dumps(dict(SecurityOptions=['name=seccomp,profile=builtin'],MemoryLimit=True,PidsLimit=True,CpuCfsQuota=True,Runtimes={'runc':{}}))
        if argv[1:3]==['image','inspect']:return json.dumps([dict(Id=config().image,Config=dict(Labels={'csci5540.evaluator':EVALUATOR_LABEL},Entrypoint=EVALUATOR_ENTRYPOINT))])
        if argv[1]=='run':
            source=next(a.split('src=',1)[1].split(',dst=',1)[0] for a in argv if a.startswith('type=bind,'))
            if json.loads(Path(source).read_text()).get('preflight'):
                return json.dumps(dict(status='ready',evalplus='0.3.1',uid=65534,readonly=True,private_shm=True))
            return json.dumps(dict(status='correct',correct=True))
        if argv[1:3]==['container','ls']:return ''
        return '{}'
    evaluator=Evaluator(config(),launcher=launcher)
    assert evaluator.preflight(tmp_path/'probe.json')['image']==config().image
    result=evaluator.grade(dict(problem={'task_id':'mock'},solution='NEVER EXECUTED'),tmp_path/'input.json')
    assert result['correct']
    command=next(c for c in calls if c[1]=='run')
    for required in ('--pull=never','--init=false','--runtime=runc','--network=none','--ipc=private','--shm-size=64m','--read-only','--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges:true','--pids-limit=128','--log-driver=none'):
        assert required in command
    assert not any('docker.sock' in c or '--gpus' in c or '--privileged' in c for c in command)
    mounts=[command[i+1] for i,a in enumerate(command) if a=='--mount']
    assert len(mounts)==1 and mounts[0].endswith('dst=/input/request.json,readonly')
    assert calls[-1][1:3]==['container','ls']
    evaluator=Evaluator(config(),launcher=lambda *a: '{}')
    with pytest.raises(RuntimeError):evaluator.preflight(tmp_path/'probe.json')
    path=tmp_path/'bad,name.json';path.write_text('{}')
    with pytest.raises(ValueError):evaluator.command(path,'test')


def test_timeout_cleanup_no_host_fallback(tmp_path):
    calls=[]
    def launcher(argv,*args):
        calls.append(argv)
        if argv[1]=='run':raise TimeoutError()
        if argv[1:3]==['container','ls']:return ''
        return '{}'
    evaluator=Evaluator(config(),launcher=launcher)
    assert evaluator.grade({},tmp_path/'in.json')['status']=='timeout'
    assert calls[-1][1:3]==['container','ls'] and len(calls)==2


def test_math_parser_thinking_boxed_empty_incorrect_and_syntax_only_code():
    assert grade_math('<think>2+2=5</think>\\boxed{\\frac{1}{2}}','1/2')['correct']
    assert grade_math('The answer is $3$.','2')['status']=='incorrect'
    assert grade_math('<think>unfinished','2')['status']=='empty'
    assert grade_math('I have no answer.','2')['status']=='unparseable'
    code=extract_code('<think>secret</think>```python\ndef f(x):\n    return x+1\n```','f')
    assert 'def f' in code
    # Dangerous statements are parsed as text and never executed by extraction.
    assert isinstance(extract_code('```python\nimport os\ndef f():\n return os.system("NEVER_EXECUTE")\n```','f'),str)


def test_bounded_canonical_pg19_listing_uses_original_bucket(monkeypatch):
    import leapquant.study.tasks as module
    seen=[]
    def response(url):
        seen.append(url)
        return b'<ListBucketResult xmlns="http://doc.s3.amazonaws.com/2006-03-01"><IsTruncated>false</IsTruncated><Contents><Key>test/10146.txt</Key><ETag>x</ETag></Contents><Contents><Key>test/10321.txt</Key><ETag>y</ETag></Contents></ListBucketResult>',{}
    monkeypatch.setattr(module,'_public_json',response)
    assert [r['key'] for r in _book_keys('test',8)]==['test/10146.txt','test/10321.txt']
    assert len(seen)==1 and 'deepmind-gutenberg?' in seen[0] and 'max-keys=3' in seen[0]


def test_math_gold_latex_last_box_and_sandbox_implicit_volumes(tmp_path):
    assert grade_math('\\boxed{3} then final \\boxed{\\frac{1}{2}}',r'\frac{1}{2}')['correct']
    import leapquant.study.tasks as module
    def unsafe_image(argv,*args):
        if argv[1]=='info':return json.dumps(dict(SecurityOptions=['seccomp'],MemoryLimit=True,PidsLimit=True,CpuCfsQuota=True,Runtimes={'runc':{}}))
        return json.dumps([dict(Id=config().image,Config=dict(Labels={'csci5540.evaluator':EVALUATOR_LABEL},
            Entrypoint=EVALUATOR_ENTRYPOINT,Volumes={'/writable':{}}))])
    with pytest.raises(RuntimeError,match='implicit'):
        Evaluator(config(),launcher=unsafe_image).preflight(tmp_path/'probe.json')
    actual=tmp_path/'actual.json';actual.write_text('{}');link=tmp_path/'symlink.json';link.symlink_to(actual)
    with pytest.raises(ValueError):Evaluator(config()).command(link,'mock')


def test_approval_must_be_true_boolean():
    for value in ('false','true',1,None):
        with pytest.raises(ValueError,match='approved'):Evaluator(replace(config(),approved=value))


def test_math_parser_restores_enclosing_task_alarm_and_standard_multiple_code_blocks():
    import signal
    previous=signal.getitimer(signal.ITIMER_REAL);handler=signal.getsignal(signal.SIGALRM)
    def deadline(*args):raise AssertionError('unexpected deadline')
    try:
        signal.signal(signal.SIGALRM,deadline);signal.setitimer(signal.ITIMER_REAL,60)
        assert grade_math('\\boxed{2}','2')['correct']
        assert signal.getsignal(signal.SIGALRM) is deadline
        assert 55<signal.getitimer(signal.ITIMER_REAL)[0]<=60
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,handler)
        if previous[0]:signal.setitimer(signal.ITIMER_REAL,*previous)
    code=extract_code('```python\ndef f(x):\n    return x+1\n```\nExample:\n```python\nprint(f(1))\n```','f')
    assert 'def f' in code and 'return x+1' in code
