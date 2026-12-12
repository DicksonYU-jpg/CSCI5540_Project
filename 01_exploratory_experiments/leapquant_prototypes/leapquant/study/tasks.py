"""Explicit public-source preparation, safe extraction and isolated code grading."""
from dataclasses import asdict
import importlib.metadata
from functools import wraps
import json
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from .store import atomic,BudgetStop

SOURCE_RELEASES=dict(math='HuggingFaceH4/MATH-500:test',code='EvalPlus0.3.1:mbpp:v0.2.0:noextreme=False',
    pg19='GCS:deepmind-gutenberg',reasoning='openai/gsm8k:main:train',development='google-research-datasets/mbpp:full:train')


def probe_ids(items):
    ids=sorted(items)
    if len(ids)<8:raise ValueError('Eight canonical IDs required for grader timing')
    return [ids[i*(len(ids)-1)//7] for i in range(8)]


def fixed_source(data,model):
    block=data['tokens'][model]
    for stream in block['test']:
        if len(stream['tokens'])>=8448:return stream
    extra=block.get('extra_fixed_work')
    if extra and len(extra['tokens'])>=8448:return extra
    raise ValueError('Need a sufficiently long held-out PG19 book for fixed work')


def final_answer(text):
    if '</think>' in text:return text.rsplit('</think>',1)[1].strip()
    if '<think>' in text:return ''
    return text.strip()


def extract_code(text,entry_point):
    """Syntactic only. EvalPlus sanitizer executes no candidate statements."""
    # Import only the pure syntax extractor, never evaluate.py on the host.
    from evalplus.sanitize import sanitize
    return sanitize(final_answer(text),entry_point)


def _preserve_alarm(function):
    """math-verify's parser alarm must not cancel the enclosing task deadline."""
    @wraps(function)
    def wrapped(*args,**kwargs):
        import signal
        previous=signal.getitimer(signal.ITIMER_REAL);handler=signal.getsignal(signal.SIGALRM)
        start=time.monotonic()
        try:return function(*args,**kwargs)
        finally:
            signal.signal(signal.SIGALRM,handler)
            if previous[0]>0:
                signal.setitimer(signal.ITIMER_REAL,max(1e-6,previous[0]-(time.monotonic()-start)),previous[1])
    return wrapped


@_preserve_alarm
def grade_math(text,answer):
    if importlib.metadata.version('math-verify')!='0.9.0':raise RuntimeError('Require math-verify0.9.0')
    from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
    final=final_answer(text)
    if not final:return dict(status='empty',correct=False)
    # Explicitly prefer the last complete boxed final answer after thinking.
    boxed=final.rfind('\\boxed{')
    if boxed>=0:
        depth=1;end=boxed+7
        while end<len(final) and depth:
            if final[end]=='{':depth+=1
            elif final[end]=='}':depth-=1
            end+=1
        if depth==0:final=final[boxed:end]
    try:
        config=[LatexExtractionConfig(boxed_match_priority=0),ExprExtractionConfig()]
        gold=parse('\\boxed{'+str(answer)+'}',extraction_config=config,fallback_mode='no_fallback',parsing_timeout=5,raise_on_error=True)
        pred=parse(final,extraction_config=config,fallback_mode='no_fallback',parsing_timeout=5,raise_on_error=True)
        if not gold:raise ValueError('Unparseable canonical MATH answer')
        if not pred:return dict(status='unparseable',correct=False)
        correct=bool(verify(gold,pred,timeout_seconds=5,raise_on_error=True))
        return dict(status='correct' if correct else 'incorrect',correct=correct)
    except BudgetStop:raise
    except Exception as e:
        if 'timeout' in type(e).__name__.lower() or 'timeout' in str(e).lower():
            return dict(status='timeout',correct=False)
        if isinstance(e,ValueError) and 'canonical' in str(e):raise
        return dict(status='unparseable',correct=False,error=type(e).__name__)


def bounded_process(argv,timeout,limit):
    """No shell; bounded stdout+stderr, process group killed on every failure."""
    import signal
    p=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    selector=selectors.DefaultSelector()
    for f in (p.stdout,p.stderr):selector.register(f,selectors.EVENT_READ)
    data={p.stdout:bytearray(),p.stderr:bytearray()};end=time.monotonic()+timeout
    try:
        while selector.get_map():
            if time.monotonic()>=end:raise TimeoutError('Evaluator wall timeout')
            for key,_ in selector.select(min(.2,max(0,end-time.monotonic()))):
                chunk=os.read(key.fileobj.fileno(),65536)
                if not chunk:selector.unregister(key.fileobj);continue
                data[key.fileobj].extend(chunk)
                if sum(map(len,data.values()))>limit:raise RuntimeError('Evaluator output limit')
        p.wait(timeout=max(.01,end-time.monotonic()))
        if p.returncode==124 and argv[:2]==['docker','run']:raise TimeoutError('Independent container request deadline')
        if p.returncode:raise RuntimeError('Evaluator command failed: '+bytes(data[p.stderr])[:1024].decode(errors='replace'))
        return bytes(data[p.stdout]).decode()
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
        selector.close();p.stdout.close();p.stderr.close()


CLEANUP_SECONDS = 60
EVALUATOR_LABEL = 'evalplus-0.3.1-supervised-v3'
EVALUATOR_ENTRYPOINT = ['python', '-I', '/opt/study/supervisor.py']

class EvaluationTimeout(TimeoutError): pass
class EvaluatorInfrastructureError(RuntimeError): pass


class Evaluator:
    def __init__(self,config,*,launcher=bounded_process,ownership_path=None):
        self.config=config;self.launcher=launcher
        self.ownership_path=Path(ownership_path) if ownership_path else None
        if config.approved is not True:raise ValueError('Operator-approved isolated evaluator is required')
        if config.engine!='docker' or not re.fullmatch(r'(?:[\w./:-]+@)?sha256:[0-9a-f]{64}',config.image):
            raise ValueError('Use an existing immutable Docker image ID/digest')
        for key in ('cpus','memory_mb','pids','scratch_mb','wall_seconds','output_bytes'):
            value=getattr(config,key)
            if type(value) not in (int,float) or not 0<value<float('inf'):raise ValueError('Missing evaluator resource limit')
        if config.wall_seconds>7200:raise ValueError('Supervisor maximum wall deadline is7200s')
        if any(type(getattr(config,key)) is not int for key in ('memory_mb','pids','scratch_mb','wall_seconds','output_bytes')):
            raise ValueError('Evaluator integer resource limits required')

    def preflight(self,path):
        self._ownership(path);self.reconcile()
        info=json.loads(self.launcher(['docker','info','--format','{{json .}}'],15,1048576))
        if not any('seccomp' in x for x in info.get('SecurityOptions',[])):
            raise RuntimeError('Docker seccomp support required')
        if not all(info.get(k) for k in ('MemoryLimit','PidsLimit','CpuCfsQuota')):
            raise RuntimeError('Docker cgroup memory/PID/CPU limits required')
        if 'runc' not in info.get('Runtimes',{}):raise RuntimeError('CPU-only runc evaluator runtime required')
        image=json.loads(self.launcher(['docker','image','inspect',self.config.image],15,1048576))[0]
        cfg=image['Config']
        if cfg.get('Labels',{}).get('csci5540.evaluator')!=EVALUATOR_LABEL or cfg.get('Entrypoint')!=EVALUATOR_ENTRYPOINT:
            raise RuntimeError('Unrecognized trusted evaluator image')
        if cfg.get('Volumes') or cfg.get('Healthcheck') or cfg.get('Cmd'):
            raise RuntimeError('Evaluator image must have no implicit volumes, health checks or command')
        probe=self._launch(dict(preflight=True),path,timeout=min(30,self.config.wall_seconds))
        if probe!=dict(status='ready',evalplus='0.3.1',uid=65534,readonly=True,private_shm=True):
            raise RuntimeError('Isolated evaluator capability self-test failed')
        return dict(image=image['Id'],isolation=asdict(self.config),daemon_security=info['SecurityOptions'],probe=probe)

    def command(self,path,name,marker=None,timeout=None):
        original=Path(path).absolute();path=original.resolve()
        if path!=original or not path.is_file() or any(c in str(path) for c in (',','\n',':')):
            raise ValueError('Unsafe evaluator input mount')
        c=self.config
        return ['docker','run','--name',name,'--label',f'csci5540.owner={marker or name}',
            '--env',f'STUDY_WALL_SECONDS={timeout or c.wall_seconds}','--pull=never','--init=false','--runtime=runc','--network=none','--ipc=private','--shm-size=64m',
            '--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges:true',
            '--read-only','--log-driver=none',f'--cpus={c.cpus}',f'--memory={c.memory_mb}m',
            f'--memory-swap={c.memory_mb}m',f'--pids-limit={c.pids}',
            '--ulimit','nofile=256:256','--ulimit','core=0:0',
            '--tmpfs',f'/tmp:rw,noexec,nosuid,nodev,size={c.scratch_mb}m,mode=1777',
            '--mount',f'type=bind,src={path},dst=/input/request.json,readonly',
            '--env','HOME=/tmp','--env','XDG_CACHE_HOME=/tmp/cache',
            '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void',
            '--env','PYTHONHASHSEED=0','--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1',self.config.image]

    def _ownership(self,path):
        if self.ownership_path is None:
            self.ownership_path=Path(path).resolve().parent/'evaluator-owned.json'
        return self.ownership_path

    def reconcile(self):
        """Unknown engine state retains ownership and blocks every subsequent stage."""
        path=self.ownership_path
        if path is None or not path.exists():return
        from .store import read
        owned=read(path)
        name=owned.get('name','');marker=owned.get('marker','')
        if (not re.fullmatch(r'csci5540-eval-[0-9a-f]{32}',name)
                or name!='csci5540-eval-'+marker or owned.get('image')!=self.config.image):
            raise EvaluatorInfrastructureError('Invalid or conflicting local evaluator ownership')
        def present():
            output=self.launcher(['docker','container','ls','--all','--no-trunc',
                '--filter','name=^/'+name+'$','--format','{{json .}}'],15,65536)
            rows=[json.loads(line) for line in output.splitlines() if line.strip()]
            if any(r.get('Names')!=name for r in rows) or len(rows)>1:
                raise ValueError('Unrecognized container listing; absence unknown')
            return rows
        try:
            rows=present()
            if rows:
                container=json.loads(self.launcher(['docker','container','inspect',name],15,65536))[0]
                identity=container['Id']
                if (container.get('Name')!='/'+name
                        or container.get('Config',{}).get('Labels',{}).get('csci5540.owner')!=marker
                        or container['Config'].get('Image')!=owned['image']
                        or (owned.get('container_id') and owned['container_id']!=identity)):
                    raise ValueError('Container is not attributable to this ownership marker')
                owned['container_id']=identity;atomic(path,owned)
                self.launcher(['docker','rm','--force',identity],15,65536)
                if present():raise ValueError('Container removal was not confirmed')
            # A successful exact-name listing proves absence, including never-created containers.
            path.unlink()
            fd=os.open(path.parent,os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        except BaseException as error:
            raise EvaluatorInfrastructureError('Owned evaluator cleanup/absence uncertain; reconcile '+name) from error

    def _launch(self,request,path,timeout=None):
        import signal
        path=Path(path);self._ownership(path);self.reconcile()
        atomic(path,request);path.chmod(0o444)
        marker=uuid.uuid4().hex;name='csci5540-eval-'+marker
        command=self.command(path,name,marker,timeout)
        # Durable local ownership precedes the first engine launch, including host death in launch.
        atomic(self.ownership_path,dict(name=name,marker=marker,image=self.config.image))
        try:
            try:
                text=self.launcher(command,timeout or self.config.wall_seconds,self.config.output_bytes)
            except TimeoutError as error:
                raise EvaluationTimeout('Evaluation request wall timeout') from error
            return json.loads(text)
        finally:
            # An outer attempt alarm must not interrupt bounded reconciliation. Its elapsed
            # reservation is still charged; no new evaluation/model work can start with a marker.
            previous=signal.getitimer(signal.ITIMER_REAL);started=time.monotonic();cleanup_failed=False
            signal.setitimer(signal.ITIMER_REAL,0)
            try:self.reconcile()
            except BaseException:
                cleanup_failed=True
                raise
            finally:
                remaining=previous[0]-(time.monotonic()-started)
                if previous[0] and remaining>0:signal.setitimer(signal.ITIMER_REAL,remaining,previous[1])
                elif previous[0] and not cleanup_failed:raise BudgetStop('Attempt deadline elapsed during confirmed evaluator cleanup')

    def grade(self,request,path):
        try:result=self._launch(request,path)
        except EvaluationTimeout:return dict(status='timeout',correct=False)
        if result.get('status') not in ('correct','incorrect','timeout','execution_failure') or type(result.get('correct')) is not bool:
            raise ValueError('Invalid sandbox response')
        if result['correct']!=(result['status']=='correct'):raise ValueError('Inconsistent sandbox correctness/status')
        return result


def prompt(item,workload):
    if workload=='math':return item['problem']+'\nPlease reason carefully and put the final answer in \\boxed{}.'
    return item['prompt'].strip()+'\n'


MBPP_INPUT_ENCODING = 'mbpp-json-v1'
MBPP_FLOAT_TAG = '__mbpp_nonfinite__'


def _mbpp_json_value(value,*,encode=False,tagged=False):
    """Normalize official codec containers; reserve tags only for nonfinite floats."""
    if type(value) is float:
        if math.isfinite(value):return value
        if encode:return {MBPP_FLOAT_TAG:'nan' if math.isnan(value) else '+inf' if value>0 else '-inf'}
        raise ValueError('MBPP+ nonfinite input requires encoding')
    if value is None or type(value) in (str,int,bool):return value
    if isinstance(value,list) or (encode and isinstance(value,tuple)):
        return [_mbpp_json_value(x,encode=encode,tagged=tagged) for x in value]
    if isinstance(value,dict):
        if MBPP_FLOAT_TAG in value:
            if (encode or not tagged or set(value)!={MBPP_FLOAT_TAG}
                    or type(value[MBPP_FLOAT_TAG]) is not str or value[MBPP_FLOAT_TAG] not in ('nan','+inf','-inf')):
                raise ValueError('MBPP+ reserved or malformed nonfinite tag')
            return value
        if not all(isinstance(k,str) for k in value):raise ValueError('MBPP+ input object keys must be strings')
        return {k:_mbpp_json_value(v,encode=encode,tagged=tagged) for k,v in value.items()}
    raise ValueError('MBPP+ input must contain JSON values')


def encode_mbpp_problem(item):
    """Official serialization followed by strict-JSON transport encoding, without execution."""
    from evalplus.data.mbpp import mbpp_serialize_inputs
    if 'input_encoding' in item:raise ValueError('MBPP+ problem is already encoded')
    result=dict(item,input_encoding=MBPP_INPUT_ENCODING)
    for field in ('base_input','plus_input'):
        result[field]=_mbpp_json_value(mbpp_serialize_inputs(item['task_id'],item[field]),encode=True)
    return result


def validate_code_problem(identity,item):
    if (not isinstance(identity,str) or not re.fullmatch(r'Mbpp/[0-9]+',identity)
            or not isinstance(item,dict) or item.get('task_id')!=identity
            or not all(isinstance(item.get(k),str) and item[k].strip() for k in ('prompt','canonical_solution','entry_point'))
            or not item['entry_point'].isidentifier()
            or not all((isinstance(item.get(k),list) and all(isinstance(x,list) for x in item[k]))
                       or (k=='plus_input' and isinstance(item.get(k),dict) and not item[k])
                       for k in ('base_input','plus_input'))
            or not item['base_input']):
        raise ValueError('Exact MBPP+ task ID, entrypoint, reference and base/plus input fields required')
    if 'input_encoding' in item and item['input_encoding']!=MBPP_INPUT_ENCODING:
        raise ValueError('Unknown MBPP+ input encoding')
    for field in ('base_input','plus_input'):
        _mbpp_json_value(item[field],tagged='input_encoding' in item)
    atol=item.get('atol')
    if type(atol) not in (int,float) or not math.isfinite(atol) or atol<0:
        raise ValueError('MBPP+ atol must be a finite nonnegative number')


MGSM_REVISION = '452a21ad3dae5668c06ceeac21ff073e1e40f9be'
MGSM_SOURCE = dict(
    url=f'https://raw.githubusercontent.com/google-research/url-nlp/{MGSM_REVISION}/mgsm/mgsm_en.tsv',
    revision=MGSM_REVISION, language='en', count=250,
    selection='published MGSM English split, first250 official GSM8K test items')


def validate_inputs(data, benchmark='math500'):
    releases = SOURCE_RELEASES if benchmark == 'math500' else dict(SOURCE_RELEASES, math='google-research/url-nlp:mgsm:en')
    if benchmark not in ('math500', 'mgsm_en'):
        raise ValueError('Unknown math benchmark')
    if data.get('sources',{}).get('releases')!=releases:raise ValueError('Prepared source release identities differ')
    if not all(data['sources'].get('revisions',{}).get(name) for name in ('HuggingFaceH4/MATH-500','openai/gsm8k','google-research-datasets/mbpp')):
        raise ValueError('Resolved dataset revisions required')
    count = 500 if benchmark == 'math500' else 250
    if len(data.get('math',{}))!=count or len(data.get('code',{}))!=378:raise ValueError(f'Exact {count}/378 input counts required')
    if benchmark == 'mgsm_en':
        if (data['sources'].get('mgsm') != MGSM_SOURCE
                or data['sources']['revisions'].get('google-research/url-nlp') != MGSM_REVISION):
            raise ValueError('Pinned MGSM English source provenance required')
        if set(data['math']) != {f'MGSM/en/{i:03}' for i in range(250)}:
            raise ValueError('Exact MGSM English IDs required')
        for i in range(250):
            if data['math'][f'MGSM/en/{i:03}'].get('source_id') != str(i):
                raise ValueError('MGSM source_id mapping differs')
    for item in data['math'].values():
        if not all(isinstance(item.get(k),str) and item[k].strip() for k in ('problem','answer')):
            raise ValueError('Math problem and canonical answer required')
    for identity,item in data['code'].items():
        validate_code_problem(identity,item)
    if len(data.get('dev',[]))!=20:raise ValueError('Development bank must contain20 items')
    mathdev=[d for d in data['dev'] if d['workload']=='math'];codedev=[d for d in data['dev'] if d['workload']=='code']
    if len(mathdev)!=10 or len(codedev)!=10:raise ValueError('Development requires ten of each workload')
    if set(str(d['source_id']) for d in codedev)&set(k.split('/')[-1] for k in data['code']):
        raise ValueError('Development/evaluation MBPP overlap')
    reserved=[str(d['source_id']) for d in mathdev]
    if reserved!=[str(i) for i in range(10)]:raise ValueError('First10 canonical GSM8K train IDs must be reserved')
    books={b['id']:b for b in data['sources'].get('books',[])}
    for model in ('9B','0.8B'):
        block=data.get('tokens',{}).get(model,{})
        cal=block.get('calibration',[]);test=block.get('test',[])
        if len(cal)!=8 or len(test)!=8:raise ValueError('Need eight calibration and eight test streams per tokenizer')
        if len([s for s in cal if s['kind']=='natural'])!=4 or len([s for s in cal if s['kind']=='reasoning'])!=4:
            raise ValueError('Require four natural/four reasoning calibration excerpts')
        if len({s['id'] for s in cal})!=8 or len({s['id'] for s in test})!=8:raise ValueError('Distinct source streams required')
        if any(not s['id'].startswith('pg19:train/') for s in cal if s['kind']=='natural') or any(not s['id'].startswith('pg19:test/') for s in test):
            raise ValueError('Natural calibration must use TRAIN and error streams must use TEST')
        if set(s['id'] for s in cal)&set(s['id'] for s in test):raise ValueError('Calibration/test source overlap')
        for s in cal:
            if len(s['tokens'])!=2080:raise ValueError('Calibration needs32+2048 tokens without shortfall')
            if s['kind']=='reasoning' and (not s.get('constituents') or any(str(x['id']) in reserved for x in s['constituents'])):
                raise ValueError('Reasoning constituents missing or overlap development')
        for s in [s for s in cal if s['kind']=='natural']+test+[fixed_source(data,model)]:
            source=books.get(s['id'],{})
            if not source.get('key') or not source.get('generation') or not source.get('etag'):
                raise ValueError('PG19 GCS key/generation/etag identities required')
        if any(len(s['tokens'])<8224 for s in test):
            raise ValueError('Test needs32+8192 and fixed-work needs8192+256 tokens')
        fixed_source(data,model)
    if [s['id'] for s in data['tokens']['9B']['test']] != [s['id'] for s in data['tokens']['0.8B']['test']]:
        raise ValueError('Both models must use same test books')
    return data


def _public_json(url):
    with urllib.request.urlopen(url,timeout=30) as r:
        content=r.read(33554433)
        if len(content)>33554432:raise ValueError('Source response exceeds32MiB')
        return content,r.headers


def _book_keys(split,max_books):
    token=None;seen=0
    while seen<max_books:
        query=dict(prefix=split+'/',**{'max-keys':min(3,max_books-seen)})
        if token:query['marker']=token
        raw,_=_public_json('https://storage.googleapis.com/deepmind-gutenberg?'+urllib.parse.urlencode(query))
        root=ET.fromstring(raw);ns={'s':'http://doc.s3.amazonaws.com/2006-03-01'}
        rows=root.findall('s:Contents',ns)
        if not rows:return
        for row in rows:
            key=row.findtext('s:Key',namespaces=ns);seen+=1;token=key
            if key.endswith('.txt'):
                yield dict(key=key,etag=row.findtext('s:ETag',namespaces=ns),generation=None)
        if root.findtext('s:IsTruncated',namespaces=ns)!='true':return


def pack_reasoning(rows,tokenizer):
    bank=[];offsets=[]
    for idx,row in enumerate(rows):
        if idx<10:continue
        ids=tokenizer.encode(row['question']+'\n'+row['answer']+'\n',add_special_tokens=False)
        begin=len(bank);bank.extend(ids);offsets.append((str(idx),begin,len(bank)))
        if len(bank)>=4*2080:break
    if len(bank)<4*2080:raise ValueError('Not enough GSM8K training tokens')
    out=[]
    for i in range(4):
        start=i*2080;end=start+2080
        constituents=[dict(id=idx,start_token=max(start,a)-a,end_token=min(end,b)-a)
                      for idx,a,b in offsets if a<end and b>start]
        out.append(dict(id=f'gsm8k:train:packed:{i}',kind='reasoning',tokens=bank[start:end],constituents=constituents))
    return out


def prepare(config,tokenizers):
    """Only called with explicit preparation enabled. No checkpoint download."""
    if config.prepare is not True:raise ValueError('Preparation must be explicitly enabled')
    if any(not spec.path or not Path(spec.path).is_dir() or not spec.revision for spec in config.models.values()):
        raise ValueError('Preparation needs provisioned local tokenizers and resolved model revisions')
    if importlib.metadata.version('evalplus')!='0.3.1':raise RuntimeError('Require EvalPlus0.3.1')
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from evalplus.data import get_mbpp_plus
    from evalplus.data.mbpp import MBPP_OVERRIDE_PATH
    if MBPP_OVERRIDE_PATH:
        raise ValueError('Pinned preparation rejects implicit MBPP_OVERRIDE_PATH; use an explicit prepared manifest with source identities')
    api=HfApi(token=False)
    revisions={name:api.dataset_info(name,token=False).sha for name in
               ('HuggingFaceH4/MATH-500','openai/gsm8k','google-research-datasets/mbpp')}
    math=load_dataset('HuggingFaceH4/MATH-500',split='test',revision=revisions['HuggingFaceH4/MATH-500'],token=False)
    gsm=load_dataset('openai/gsm8k','main',split='train',revision=revisions['openai/gsm8k'],token=False)
    devcode=load_dataset('google-research-datasets/mbpp','full',split='train',revision=revisions['google-research-datasets/mbpp'],token=False)
    code=get_mbpp_plus(version='v0.2.0',noextreme=False)
    if len(code)!=378:raise ValueError('Expected sanitized MBPP+378 tasks')
    code={identity:encode_mbpp_problem(task) for identity,task in code.items()}
    evaluation_ids={str(k).split('/')[-1] for k in code}
    dev=[dict(id=f'gsm8k/train/{i}',source_id=str(i),workload='math',problem=gsm[i]['question']) for i in range(10)]
    for row in sorted(devcode,key=lambda r:r['task_id']):
        if str(row['task_id']) in evaluation_ids:continue
        dev.append(dict(id=f'mbpp/train/{row["task_id"]}',source_id=str(row['task_id']),workload='code',
                        prompt=row['text']+'\n'+'\n'.join(row['test_list'])))
        if len(dev)==20:break
    streams={m:dict(calibration=[],test=[]) for m in tokenizers};source_books=[]
    for split,count,minimum in [('train',4,2080),('test',8,8224)]:
        accepted=0
        fixed_ready={m:False for m in tokenizers}
        for info in _book_keys(split,config.max_source_books):
            key=info['key']
            raw,headers=_public_json('https://storage.googleapis.com/deepmind-gutenberg/'+urllib.parse.quote(key))
            info.update(generation=headers.get('x-goog-generation'),etag=headers.get('ETag',info['etag']))
            text=raw.decode('utf-8');encoded={m:t.encode(text,add_special_tokens=False) for m,t in tokenizers.items()}
            if any(len(ids)<minimum for ids in encoded.values()):continue
            info['id']='pg19:'+key
            used=False
            for m,ids in encoded.items():
                stream=dict(id=info['id'],kind='natural',tokens=ids[:2080 if split=='train' else 8448],offset=0,source=info)
                if accepted<count:
                    streams[m]['calibration' if split=='train' else 'test'].append(stream);used=True
                if split=='test' and len(ids)>=8448 and not fixed_ready[m]:
                    fixed_ready[m]=True
                    if accepted>=count:streams[m]['extra_fixed_work']=stream;used=True
            if used:source_books.append(info)
            if accepted<count:accepted+=1
            if accepted==count and (split=='train' or all(fixed_ready.values())):break
        if accepted!=count or (split=='test' and not all(fixed_ready.values())):
            raise ValueError(f'Insufficient eligible PG19 {split} books within bounded search')
    for m,t in tokenizers.items():streams[m]['calibration']+=pack_reasoning(gsm,t)
    result=dict(sources=dict(releases=SOURCE_RELEASES,revisions=revisions,books=source_books,
        tokenizers={m:dict(identifier=config.models[m].identifier,revision=config.models[m].revision) for m in tokenizers}),
        math={str(r['unique_id']):dict(problem=r['problem'],answer=r['answer']) for r in math},code=code,
        dev=dev,tokens=streams)
    validate_inputs(result);atomic(config.inputs,result)
    return result
