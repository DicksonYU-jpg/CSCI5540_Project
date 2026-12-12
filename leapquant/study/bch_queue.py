"""Bounded two-UUID operator queue; inspection imports only the standard library.

Preparation produces evidence and stops for independent parent acceptance.
Collection requires accepted source, calibration and real-canary receipts. No
scheduler, retries, GPU resets, process discovery kills, or shell execution.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

if __package__:
    from .config import BCH_ARMS, BCH_SPEC, PanelConfig, load
    from .store import atomic, read
else:
    # The package's existing __init__ eagerly imports Torch. The direct-script
    # entry point avoids that initialization for inspect/status/stop/operator IO.
    import importlib.util
    import sys
    def local_module(name):
        spec=importlib.util.spec_from_file_location('_bch_queue_'+name,Path(__file__).with_name(name+'.py'))
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        return module
    config_module,store_module=local_module('config'),local_module('store')
    BCH_ARMS,BCH_SPEC,PanelConfig,load=(getattr(config_module,n) for n in ('BCH_ARMS','BCH_SPEC','PanelConfig','load'))
    atomic,read=store_module.atomic,store_module.read

CUTOFF = '2026-12-13T11:59:00+08:00'
SOURCE_FILES = ('leapquant/bch.py','leapquant/study/bch_calibration.py','leapquant/study/bch_queue.py',
                'leapquant/study/config.py','leapquant/study/runtime.py','leapquant/study/native_baseline.py',
                'benchmark_artifacts/qwen35_leapquant_tinybench/state_adapter.py')


def same_bytes(a,b):
    with Path(a).open('rb') as x, Path(b).open('rb') as y:
        while True:
            left,right=x.read(1024*1024),y.read(1024*1024)
            if left!=right: return False
            if not left: return True


def stamp(clock=time.time):
    return datetime.fromtimestamp(clock(),timezone.utc).isoformat()


def inventory(run=subprocess.run):
    """Unknown/unsupported compute inventory is BUSY, including query failures."""
    def query(fields,kind):
        result=run(['nvidia-smi',f'--query-{kind}={fields}','--format=csv,noheader,nounits'],
                   capture_output=True,text=True,timeout=15,check=True)
        return list(csv.reader(result.stdout.splitlines(),skipinitialspace=True))
    try:
        gpu=query('uuid,name,utilization.gpu,memory.used,temperature.gpu','gpu')
        apps=query('gpu_uuid,pid,process_name,used_gpu_memory','compute-apps')
        processes=[]
        for row in apps:
            if len(row)!=4 or not row[0].startswith('GPU-') or not row[1].isdigit():
                raise ValueError('Unknown compute application inventory')
            processes.append(dict(uuid=row[0],pid=int(row[1]),name=row[2],memory_mib=row[3]))
        devices=[]
        for row in gpu:
            if len(row)!=5 or not row[0].startswith('GPU-'): raise ValueError('GPU inventory shape')
            devices.append(dict(uuid=row[0],name=row[1],utilization=float(row[2]),memory_mib=float(row[3]),temperature=float(row[4])))
        if not devices or len({g['uuid'] for g in devices})!=len(devices): raise ValueError('Missing/duplicate UUIDs')
        if any(p['uuid'] not in {g['uuid'] for g in devices} for p in processes): raise ValueError('Unknown process GPU')
        return dict(known=True,devices=devices,processes=processes)
    except (ValueError,OSError,subprocess.SubprocessError) as exc:
        return dict(known=False,devices=[],processes=[],reason=str(exc))


def idle_uuids(snapshot):
    if snapshot.get('known') is not True: return []
    active={p['uuid'] for p in snapshot['processes']}
    return [g['uuid'] for g in snapshot['devices'] if g['uuid'] not in active
            and 'RTX' in g['name'] and 'PRO' in g['name'] and '6000' in g['name']
            and 0<=g['utilization']<=2 and 0<=g['memory_mib']<=256 and 0<=g['temperature']<70]


def inside(path,source):
    p=Path(path)
    if not p.is_absolute() or not p.resolve().is_relative_to(source):
        raise ValueError(f'Path must be explicitly inside project source: {p}')
    return p


def validate_config(q):
    required={'source','python','root','inputs','configs','calibration_config','artifact','deadline','source_receipt'}
    if not required<=set(q) or set(q)-required-{'calibration_receipt','canary_receipt','model_root'}:
        raise ValueError('Queue requires explicit paths/deadline/receipts; unknown settings rejected')
    source=Path(q['source']).resolve()
    if not source.is_dir(): raise ValueError('Missing source directory')
    model_root=Path(q.get('model_root',source))
    if not model_root.is_absolute() or not model_root.is_dir():
        raise ValueError('model_root must be an absolute existing directory')
    model_root=model_root.resolve()
    # Preserve .venv/bin/python lexical path; resolving the symlink bypasses venv.
    python=Path(q['python'])
    if not python.is_absolute() or python!=source/'.venv/bin/python' or not python.is_file():
        raise ValueError('Use existing source/.venv/bin/python without resolving symlink')
    for key in ('root','inputs','calibration_config','artifact','source_receipt','calibration_receipt','canary_receipt'):
        if key in q: inside(q[key],source)
    if not Path(q['root']).resolve().is_relative_to(source/'output'):
        raise ValueError('Queue-owned output root must be under project/output')
    deadline=datetime.fromisoformat(q['deadline'])
    if deadline.tzinfo is None or deadline.timestamp()>datetime.fromisoformat(CUTOFF).timestamp():
        raise ValueError('Queue cutoff may only be earlier than the authorized absolute cutoff')
    if not isinstance(q['configs'],list) or len(q['configs'])!=4: raise ValueError('Exactly four named arm configs')
    configs=[]
    for path,arm in zip(q['configs'],BCH_ARMS):
        c=load(inside(path,source))
        if (not isinstance(c,PanelConfig) or c.arms!=[arm] or c.deadline!=q['deadline'] or c.device!='cuda:0'
                or c.inputs!=q['inputs'] or c.bch!=dict(artifact=q['artifact'],spec=BCH_SPEC)):
            raise ValueError('Arm config identity/priority mismatch')
        configs.append(c)
    cal=load(q['calibration_config'])
    if (not isinstance(cal,PanelConfig) or cal.inputs!=q['inputs'] or cal.deadline!=q['deadline'] or cal.device!='cuda:0'
            or cal.models!=configs[0].models or cal.bch!=configs[0].bch):
        raise ValueError('Calibration config identity mismatch')
    if any(c.models!=configs[0].models for c in configs): raise ValueError('Model identity differs across arms')
    for c in configs:
        for model in c.models.values():
            path=Path(model.path)
            if not path.is_absolute() or not path.is_dir() or not path.resolve().is_relative_to(model_root):
                raise ValueError('Model path must be an existing directory inside checkpoint base (model_root or source)')
    return q


def accepted_receipt(path,kind,required_files,source):
    """Parent-authored acceptance must bind evidence and exact accepted file bytes.

    This checks a supplied receipt; it never creates an acceptance receipt from
    a flag or converts successful self-tests into independent acceptance.
    """
    receipt=read(path)
    if (receipt.get('schema')!=1 or receipt.get('kind')!=kind or receipt.get('status')!='accepted'
            or not isinstance(receipt.get('reviewer'),str) or not receipt['reviewer'].strip()
            or not isinstance(receipt.get('evidence'),list) or not receipt['evidence']
            or not isinstance(receipt.get('files'),dict)):
        raise ValueError(f'Missing independent {kind} acceptance')
    for evidence in receipt['evidence']:
        if not inside(evidence,source).is_file(): raise ValueError('Acceptance evidence missing')
    if not set(map(str,required_files))<=set(receipt['files']): raise ValueError('Acceptance lacks required file bindings')
    for current,snapshot in receipt['files'].items():
        if Path(current).resolve()==Path(snapshot).resolve():
            raise ValueError('Acceptance requires a separate byte snapshot')
        if not same_bytes(inside(current,source),inside(snapshot,source)):
            raise ValueError(f'Accepted bytes changed: {current}')
    return receipt


def accepted_science(q, source):
    """Real canary receipts bind actual saved output, not only an acceptance flag."""
    artifact=Path(q['artifact'])
    accepted_receipt(q.get('calibration_receipt',''),'calibration',[artifact],source)
    receipt=read(q.get('canary_receipt',''))
    directory=inside(receipt.get('canary_directory',''),source)
    required=[artifact,directory/'startup.json',directory/'bch-smoke.json',directory/'completion.json']
    for arm in BCH_ARMS:
        required.extend(directory/'canaries'/arm/name for name in ('canary.json','canary-request.json','canary-generation.json'))
    accepted_receipt(q.get('canary_receipt',''),'real-canary',required,source)
    if __package__:
        from .native_baseline import validate_generation
    else:
        import sys
        sys.path.insert(0,str(source))
        from leapquant.study.native_baseline import validate_generation
    completion=read(directory/'completion.json')
    if (read(directory/'startup.json').get('status')!='passed' or completion.get('arms')!=list(BCH_ARMS)
            or completion.get('status')!='passed' or completion.get('artifact')!=str(artifact.resolve())):
        raise ValueError('Real startup/canary completion missing')
    smoke=read(directory/'bch-smoke.json')
    if smoke.get('status')!='passed' or set(smoke['arms'])!=set(BCH_ARMS): raise ValueError('Real BCH smoke missing')
    for arm in BCH_ARMS:
        row=smoke['arms'][arm]; state=row['state'];memory=row['memory']
        if (row.get('status')!='passed' or row.get('logits_finite') is not True or row.get('cached_steps')!=40
                or state.get('mode')!=arm or state.get('decode_steps')!=40 or state.get('batch_size')!=4
                or state.get('quantization_boundaries')!=3*state['linear_layers']
                or memory.get('peak_allocated_bytes',0)<=0 or memory.get('peak_reserved_bytes',0)<=0):
            raise ValueError('Real finite GPU smoke/counters/allocated peaks required')
        base=directory/'canaries'/arm
        req=read(base/'canary-request.json'); saved=read(base/'canary.json')
        if (req.get('policy')!=dict(bch_arm=arm,artifact=q['artifact'],spec=BCH_SPEC)
                or saved.get('status')!='passed' or saved.get('benchmark') is not False
                or saved['generation']!=read(base/'canary-generation.json') or saved['generation'].get('aborted')):
            raise ValueError('Real development canary identity/failure')
        validate_generation(saved['generation'],req)


class ResourceFailure(RuntimeError):
    """Host/GPU health refusal, independent of scientific completion."""


class ProcessRunner:
    def spawn(self,argv,env,cwd,stdout,stderr):
        return subprocess.Popen(argv,env=env,cwd=cwd,stdout=stdout,stderr=stderr,start_new_session=True)

    def terminate(self,process,force=False):
        # Popen ownership and poll guard prevent killing discovered or reused PIDs.
        if process.poll() is None:
            try:
                os.killpg(process.pid,signal.SIGKILL if force else signal.SIGTERM)
            except ProcessLookupError:
                pass  # Child exited between poll and signal; never search by name.

    def rss_bytes(self,processes):
        groups={p.pid for p in processes if p.poll() is None}; total=0
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                stat=(proc/'stat').read_text(); rest=stat[stat.rindex(')')+2:].split()
                if int(rest[2]) in groups:
                    total+=int(rest[21])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,ValueError,IndexError): continue
        return total

    def resources(self):
        with Path('/proc/meminfo').open() as stream:
            fields={line.split(':')[0]:int(line.split()[1])*1024 for line in stream}
        return dict(available_ram_bytes=fields['MemAvailable'], owned_ram_limit_bytes=128*1024**3)


class Queue:
    def __init__(self,config,*,probe=inventory,runner=None,clock=time.time,sleep=time.sleep,coverage=None):
        self.q=validate_config(config); self.root=Path(config['root']);self.source=Path(config['source']).resolve()
        self.probe,self.runner,self.clock,self.sleep=probe,runner or ProcessRunner(),clock,sleep
        self.coverage=coverage or self._coverage
        self.cutoff=datetime.fromisoformat(config['deadline']).timestamp();self.children=[];self.handles=[]
        self.state=dict(status='INITIALIZED',arms={},selected_uuids=[],updated=stamp(clock))

    def save(self,status,**extra):
        self.state.update(status=status,updated=stamp(self.clock),**extra)
        atomic(self.root/'state.json',self.state)

    def snapshot(self,stage):
        snap=dict(self.probe(),timestamp=stamp(self.clock),stage=stage)
        directory=self.root/'inventory';directory.mkdir(parents=True,exist_ok=True)
        index=len(list(directory.glob('*.json')))
        atomic(directory/f'{index:06}.json',snap)
        return snap

    def source_acceptance(self):
        files=[self.source/p for p in SOURCE_FILES]+[Path(p) for p in self.q['configs']]+[Path(self.q['calibration_config']),Path(self.q['inputs'])]
        accepted_receipt(self.q['source_receipt'],'source-correctness',files,self.source)

    def check_stop(self):
        if self.clock()>=self.cutoff: raise TimeoutError('Absolute queue deadline')
        if (self.root/'STOP').exists(): raise InterruptedError('Operator STOP request')

    def admit(self):
        while True:
            self.check_stop();snap=self.snapshot('admission');idle=idle_uuids(snap)
            selected=self.state['selected_uuids']
            if selected and (len(selected)!=2 or len(set(selected))!=2):
                raise ValueError('Exactly two distinct selected GPU UUIDs required')
            if (not selected and len(idle)>=2) or (selected and set(selected)<=set(idle)):
                self.state['selected_uuids']=selected or idle[:2]
                self.save('ADMITTED');return
            self.save('WAITING_FOR_GPUS',reason='Need two known idle cool UUIDs, no active compute PID, <=256MiB and <=2% utilization')
            self.sleep(min(60,max(0,self.cutoff-self.clock())))

    def launch(self,name,argv,uuid):
        self.check_stop()
        self.source_acceptance()
        resources=self.runner.resources()
        if resources['available_ram_bytes']<=0:
            raise MemoryError('Unknown/exhausted available host RAM')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        directory=self.root/'processes'/name;directory.mkdir(parents=True,exist_ok=True)
        if (directory/'start.json').exists(): raise RuntimeError('Started child requires owner resolution; no retry')
        out=(directory/'stdout.log').open('xb');err=(directory/'stderr.log').open('xb');self.handles.extend((out,err))
        atomic(directory/'start.json',dict(utc=stamp(self.clock),argv=argv,uuid=uuid,resources=resources))
        process=self.runner.spawn(argv,env,str(self.source),out,err)
        self.children.append((process,directory))
        atomic(directory/'pid.json',dict(pid=process.pid,process_group=process.pid))
        return process

    def wait_children(self):
        next_health=self.clock()
        while True:
            self.check_stop();codes=[p.poll() for p,_ in self.children]
            for (p,d),code in zip(self.children,codes):
                if code is not None and not (d/'exit.json').exists():
                    atomic(d/'exit.json',dict(code=code,utc=stamp(self.clock)))
                    atomic(d/'terminal.json',dict(status='exited',code=code,utc=stamp(self.clock)))
            if any(c is not None and c!=0 for c in codes): raise RuntimeError('Child failed; no scientific retry')
            if all(c==0 for c in codes):
                self.children.clear()
                for h in self.handles: h.close()
                self.handles.clear();return
            if self.clock()>=next_health:
                self.check_health()
                # Schedule from probe start so query time does not add another
                # 30 seconds to the health interval. inventory bounds its IO.
                next_health+=30
                if next_health<self.clock(): next_health=self.clock()
                self.check_stop()
            if self.runner.rss_bytes([p for p,_ in self.children])>128*1024**3:
                raise MemoryError('Owned process groups exceed 128GiB RAM guidance')
            self.sleep(min(1,max(0,next_health-self.clock())))

    def check_health(self):
        try:
            snap=self.snapshot('owned-children-health')
            if snap.get('known') is not True:
                raise ValueError('Unknown GPU inventory: '+str(snap.get('reason','probe refused')))
            selected=self.state['selected_uuids']
            devices=[g for g in snap['devices'] if g['uuid'] in selected]
            if len(selected)!=2 or len(devices)!=2 or {g['uuid'] for g in devices}!=set(selected):
                raise ValueError('Selected GPU inventory missing/duplicate')
            if any(not 0<=g['temperature']<70 for g in devices):
                raise ValueError('Selected GPU temperature must remain below 70C')
        except Exception as exc:
            raise ResourceFailure(f'GPU thermal/inventory resource failure: {exc}') from exc

    def terminate_owned(self,deadline_grace=False):
        # Durable queue checkpoint precedes every termination request.
        if deadline_grace:
            # The canonical worker checks the same absolute cutoff and writes
            # budget-censored rows. Allow that checkpoint to finish before TERM.
            for _ in range(30):
                if all(p.poll() is not None for p,_ in self.children): break
                self.sleep(1)
        for p,_ in self.children: self.runner.terminate(p)
        end=time.monotonic()+10
        while any(p.poll() is None for p,_ in self.children) and time.monotonic()<end:
            self.sleep(.1)
        for p,_ in self.children: self.runner.terminate(p,force=True)
        for p,d in self.children:
            atomic(d/'terminal.json',dict(status='terminated-owned-group',utc=stamp(self.clock),exit_code=p.poll()))
        for h in self.handles: h.close()
        self.handles.clear()

    def _coverage(self,config,output):
        if __package__:
            from .native_baseline import summarize, shard_status
        else:
            # Canonical coverage in a separate, read-only child: keep GPU
            # libraries out of the operator/inspection process.
            result=subprocess.run([self.q['python'],'-m','leapquant.study.native_baseline','summarize',
                '--config',config,'--output',str(output),'--shard-count','2'],cwd=self.source,
                capture_output=True,text=True,timeout=120,check=True,
                env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
            summary=read(Path(output)/'summary.json')
            if (not summary['generation_complete'] or summary['reconciliation_issues']
                    or any(v!='generation_complete' for v in summary['worker_states'].values())
                    or len(summary['worker_states'])!=2):
                raise RuntimeError('Both successful terminal/coverage receipts required')
            arm=load(config).arms[0]
            if summary['per_arm'][arm]['counts']['math']['completed']!=250 or summary['per_arm'][arm]['counts']['code']['completed']!=378:
                raise RuntimeError('Incomplete canonical arm membership')
            return dict(status='complete',tasks=628,shards=2)
        result=summarize(load(config),output,2)
        if (not result['generation_complete'] or result['reconciliation_issues']
                or any(shard_status(Path(output)/'shards'/str(i))!='generation_complete' for i in (0,1))):
            raise RuntimeError('Both successful terminal/coverage receipts required')
        arm=load(config).arms[0]
        if result['per_arm'][arm]['counts']['math']['completed']!=250 or result['per_arm'][arm]['counts']['code']['completed']!=378:
            raise RuntimeError('Incomplete canonical arm membership')
        atomic(Path(output)/'queue-coverage.json',dict(status='complete',tasks=628,shards=2))
        return dict(status='complete',tasks=628,shards=2)

    def run(self,mode='collect'):
        self.root.mkdir(parents=True,exist_ok=True)
        with (self.root/'application.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            frozen=self.root/'queue.frozen.json'
            if frozen.exists() and read(frozen)!=self.q: raise ValueError('Queue configuration changed on resume')
            if not frozen.exists(): atomic(frozen,self.q)
            previous=self.root/'state.json'
            if previous.exists():
                self.state=read(previous)
                if self.state['status'] in ('FAILED','STOPPED','DEADLINE'):
                    raise RuntimeError('Failed/stopped/deadline queue requires owner resolution')
            try:
                self.source_acceptance();self.check_stop()
                if mode=='prepare':
                    self.admit();self.save('PREPARING_CALIBRATION')
                    python=self.q['python'];cal=self.q['calibration_config'];artifact=self.q['artifact']
                    self.launch('calibration',[python,'-m','leapquant.study.bch_calibration','calibrate','--config',cal,'--artifact',artifact],self.state['selected_uuids'][0])
                    self.wait_children();self.admit();self.save('PREPARING_CANARIES')
                    self.launch('canaries',[python,'-m','leapquant.study.bch_calibration','canary','--config',cal,'--artifact',artifact,'--output',str(self.root/'canaries')],self.state['selected_uuids'][0])
                    self.wait_children();self.snapshot('post-canary-release')
                    self.save('PENDING_INDEPENDENT_ACCEPTANCE',reason='Parent must inspect calibration/canary evidence and supply receipts')
                    return
                if mode!='collect': raise ValueError('Unknown queue mode')
                accepted_science(self.q,self.source)
                for arm,config in zip(BCH_ARMS,self.q['configs']):
                    output=self.root/'arms'/arm
                    if self.state['arms'].get(arm,{}).get('status')=='complete':
                        self.coverage(config,output);continue
                    # A crash after successful workers but before the queue
                    # checkpoint may reconcile positive terminals. Ambiguous or
                    # failed starts still stop; no child is automatically retried.
                    starts=[self.root/'processes'/arm/f'shard-{s}'/'start.json' for s in (0,1)]
                    if any(p.exists() for p in starts):
                        exits=[p.with_name('exit.json') for p in starts]
                        if not all(p.exists() and read(p).get('code')==0 for p in exits):
                            raise RuntimeError('Prior scientific child lacks two successful exits; owner resolution required')
                        self.state['arms'][arm]=self.coverage(config,output)
                        self.save('ARM_COMPLETE',active_arm=arm)
                        continue
                    self.admit();self.check_stop();self.source_acceptance();accepted_science(self.q,self.source)
                    # Probe immediately before each arm, even after admission.
                    snap=self.snapshot('before-arm:'+arm)
                    if not set(self.state['selected_uuids'])<=set(idle_uuids(snap)):
                        self.save('WAITING_FOR_GPUS');self.admit()
                    self.save('RUNNING',active_arm=arm)
                    for shard,uuid in enumerate(self.state['selected_uuids']):
                        self.launch(f'{arm}/shard-{shard}',[self.q['python'],'-m','leapquant.study.native_baseline','worker',
                            '--config',config,'--output',str(output),'--shard-count','2','--shard-index',str(shard)],uuid)
                    self.wait_children()
                    self.state['arms'][arm]=self.coverage(config,output)
                    self.save('ARM_COMPLETE',active_arm=arm)
                self.save('COMPLETED',active_arm=None)
            except BaseException as exc:
                status='DEADLINE' if isinstance(exc,TimeoutError) else 'STOPPED' if isinstance(exc,InterruptedError) else 'FAILED'
                try:
                    self.save(status,reason=f'{type(exc).__name__}: {exc}',
                              **(dict(failure_kind='resource') if isinstance(exc,ResourceFailure) else {}))
                finally:
                    self.terminate_owned(deadline_grace=isinstance(exc,TimeoutError))
                raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['inspect','prepare','collect','status','stop'])
    parser.add_argument('--config',required=True)
    args=parser.parse_args(argv);q=validate_config(read(args.config));root=Path(q['root'])
    if args.mode=='inspect':
        print(json.dumps(dict(valid=True,queue=q,arms=list(BCH_ARMS),max_gpu_workers=2,ram_guidance_gib=128,
                              receipt_required=True,launches=False),indent=2));return 0
    if args.mode=='status':
        print(json.dumps(read(root/'state.json') if (root/'state.json').exists() else dict(status='UNSTARTED'),indent=2));return 0
    if args.mode=='stop':
        root.mkdir(parents=True,exist_ok=True);atomic(root/'STOP',dict(utc=stamp(),reason='operator request'))
        print('STOP recorded; active queue checkpoints and terminates only its owned child groups.');return 0
    def interrupted(signum, frame):
        raise InterruptedError(f'Queue received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    Queue(q).run(args.mode);return 0

if __name__=='__main__': raise SystemExit(main())
