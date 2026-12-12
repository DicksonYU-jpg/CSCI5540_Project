"""Preparation pauses for explicit operator approval before frozen main panels."""
import math
from pathlib import Path
import time
from .config import ARMS, MODELS, SAMPLING, quality_tasks, profile_cells, error_policies, candidate_pairs
from .store import Store, BudgetStop, read, choose_tier
from .tasks import Evaluator, prepare, validate_inputs, prompt, grade_math, extract_code, fixed_source, CLEANUP_SECONDS
from .report import export,refresh_spending


def plan(config):
    return dict(candidate_count=len(candidate_pairs()),candidate_pairs=[dict(bits=b,window=p) for b,p in candidate_pairs()],
        protocol=config.scientific()['protocol'],counts={t:len(quality_tasks([f'm{i:03}' for i in range(500)],
                [f'c{i:03}' for i in range(378)],t)) for t in ('full','half')},
        profile_cells=profile_cells(),run_dir=config.run_dir,prepared_inputs_exist=Path(config.inputs).is_file(),
        preparation_enabled=config.prepare,remaining_limit_hours=config.available_hours,
        deadline=config.deadline,requires=['local post-trained checkpoints and resolved revisions',
            'approved existing isolated evaluator image','prepared pinned source inputs or explicit preparation',
            'assigned compatible CUDA GPU; independent security/methodology review before publication'])


class Suite:
    def __init__(self,config,*,store=None,runtime_factory=None):
        self.config=config;self.store=store or Store(config.run_dir)
        self.runtime_factory=runtime_factory;self.runtime=None;self.loaded=None

    def model(self,name):
        if getattr(self,'evaluator',None):self.evaluator.reconcile()
        if self.loaded!=name:
            self.close()
            with self.store.attempt('load/'+name,self.config):
                if self.runtime_factory:self.runtime=self.runtime_factory(self.config,name)
                else:
                    from .runtime import Runtime
                    self.runtime=Runtime.load(self.config,name)
            self.loaded=name
            if hasattr(self.runtime,'startup_check'):
                with self.store.attempt('startup/'+name,self.config,seconds=180):
                    startup=self.runtime.startup_check()
                self.store.journal(dict(event='startup_gate',model=name,result=startup))
                if not self.store.has(f'startup/{name}'):self.store.put(f'startup/{name}',startup)
            if self.store.has(f'geometry/{name}') and self.store.get(f'geometry/{name}')!=self.runtime.facts():
                raise ValueError('Model geometry, EOS/pad, runtime versions or device changed on resume')
        return self.runtime

    def close(self):
        if self.runtime:
            with self.store.attempt('unload/'+str(self.loaded),self.config,seconds=60,reserve=False,admit=False):errors=self.runtime.close()
            if errors:self.store.journal(dict(event='cleanup_warning',model=self.loaded,errors=errors))
            self.runtime=None;self.loaded=None

    def report(self):
        # Reports/cleanup remain available after cutoff and charge their CPU work;
        # this bypass never admits model inference, capture, replay or grading.
        with self.store.attempt('report',self.config,seconds=300,reserve=False,admit=False):
            result=export(self.store)
        refresh_spending(self.store,result)
        return result

    def once(self,key,fn,*,seconds=None,reserve=True):
        if self.store.has(key):
            result=self.store.get(key)
            if isinstance(result,dict) and result.get('aborted'):raise BudgetStop(f'{key}: saved budget-aborted output remains incomplete')
            return result
        with self.store.attempt(key,self.config,seconds,reserve=reserve) as cutoff:
            result=fn(cutoff-.5)
            self.store.put(key,result)
            if isinstance(result,dict) and result.get('aborted'):raise BudgetStop(f'{key}: budget-aborted output saved')
        return result

    def capture(self,name,stream,kind,index,steps):
        key=f'capture/{name}/{kind}-{index}'
        path=self.store.root/'traces'/name/f'{kind}-{index}'
        if self.store.has(key):return self.store.get(key)['path']
        runtime=self.model(name)
        result=self.once(key,lambda end:runtime.capture(stream,path,steps=steps,chunk=self.config.trace_chunk,cutoff=end))
        return result['path']

    def initial_stages(self,data,state):
        from .replay import release_trace, Trace, replay
        resolved=state['resolved'];batch=resolved.get('batch_size',self.config.batch_size)
        # Uniform batch feasibility is settled before any scientific settings are frozen.
        while True:
            try:
                for name in MODELS:
                    runtime=self.model(name)
                    self.once(f'geometry/{name}',lambda end:runtime.facts())
                    resolved.setdefault('generation_ids',{})[name]=dict(eos_ids=runtime.eos,pad_id=runtime.pad)
                    self.store.save(state)
                    for workload in ('math','code'):
                        bank=[d for d in data['dev'] if d['workload']==workload]
                        for start in range(0,10,batch):
                            items=[dict(d,model=name,arm='F',prompt_ids=runtime.tokens(prompt(d,workload)),seed=i)
                                   for i,d in enumerate(bank[start:start+batch],start)]
                            self.once(f'canary/b{batch}/{name}/{workload}-{start}',
                                lambda end,items=items:runtime.generate(items,None,max_tokens=512,cutoff=end))
                    # Worst prespecified batch and long context native feasibility at real geometry.
                    cell=dict(batch=batch,prompt=8192,decode=256)
                    self.once(f'feasibility/b{batch}/{name}',lambda end:runtime.fixed_work(
                        fixed_source(data,name),None,cell,cutoff=end))
                break
            except Exception as e:
                import torch
                if not isinstance(e,torch.cuda.OutOfMemoryError) or batch==1:raise
                batch//=2
                if self.runtime:self.runtime.close();self.runtime=None;self.loaded=None
                resolved['batch_size']=batch;self.store.save(state)
        resolved['batch_size']=batch;self.store.save(state)
        for name in MODELS:
            runtime=self.model(name)
            paths=[self.capture(name,s,'calibration',i,2048) for i,s in enumerate(data['tokens'][name]['calibration'])]
            # Bounded one-layer calibration tasks, independently durable.
            layer_results={}
            for idx in runtime.signature['linear_layers']:
                sig=dict(runtime.signature,linear_layers={idx:runtime.signature['linear_layers'][idx]})
                from .replay import calibrate_measurements
                layer_results[idx]=self.once(f'calibration/{name}/layer-{idx}',
                    lambda end,sig=sig:calibrate_measurements(paths,sig)[idx])
            from .replay import allocate
            calibration=self.once(f'calibration/{name}/summary',lambda end:allocate(layer_results,runtime.signature,arms=ARMS[name]))
            from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
            if calibration['format']!=FORMAT or calibration['rank']!=6:
                raise ValueError('Saved calibration compressor/rank differs from native runtime')
            resolved.setdefault('policies',{})[name]=calibration['policies'];self.store.save(state)
            for i,path in enumerate(paths):
                if not read(Path(path)/'manifest.json').get('traces_deleted'):
                    release_trace(path,self.store.path(f'calibration/{name}/summary'))
            if name not in resolved.get('prompt_ids',{}):
                with self.store.attempt('tokenization/'+name,self.config):
                    prompt_bank={workload:{i:runtime.tokens(prompt(item,workload)) for i,item in data[workload].items()}
                                 for workload in ('math','code')}
                    resolved.setdefault('prompt_ids',{})[name]=prompt_bank
                    self.store.save(state)
            for arm in ARMS[name]:
                policy=calibration['policies'][arm]
                for workload in ('math','code'):
                    bank=[d for d in data['dev'] if d['workload']==workload][:2]
                    self.workload_pilot(runtime,bank,name,arm,workload,policy,batch)
                cell=dict(batch=batch,prompt=8192,decode=256)
                measured=self.once(f'pilotwork/b{batch}/{name}/{arm}',lambda end,policy=policy:runtime.fixed_work(
                    fixed_source(data,name),policy,cell,cutoff=end))
                if str(self.config.device).startswith('cuda'):
                    import torch
                    longest=max(len(ids) for bank in resolved['prompt_ids'][name].values() for ids in bank.values())
                    if longest+8192>runtime.model.config.get_text_config().max_position_embeddings:
                        raise ValueError('Quality prompt plus unchanged8192 cap exceeds model context')
                    memory=measured['memory'];kv=memory['full_attention_kv_bytes']
                    forecast=memory['peak_allocated_bytes']+max(0,kv*((longest+8192)/(8192+256)-1))
                    free,_=torch.cuda.mem_get_info(runtime.device)
                    usable=free+torch.cuda.memory_reserved(runtime.device)
                    if forecast*1.2>usable:
                        raise torch.cuda.OutOfMemoryError('Conservative full-cap KV/memory forecast requires smaller uniform quality batch')
                    if name=='9B' and arm in ('F','U','J') and batch<4:
                        self.once(f'profile-feasibility/{name}/{arm}',lambda end,policy=policy:runtime.fixed_work(
                            fixed_source(data,name),policy,dict(batch=4,prompt=8192,decode=256),cutoff=end))
                self.once(f'pilotprofile/b{batch}/{name}/{arm}',lambda end,policy=policy:runtime.fixed_work(
                    fixed_source(data,name),policy,dict(batch=1,prompt=32,decode=32),instrument=True,cutoff=end))
            # A representative disk capture/replay at actual state dimensions supplies diagnostics cost estimates.
            pilot_steps=state['scientific']['protocol']['theory_grid']['pilot_steps']
            path=self.capture(name,data['tokens'][name]['test'][0],'diagnostic-pilot',0,pilot_steps)
            for idx in runtime.signature['linear_layers']:
                for arm in error_policies(name,0):
                    if arm=='FP32-reference':b,p=None,16
                    elif ':' in arm:b,p=map(int,arm.split(':'))
                    else:
                        choice=calibration['policies'][arm][idx];b,p=choice['bits'],choice['window']
                    curve=self.store.root/'pilot-curves'/name/arm.replace(':','-')/f'layer-{idx}.jsonl'
                    self.once(f'pilotreplay/{name}/{arm.replace(":","-")}/layer-{idx}',
                              lambda end,idx=idx,b=b,p=p,curve=curve:replay(Trace(path,idx),b,p,curve_path=curve))
            if name==state['scientific']['protocol']['theory_grid']['model']:
                from .replay import run_panel
                run_panel(self.store,state,path,name,0,calibration,self.once,pilot=True)
        return batch

    def workload_pilot(self,runtime,bank,name,arm,workload,policy,batch):
        key=f'pilots/b{batch}/{name}/{arm}/{workload}'
        if self.store.has(key):return self.store.get(key)
        physical=[]
        for start in range(0,len(bank),batch):
            items=[dict(d,model=name,arm=arm,prompt_ids=runtime.tokens(prompt(d,workload)),seed=i)
                   for i,d in enumerate(bank[start:start+batch],start)]
            physical.append(self.once(key+f'/physical-{start//batch:04}',
                lambda end,items=items:runtime.generate(items,policy,max_tokens=512,cutoff=end)))
        fields=('prefill_seconds','decode_seconds','generation_seconds','padded_prompt_tokens',
                'actual_cached_decode_forwards','padded_decode_token_work','generated_tokens')
        result={k:sum(r[k] for r in physical) for k in fields}
        result.update(rows=[row for r in physical for row in r['rows']],physical_batch_sizes=[len(r['rows']) for r in physical],
                      physical_batches=len(physical),aborted=any(r['aborted'] for r in physical),
                      max_decode_seconds_per_forward=max(r['decode_seconds']/max(1,r['actual_cached_decode_forwards']) for r in physical))
        self.store.put(key,result)
        return result

    def grader_probes(self,data):
        from .tasks import probe_ids
        for workload in ('math','code'):
            for item_id in probe_ids(data[workload]):
                key=f'grader-cost/{workload}/{item_id}'
                def probe(end,item_id=item_id,workload=workload):
                    started=time.monotonic()
                    if workload=='math':
                        answer=data['math'][item_id]['answer']
                        result=grade_math('\\boxed{'+answer+'}',answer)
                    else:
                        result=self.evaluator.grade(dict(problem=data['code'][item_id],reference_only=True),
                                                    self.store.root/'evaluator-request.json')
                    elapsed=time.monotonic()-started
                    if result.get('status')!='correct' or result.get('correct') is not True:
                        self.store.journal(dict(event='grader_probe_failure',workload=workload,id=item_id,
                            whole_request_seconds=elapsed,status=result.get('status'),source=data['sources']['releases'][workload]))
                        raise RuntimeError('Canonical reference timing probe failed; admission blocked')
                    return dict(workload=workload,id=item_id,whole_request_seconds=elapsed,status='canonical-accepted',
                        purpose='held-out-reference timing only; excluded from model quality and selection',
                        source=data['sources']['releases'][workload])
                self.once(key,probe,seconds=self.config.sandbox.wall_seconds+CLEANUP_SECONDS+5 if workload=='code' else 20,reserve=False)

    def grading_forecast(self,data):
        from .tasks import probe_ids
        costs={}
        for workload in ('math','code'):
            observations=[]
            for item_id in probe_ids(data[workload]):
                key=f'grader-cost/{workload}/{item_id}'
                if not self.store.has(key):raise ValueError('Missing reference grader-cost samples; admission blocked')
                row=self.store.get(key);elapsed=row.get('whole_request_seconds')
                if (row.get('status')!='canonical-accepted' or row.get('id')!=item_id or row.get('workload')!=workload
                        or row.get('source')!=data['sources']['releases'][workload]
                        or type(elapsed) not in (float,int) or not 0<elapsed<float('inf')):
                    raise ValueError('Invalid reference grader-cost timing/provenance')
                observations.append(elapsed)
            costs[workload]=min(2*max(observations),self.config.sandbox.wall_seconds+CLEANUP_SECONDS if workload=='code' else 20)
        return costs

    def estimate(self,data,state):
        """Stratified measured prefill/decode, conservative output-cap and KV-growth extrapolation."""
        batch=state['resolved']['batch_size'];totals={};components={};grader_costs=self.grading_forecast(data)
        for tier in ('full','half'):
            tasks=quality_tasks(list(data['math']),list(data['code']),tier)
            quality=grading=0.;strata={}
            for name in MODELS:
                for arm in ARMS[name]:
                    work=self.store.get(f'pilotwork/b{batch}/{name}/{arm}')
                    for workload in ('math','code'):
                        pilot=self.store.get(f'pilots/b{batch}/{name}/{arm}/{workload}')
                        n=sum(t['model']==name and t['arm']==arm and t['workload']==workload for t in tasks)
                        prompts=state['resolved']['prompt_ids'][name][workload]
                        longest=max(map(len,prompts.values()))
                        pre_per_token=pilot['prefill_seconds']/max(1,pilot['padded_prompt_tokens'])
                        pre=max(pre_per_token*batch*longest,work['prefill_seconds']*max(1,(longest/8192)**2))
                        # Real 8192-context forced-work timings prevent EOS-short pilot optimism.
                        rate=max(work['decode_seconds']/256,pilot.get('max_decode_seconds_per_forward',pilot['decode_seconds']/max(1,pilot['actual_cached_decode_forwards'])))
                        growth=1+(longest+8192)/8192
                        cost=math.ceil(n/batch)*(pre+8192*rate*growth)
                        strata[f'{name}/{arm}/{workload}']=dict(items=n,batches=math.ceil(n/batch),
                            seconds=cost,measured_decode_seconds_per_forward=rate,kv_growth_factor=growth,
                            longest_prompt=longest)
                        quality+=cost
                        grading+=n*grader_costs[workload]
            # Capture/replay extrapolate per model from actual geometry pilots and their journal timings.
            events=self.store.events();durations={}
            for e in events:
                if e['event']=='end' and e.get('outcome')=='ok':durations[e['key']]=max(durations.get(e['key'],0),e['seconds'])
            closed={e['attempt'] for e in events if e['event']=='end'}
            for e in events:
                if e['event']=='start' and e['attempt'] not in closed:
                    durations[e['key']]=max(durations.get(e['key'],0),e['reservation'])
            diagnostics=0.
            for name,books in [('9B',8),('0.8B',2)]:
                capture=durations.get(f'capture/{name}/diagnostic-pilot-0',0)
                if f'capture/{name}/diagnostic-pilot-0' not in durations:raise ValueError('Missing measured capture pilot duration')
                replay_seconds=0.
                for arm in error_policies(name,7 if name=='9B' else 1):
                    observed=[v for k,v in durations.items() if k.startswith(f'pilotreplay/{name}/{arm.replace(":","-")}/')]
                    if not observed:raise ValueError('Missing measured method-specific replay pilot duration')
                    replay_seconds+=sum(observed)
                diagnostics+=(capture+replay_seconds)*books*8192/256
                if name=='9B':
                    observed=[v for k,v in durations.items() if k.startswith('pilotreplay/9B/6-1/')]
                    if not observed:raise ValueError('Missing measured per-step compression replay pilot')
                    per_step=sum(observed)
                    diagnostics+=per_step*2*2048/256
            from .replay import measured_cost
            theory_grid=measured_cost(self.store,state,durations)
            profiles=0.
            for cell in profile_cells():
                measured=self.store.get(f'pilotwork/b{batch}/9B/{cell["arm"]}')
                # All12 warmups and60 primary repeats; separately extrapolate
                # instrumented synchronization overhead from its own measured pass.
                scale=max(1,cell['batch']/batch)
                primary=(measured['prefill_seconds']+measured['decode_seconds'])*scale
                instrument=self.store.get(f'pilotprofile/b{batch}/9B/{cell["arm"]}')
                diagnostic=measured['prefill_seconds']*scale+instrument['prefill_seconds']*cell['batch']
                diagnostic+=max(measured['decode_seconds']*scale,instrument['decode_seconds']/32*256*cell['batch'])
                profiles+=primary*6+diagnostic
            loads=6*max([v for k,v in durations.items() if k.startswith('load/')]+[0])
            components[tier]=dict(theory_grid=theory_grid,quality=quality,grading=grading,diagnostics=diagnostics,profiles=profiles,
                                  model_loads=loads,strata=strata)
            totals[tier]=quality+grading+diagnostics+theory_grid+profiles+loads
        return dict(seconds=totals,components=components,grader_seconds_per_item=grader_costs,assumptions=[
            '512-token development outputs are timing-only; generation projected to the unchanged8192 cap.',
            'Maximum measured decode time per forward from workload pilots and forced8192-context passes.',
            'Additional context-growth multiplier1+(longest_prompt+8192)/8192; uncertainty remains GPU/workload-specific.',
            'Prefill uses the larger of observed workload-scaled cost and full8192-token measured prefill (quadratic extrapolation for longer prompts).',
            'Grading forecast uses2x maximum of8 deterministic reference-only whole requests per benchmark, capped by hard timeout plus cleanup; uncertain forecast, not guaranteed generated-candidate cost. Probes/setup/failed attempts already spent.',
            'Diagnostics scale actual-geometry capture/replay measurements; no held-out correctness enters admission.',
            'Theory-grid scales exact pair/layer timings by books*steps/pilot_steps, equally in Full/Half; existing captures are reused. Expanded calibration and pilots are already charged preparation work.'])

    def quality(self,data,state):
        batch=state['resolved']['batch_size'];tasks=state['resolved']['quality_tasks']
        for name in MODELS:
            for arm in ARMS[name]:
                policy=state['resolved']['policies'][name][arm]
                for workload in ('math','code'):
                    subset=[t for t in tasks if t['model']==name and t['arm']==arm and t['workload']==workload]
                    for i in range(0,len(subset),batch):
                        key=f'quality/{name}/{arm}/{workload}/batch-{i//batch:04}'
                        grade_key=key.replace('quality/','grades/',1)
                        if not self.store.has(key):
                            runtime=self.model(name)
                            items=[dict(t,prompt_ids=state['resolved']['prompt_ids'][name][workload][t['id']]) for t in subset[i:i+batch]]
                            projection=state.get('admission',{}).get('components',{}).get(state['tier'],{}).get('strata',{}).get(f'{name}/{arm}/{workload}')
                            seconds=None if projection is None else max(30,projection['seconds']/projection['batches']*self.config.safety_factor)
                            generation=self.once(key,lambda end:runtime.generate(items,policy,cutoff=end),seconds=seconds)
                        else:generation=self.store.get(key)
                        expected=subset[i:i+batch]
                        if len(generation['rows'])!=len(expected):raise ValueError('Saved batch count conflicts with frozen membership')
                        for row,task in zip(generation['rows'],expected):
                            if (any(row.get(k)!=task[k] for k in ('model','arm','workload','id','seed'))
                                    or row['prompt_ids']!=state['resolved']['prompt_ids'][name][workload][task['id']]):
                                raise ValueError('Saved generation identity/prompt conflicts with frozen membership')
                        # Saved generation is the only grading input. No path from a grade failure back into decoding.
                        if not self.store.has(grade_key):
                            def grade(end):
                                rows=[]
                                for row in generation['rows']:
                                    if time.time()>=end:raise BudgetStop('Grading cutoff')
                                    if workload=='math':result=grade_math(row['text'],data['math'][row['id']]['answer'])
                                    else:
                                        problem=data['code'][row['id']]
                                        code=extract_code(row['text'],problem['entry_point'])
                                        if not code:result=dict(status='empty',correct=False)
                                        else:result=self.evaluator.grade(dict(problem=problem,solution=code),
                                                        self.store.root/'evaluator-request.json')
                                    rows.append(dict(model=name,arm=arm,workload=workload,id=row['id'],**result))
                                return dict(rows=rows)
                            grading_seconds=batch*(self.config.sandbox.wall_seconds+CLEANUP_SECONDS+5 if workload=='code' else 20)
                            self.once(grade_key,grade,seconds=min(self.config.task_seconds,grading_seconds))
                        if generation['aborted']:raise BudgetStop('Saved budget-aborted batch; study remains incomplete')

    def diagnostics(self,data,state):
        from .replay import Trace,replay,release_trace
        for name in MODELS:
            error_spec=state['scientific']['protocol']['error']
            nbooks=error_spec['primary_books' if name=='9B' else 'secondary_books']
            if not nbooks:continue
            calibration=self.store.get(f'calibration/{name}/summary')
            for book in range(nbooks):
                summary_key=f'error/{name}/book-{book}/summary'
                panel=state['scientific']['protocol'].get('theory_grid')
                grid_required=panel and name==panel['model'] and book<panel['books']
                grid_key=f'theory-grid/{name}/book-{book}/summary'
                if self.store.has(summary_key) and (not grid_required or self.store.has(grid_key)):
                    capture_key=f'capture/{name}/test-{book}'
                    if self.store.has(capture_key):
                        saved_path=self.store.get(capture_key)['path']
                        if not read(Path(saved_path)/'manifest.json').get('traces_deleted'):
                            release_trace(saved_path,self.store.path(summary_key),[self.store.path(grid_key)] if grid_required else [])
                    continue
                stream=data['tokens'][name]['test'][book]
                path=self.capture(name,stream,'test',book,error_spec['steps'])
                layers=calibration['layers'];selected=sorted(layers,key=int)[:2]
                summaries=[]
                for arm in error_policies(name,book):
                    for idx in sorted(layers,key=int):
                        if arm=='FP32-reference':b,p=None,16
                        elif ':' in arm:b,p=map(int,arm.split(':'))
                        else:
                            choice=state['resolved']['policies'][name][arm][idx];b,p=choice['bits'],choice['window']
                        key=f'error/{name}/book-{book}/{arm.replace(":","-")}/layer-{idx}'
                        curve=self.store.root/'curves'/name/f'book-{book}'/arm.replace(':','-')/f'layer-{idx}.jsonl'
                        evidence=curve.with_suffix('.pt') if idx in selected else None
                        def replay_layer(end,idx=idx,b=b,p=p,curve=curve,evidence=evidence,arm=arm):
                            result=replay(Trace(path,idx,2048 if arm=='6:1' else None),b,p,curve_path=curve,
                                theory=layers[idx]['theory'] if b else None,selected=idx in selected,evidence_path=evidence,
                                curve_identity=dict(model=name,source=stream['id'],layer=idx,arm=arm))
                            for field in ('curves','evidence'):
                                if result.get(field):result[field]=str(Path(result[field]).relative_to(self.store.root))
                            return result
                        r=self.once(key,replay_layer)
                        summaries.append(dict(layer=idx,arm=arm,**r))
                self.once(summary_key,lambda end:dict(model=name,source=stream['id'],layers=summaries))
                if grid_required:
                    from .replay import run_panel
                    run_panel(self.store,state,path,name,book,calibration,self.once)
                release_trace(path,self.store.path(summary_key),[self.store.path(grid_key)] if grid_required else [])
        for cell in profile_cells():
            runtime=None;name=f'{cell["arm"]}/b{cell["batch"]}-p{cell["prompt"]}'
            policy=state['resolved']['policies']['9B'][cell['arm']]
            source=fixed_source(data,'9B')
            if self.store.has(f'profile/{name}/warmup') and not all(self.store.has(f'profile/{name}/repeat-{i}') for i in range(1,6)):
                runtime=self.model('9B')
                # Recovery setup is explicit and charged; immutable primary repeat
                # records and the12 prescribed warmup records remain intact.
                import uuid
                self.once(f'profile-recovery-warmup/{name}/{uuid.uuid4().hex}',
                          lambda end:runtime.fixed_work(source,policy,cell,cutoff=end))
            for repeat in range(6):
                key=f'profile/{name}/'+('warmup' if repeat==0 else f'repeat-{repeat}')
                if not self.store.has(key):
                    runtime=self.model('9B')
                    self.once(key,lambda end:runtime.fixed_work(source,policy,cell,cutoff=end))
            key=f'profile-diagnostic/{name}'
            if not self.store.has(key):
                runtime=self.model('9B')
                self.once(key,lambda end:runtime.fixed_work(source,policy,cell,instrument=True,cutoff=end))

    def validate_frozen(self,data,state):
        from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
        if state['resolved'].get('quality_tasks')!=quality_tasks(list(data['math']),list(data['code']),state['tier']):
            raise ValueError('Frozen main membership conflicts with source IDs/tier')
        if state['resolved'].get('sampling')!=SAMPLING:raise ValueError('Frozen sampling changed')
        if (type(state['resolved'].get('batch_size')) is not int or state['resolved']['batch_size'] not in (1,2,4)
                or state['resolved']['batch_size']>self.config.batch_size):
            raise ValueError('Frozen batch size conflicts with approved feasibility choices')
        for model in MODELS:
            calibration=self.store.get(f'calibration/{model}/summary')
            if (calibration.get('format')!=FORMAT or calibration.get('rank')!=6
                    or state['resolved']['policies'][model]!=calibration['policies']):
                raise ValueError('Frozen policies conflict with committed calibration identity/allocation')

    def validate_approval(self,state):
        selection=state.get('operator_selection')
        admission=state.get('admission',{})
        if (not state.get('preparation_completed_at') or state.get('decision_pending') is not False
                or not isinstance(selection,dict) or selection.get('tier')!=state.get('tier')
                or selection.get('mechanism')!='run --tier' or not selection.get('utc')
                or selection.get('preparation_completed_at')!=state['preparation_completed_at']):
            raise ValueError('Missing or inconsistent explicit operator approval; reports remain available')
        forecast=selection.get('forecast',{})
        tier=state['tier']
        if (not isinstance(forecast,dict) or tier not in ('full','half')
                or not isinstance(forecast.get('required_seconds'),dict)
                or forecast.get('seconds')!=admission.get('seconds')
                or forecast.get('required_seconds')!=admission.get('required_seconds')
                or forecast.get('generation_counts')!=admission.get('generation_counts')
                or forecast.get('safety_factor')!=self.config.safety_factor
                or forecast.get('reserve_seconds')!=self.config.reserve_hours*3600):
            raise ValueError('Operator approval forecast conflicts with frozen admission')
        current=forecast.get('current',{})
        if (not isinstance(current,dict) or not isinstance(current.get('fits'),dict)
                or not current['fits'].get(tier) or
                forecast['required_seconds'][tier]>current.get('remaining_seconds',-1)):
            raise ValueError('Operator approval lacks a fitting contemporaneous budget')

    def pending(self,state):
        recommendation=self.store.admission(state)['current']['recommendation']
        state.update(status='awaiting-decision' if recommendation else 'insufficient-budget',
                     failure=None if recommendation else 'Neither full nor half fits measured conservative projection plus reserve')
        self.store.save(state)
        return self.report()

    def run(self,*,extend=False,tier=None,prepare_only=False):
        if tier not in (None,'full','half'):raise ValueError('Tier must be full or half')
        if prepare_only and tier is not None:raise ValueError('Preparation cannot include a tier selection; use run after preparation')
        with self.store.writer():
            state=self.store.configure(self.config,extend)
            if prepare_only and (state['freeze'] or state['status']=='complete'):
                raise ValueError('Preparation cannot continue a frozen/started/complete study; use run')
            if tier is not None and state['freeze'] and tier!=state.get('tier'):
                raise ValueError('Requested tier conflicts with frozen operator selection')
            if tier is not None and not state['freeze'] and not state.get('preparation_completed_at'):
                raise ValueError('Advance approval refused: complete prepare, inspect decision.md, then run --tier')
            if state['status']=='complete':return self.report()
            if state.get('admission') and 'required_seconds' not in state['admission']:
                raise ValueError('Legacy admission is read-only; execution unsupported; reports remain available')
            if state['freeze']:self.validate_approval(state)
            ready=bool(state.get('preparation_completed_at'))
            if ready and not state['freeze']:
                if tier is None:return self.pending(state)
                if not self.store.admission(state)['current']['fits'][tier]:
                    raise ValueError(f'Requested {tier} tier does not fit current safety+reserve budget; decision remains pending; use --extend-budget after increasing limits')
            try:
                # This check never executes candidate/reference code. It checks daemon/image metadata.
                self.evaluator=Evaluator(self.config.sandbox,ownership_path=self.store.root/'evaluator-owned.json')
                with self.store.attempt('preflight/reconcile',self.config,seconds=CLEANUP_SECONDS,reserve=False,admit=False):
                    self.evaluator.reconcile()
                from .source import execution_identity
                with self.store.attempt('preflight/source',self.config,seconds=30,reserve=False):
                    execution_identity(self.store,state)
                with self.store.attempt('preflight/evaluator',self.config,seconds=120,reserve=False):
                    isolation=self.evaluator.preflight(self.store.root/'evaluator-preflight.json')
                if 'evaluator' in state['resolved'] and state['resolved']['evaluator']!=isolation:
                    raise ValueError('Evaluator capability/image changed after resolution')
                state['resolved']['evaluator']=isolation;self.store.save(state)
                if not Path(self.config.inputs).exists():
                    if ready:raise ValueError('Prepared inputs missing after completed preparation')
                    def prepare_inputs(end):
                        from transformers import AutoTokenizer
                        tokenizers={n:AutoTokenizer.from_pretrained(self.config.models[n].path,local_files_only=True,trust_remote_code=False,token=False) for n in MODELS}
                        prepare(self.config,tokenizers)
                        return dict(path=self.config.inputs)
                    self.once('preparation',prepare_inputs,reserve=False)
                with self.store.attempt('preflight/inputs',self.config,seconds=120,reserve=False):
                    data=validate_inputs(read(self.config.inputs))
                    expected_tokenizers={m:dict(identifier=self.config.models[m].identifier,revision=self.config.models[m].revision) for m in MODELS}
                    if data['sources'].get('tokenizers')!=expected_tokenizers:
                        raise ValueError('Prepared inputs use different or unresolved model tokenizer revisions')
                    facts=dict(sources=data['sources'],math_ids=sorted(data['math']),code_ids=sorted(data['code']),
                        file_facts=dict(size=Path(self.config.inputs).stat().st_size,mtime_ns=Path(self.config.inputs).stat().st_mtime_ns),
                        calibration={m:[s['id'] for s in data['tokens'][m]['calibration']] for m in MODELS},
                        test={m:[s['id'] for s in data['tokens'][m]['test']] for m in MODELS})
                    if 'inputs' in state['resolved'] and state['resolved']['inputs']!=facts:raise ValueError('Prepared source identities changed')
                    state['resolved']['inputs']=facts;self.store.save(state)
                if not state['freeze'] and not ready:
                    self.grader_probes(data)
                    while True:
                        try:
                            self.initial_stages(data,state)
                            break
                        except Exception as e:
                            import torch
                            batch=state['resolved'].get('batch_size',self.config.batch_size)
                            if not isinstance(e,torch.cuda.OutOfMemoryError) or batch==1:raise
                            # Only pre-freeze memory failures can reduce the one uniform quality batch.
                            state['resolved']['batch_size']=batch//2;self.store.save(state)
                            if self.runtime:self.runtime.close();self.runtime=None;self.loaded=None
                    estimate=self.estimate(data,state)
                    # Include completed cleanup in the preparation spending snapshot.
                    self.close()
                    with self.store.attempt('preparation/cleanup',self.config,seconds=CLEANUP_SECONDS,reserve=False,admit=False):
                        self.evaluator.reconcile()
                    remaining=self.store.remaining(self.config)
                    recommendation=choose_tier(estimate['seconds'],remaining,self.config.safety_factor,self.config.reserve_hours*3600)
                    state['preparation_completed_at']=self.store.utc()
                    state['admission']=dict(estimate,utc=state['preparation_completed_at'],
                        safety_factor=self.config.safety_factor,reserve_seconds=self.config.reserve_hours*3600,
                        required_seconds={t:estimate['seconds'][t]*self.config.safety_factor+self.config.reserve_hours*3600 for t in ('full','half')},
                        generation_counts={t:len(quality_tasks(list(data['math']),list(data['code']),t)) for t in ('full','half')},
                        remaining_seconds=remaining,spending=self.store.spending(),budget=state['budget'],recommendation=recommendation)
                    state.update(tier=None,freeze=False,decision_pending=True)
                    return self.pending(state)
                if not state['freeze']:
                    # Revalidate durable prerequisites, without repeating completed pilots.
                    self.grading_forecast(data)
                    with self.store.attempt('freeze/source',self.config,seconds=30,reserve=False):
                        execution_identity(self.store,state)
                    forecast=self.store.admission(state)
                    if not forecast['current']['fits'][tier]:
                        raise ValueError(f'Requested {tier} tier no longer fits current safety+reserve budget; decision remains pending')
                    approved=dict(state,tier=tier,freeze=True,status='incomplete',failure=None,decision_pending=False,
                        resolved=dict(state['resolved'],quality_tasks=quality_tasks(list(data['math']),list(data['code']),tier),sampling=SAMPLING),
                        operator_selection=dict(tier=tier,utc=self.store.utc(),mechanism='run --tier',
                            preparation_completed_at=state['preparation_completed_at'],forecast=forecast))
                    self.validate_approval(approved)
                    self.validate_frozen(data,approved)
                    # Approval, tier, membership and sampling commit in one atomic state replacement.
                    self.store.save(approved);state=approved
                self.validate_frozen(data,state)
                self.quality(data,state)
                self.diagnostics(data,state)
                from .inventory import missing_inventory
                with self.store.attempt('finalize/inventory',self.config,seconds=300,reserve=False):
                    missing=missing_inventory(self.store,state)
                if missing:raise RuntimeError(f'Incomplete required panel inventory: {missing[:5]}')
                state.update(status='complete',failure=None);self.store.save(state)
            except BaseException as e:
                status=state['status'] if state.get('decision_pending') else 'incomplete'
                state.update(status=status,failure=f'{type(e).__name__}: {e}');self.store.save(state)
                # The same command resumes committed stages; reports remain provider-free.
                self.close();self.report()
                raise
            finally:
                self.close()
            return self.report()
