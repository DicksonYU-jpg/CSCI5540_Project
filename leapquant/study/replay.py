"""Chunked frozen-input capture, common compressor calibration and GDN diagnostics."""
import math
import os
from pathlib import Path
import torch
from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import compress, FORMAT
from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import _Window,dense_update
from leapquant.theory import estimate_layer, candidate_metrics,validate_estimates
from leapquant.budget import candidate_options, reference_budget, solve_mckp_two, allocation_report, costs
from .config import BITS, WINDOWS, RANK, MIN_SNR
from .store import atomic, read


def _sync_directory(path):
    fd=os.open(path,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def _tensor(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.pending')
    torch.save(value,tmp)
    with tmp.open('rb') as f:os.fsync(f.fileno())
    os.replace(tmp,path);_sync_directory(path.parent)


def reset_incomplete_capture(path,identity,signature,tokens):
    """Remove only explicitly recognized regenerable files of this interrupted capture."""
    import re
    path=Path(path)
    if path.is_symlink():raise ValueError('Refuse symlink capture directory')
    marker=path/'manifest.json'
    if not marker.is_file():raise ValueError('Refuse unowned capture directory without manifest')
    manifest=read(marker)
    if (manifest.get('schema')!=1 or manifest.get('complete') or manifest.get('identity')!=identity
            or manifest.get('signature')!=signature or manifest.get('tokens')!=tokens):
        raise ValueError('Refuse capture cleanup with conflicting ownership/completeness facts')
    layers=set(signature['linear_layers'])
    for file in path.iterdir():
        if file.name in ('manifest.json','manifest.json.pending'):continue
        match=re.fullmatch(r'(?:initial-(\d+)|layer-(\d+)-\d{5})\.pt',file.name)
        if file.is_symlink() or not file.is_file() or not match or (match[1] or match[2]) not in layers:
            raise ValueError('Refuse unknown files in interrupted capture')
    for file in path.iterdir():file.unlink()
    path.rmdir();_sync_directory(path.parent)


def propagate(state,k,g,beta):
    decayed=state*g.exp()[...,None,None]
    return decayed-k.unsqueeze(-1)*(beta.unsqueeze(-1)*(decayed*k.unsqueeze(-1)).sum(-2)).unsqueeze(-2)


def advance(state,k,v,g,beta):
    return dense_update(state,k,v,g,beta)


def scratch_bytes(signature,steps):
    return 4*sum(s['num_value_heads']*(s['key_dim']*s['value_dim']+steps*(2*s['key_dim']+s['value_dim']+2))
                 for s in signature['linear_layers'].values())


class Capture:
    """At most chunk_size entries per layer. Initial state survives trace cleanup."""
    def __init__(self,path,signature,identity,tokens,chunk_size=64):
        self.path=Path(path)
        if self.path.is_symlink():raise ValueError('Refuse symlink capture directory')
        self.path.mkdir(parents=True,exist_ok=True)
        if any(self.path.iterdir()):raise ValueError('Capture directory must be empty or safely reset first')
        self.signature=signature;self.identity=identity;self.tokens=tokens;self.chunk_size=chunk_size
        self.buffers={i:[] for i in signature['linear_layers']}
        self.files={i:[] for i in self.buffers};self.counts=dict.fromkeys(self.buffers,0)
        self.initials=set()
        atomic(self.path/'manifest.json',dict(schema=1,complete=False,identity=identity,tokens=tokens,
            signature=signature,chunk_size=chunk_size,format=FORMAT,rank=RANK))

    def __call__(self,idx,event,value):
        idx=str(idx)
        if idx not in self.buffers:raise ValueError('Unexpected capture layer')
        if event=='initial':
            if idx in self.initials:raise ValueError('Repeated capture initial state')
            torch.save(value.detach().cpu().float(),self.path/f'initial-{idx}.pt');self.initials.add(idx)
        elif event=='step':
            self.buffers[idx].append(tuple(t.detach().cpu().float().clone() for t in value))
            self.counts[idx]+=1
            if len(self.buffers[idx])>=self.chunk_size:self.flush(idx)
        else:raise ValueError('Unexpected capture event')

    def flush(self,idx):
        rows=self.buffers[idx]
        if not rows:return
        name=f'layer-{idx}-{len(self.files[idx]):05d}.pt'
        torch.save(tuple(torch.stack([r[j] for r in rows]) for j in range(5)),self.path/name)
        self.files[idx].append(name);self.buffers[idx]=[]

    def finish(self,steps):
        if set(self.initials)!=set(self.buffers) or any(n!=steps for n in self.counts.values()):
            raise ValueError('Incomplete capture; exact recurrent-step count required')
        for idx in self.buffers:self.flush(idx)
        # fsync all data before publishing the sole completeness marker.
        import os
        for p in self.path.glob('*.pt'):
            with p.open('rb') as f:os.fsync(f.fileno())
        atomic(self.path/'manifest.json',dict(schema=1,complete=True,identity=self.identity,tokens=self.tokens,
               steps=steps,signature=self.signature,chunk_size=self.chunk_size,files=self.files,
               quantizer=FORMAT,rank=RANK))
        return self.path


class Trace:
    def __init__(self,path,idx,limit=None):
        self.path=Path(path);self.idx=str(idx);self.manifest=read(self.path/'manifest.json')
        if not self.manifest['complete'] or self.manifest.get('traces_deleted'):raise ValueError('Capture unavailable')
        self.length=min(limit or self.manifest['steps'],self.manifest['steps'])

    def __len__(self):return self.length
    def __getitem__(self,i):
        if i!=0:raise IndexError('Only the first streaming item is addressable')
        return next(iter(self))
    def initial(self):return torch.load(self.path/f'initial-{self.idx}.pt',weights_only=True,map_location='cpu')
    def __iter__(self):
        seen=0
        for name in self.manifest['files'][self.idx]:
            chunk=torch.load(self.path/name,weights_only=True,map_location='cpu')
            if any(x.shape[0]>self.manifest['chunk_size'] for x in chunk):raise ValueError('Oversized trace chunk')
            for row in zip(*chunk):
                if seen>=self.length:return
                yield row;seen+=1
        if seen<self.length:raise ValueError('Truncated trace')


def release_trace(path,summary_path):
    """Only named regenerable chunks from this committed capture may be removed."""
    path=Path(path)
    if not Path(summary_path).is_file():raise ValueError('Durable summary required before trace cleanup')
    manifest=read(path/'manifest.json')
    for names in manifest['files'].values():
        for name in names:
            if Path(name).name!=name or not name.startswith('layer-'):raise ValueError('Unsafe trace name')
            (path/name).unlink(missing_ok=True)
    manifest['traces_deleted']=True
    atomic(path/'manifest.json',manifest)


@torch.inference_mode()
def replay(trace,bits,window,*,curve_path=None,theory=None,selected=False,evidence_path=None,curve_identity=None):
    exact=trace.initial().float().clone()
    boundary_noise=[]
    def observe_boundary(state,boundary):
        boundary_noise[:]=[boundary.restore().double()-state.double()]
    engine=_Window(bits,window,RANK,observe=observe_boundary) if bits else None
    if engine:engine.start(exact)
    approximate=engine.materialize() if engine else exact.clone()
    error=approximate.double()-exact.double()
    initial_error=float(error.double().square().sum())
    bound=float(error.double().norm());max_residual=max_readout_residual=0.;out_error=out_energy=state_error=state_energy=0.
    noise_sum=torch.zeros_like(exact[:,:2],dtype=torch.float64) if selected else None
    previous_noise=torch.zeros_like(noise_sum) if selected else None
    lag_current_sum=torch.zeros_like(noise_sum) if selected else None
    lag_previous_sum=torch.zeros_like(noise_sum) if selected else None
    noise_count=0;cross=correlation=0.;proxy_exceed=0;proxy_sum=0.;curve=[]
    innovation_energy=adjacent_current=adjacent_previous=delta_erasure=0.;adjacent_pairs=0
    evidence={'initial_error_first_two_heads':error[:,:2].clone()} if selected else {}
    if selected and curve_identity is not None:evidence.update(identity=curve_identity,steps=len(trace))
    proxy=None;proxy_extrapolated=False
    if theory and bits:
        validate_estimates(theory)
        if str(window) in theory['window_signal_energy']:
            proxy=candidate_metrics(theory,bits,window,MIN_SNR)['score']
        else:
            # Eq22 uses calibrated shared noise and mean log gates. The p1
            # diagnostic is outside the allocation grid: report this explicitly,
            # and do not invent an unmeasured signal/SNR screen for it.
            proxy_extrapolated=True
            proxy=math.fsum(noise/-math.expm1(2*window*gate)
                for gates,noises in zip(theory['mean_log_alpha'],theory['noise_by_bits'][str(bits)]) for gate,noise in zip(gates,noises))
    stream=None
    if curve_path:
        Path(curve_path).parent.mkdir(parents=True,exist_ok=True)
        stream=Path(str(curve_path)+'.pending').open('w')
    try:
        for t,(q,k,v,g,beta) in enumerate(trace,1):
            boundary_noise.clear()
            before=propagate(error,k.double(),g.double(),beta.double())
            delta_erasure+=float((before-error*g.double().exp()[...,None,None]).square().sum())
            exact=advance(exact,k,v,g,beta)
            pre=advance(approximate,k,v,g,beta)
            output=_Window._readout(q,pre)
            if engine:
                runtime_output=engine.step(q,k,v,g,beta)
                approximate=engine.materialize()
                max_readout_residual=max(max_readout_residual,float((runtime_output-output).abs().max()))
            else:approximate=pre
            # Eta is ONLY actual compressor noise; floating reconstruction/update
            # roundoff remains visible in the numerical recursion residual.
            innovation=boundary_noise[0] if boundary_noise else torch.zeros_like(before)
            after=approximate.double()-exact.double()
            residual=after-before-innovation
            max_residual=max(max_residual,float(residual.abs().max()))
            oe=float((runtime_output.double()-_Window._readout(q,exact).double()).square().sum()) if engine else float(_Window._readout(q.double(),pre.double()-exact.double()).square().sum())
            re=float(_Window._readout(q,exact).double().square().sum())
            se=float(after.double().square().sum());energy=float(exact.double().square().sum())
            out_error+=oe;out_energy+=re;state_error+=se;state_energy+=energy
            # Observed-innovation ex-post norm envelope, including E0, decay AND delta erasure.
            # Use the actual spectrum, retaining native normalization roundoff.
            if bool((beta<0).any() or (beta>=2).any()) or not bool(torch.isfinite(k).all()):
                raise ValueError('Invalid contraction fixture')
            eigen=(1-beta.double()*k.double().square().sum(-1)).abs()
            transition_norm=math.nextafter(float((g.double().exp()*torch.maximum(torch.ones_like(eigen),eigen)).max()),math.inf)
            bound=transition_norm*bound+float(innovation.double().norm())+float(residual.double().norm())
            if selected and engine and t%window==0:
                eta=innovation[:,:2].double();prev=before[:,:2].double()
                noise_sum[:,:2]+=eta;noise_count+=1
                innovation_energy+=float(eta.square().sum())
                cross+=float((eta*prev).sum())
                if noise_count>1:
                    correlation+=float((eta*previous_noise[:,:2]).sum())
                    adjacent_current+=float(eta.square().sum());adjacent_previous+=float(previous_noise[:,:2].square().sum())
                    lag_current_sum+=eta;lag_previous_sum+=previous_noise[:,:2]
                    adjacent_pairs+=1
                previous_noise[:,:2]=eta
                if t in (window,2*window):
                    evidence[f'innovation_step_{t}']=eta.float().clone()
                    evidence[f'pre_error_step_{t}']=(pre-exact)[:,:2].clone()
            if proxy is not None:proxy_exceed+=int(se>proxy);proxy_sum+=se/max(proxy,1e-300)
            row=dict(step=t,output_error=oe,output_reference_energy=re,state_error=se,state_reference_energy=energy,
                     pre_state_error=float((pre-exact).double().square().sum()),innovation_energy=float(innovation.double().square().sum()),
                     recursion_residual=float(residual.abs().max()),recursion_residual_max=max_residual,
                     observed_transition_norm=transition_norm,ex_post_norm_bound=bound,calibrated_proxy=proxy)
            if curve_identity is not None and t==1:row['identity']=curve_identity
            if stream:
                import json
                stream.write(json.dumps(row,allow_nan=False)+'\n')
            elif len(curve)<64:curve.append(row)
            error=after
    finally:
        if stream:
            import os
            stream.flush();os.fsync(stream.fileno());stream.close()
    if curve_path:
        os.replace(str(curve_path)+'.pending',curve_path);_sync_directory(Path(curve_path).parent)
    if selected and evidence_path:
        Path(evidence_path).parent.mkdir(parents=True,exist_ok=True)
        evidence['mean_innovation_first_two_heads']=(noise_sum/max(noise_count,1))[:,:2]
        evidence['lag_current_sum']=lag_current_sum;evidence['lag_previous_sum']=lag_previous_sum
        _tensor(evidence_path,evidence)
    centered_cross=centered_current=centered_previous=lag_correlation=None
    if selected and adjacent_pairs:
        centered_cross=correlation-float((lag_current_sum*lag_previous_sum).sum())/adjacent_pairs
        centered_current=max(0,adjacent_current-float(lag_current_sum.square().sum())/adjacent_pairs)
        centered_previous=max(0,adjacent_previous-float(lag_previous_sum.square().sum())/adjacent_pairs)
        if centered_current and centered_previous:lag_correlation=centered_cross/math.sqrt(centered_current*centered_previous)
    return dict(steps=len(trace),bits=bits,window=window,rank=RANK,format=FORMAT if bits else 'fp32',
        initial_state_error=initial_error,output_squared_error=out_error,output_reference_energy=out_energy,
        output_relative_mse=out_error/max(out_energy,1e-30),state_squared_error=state_error,state_reference_energy=state_energy,
        recursion_residual=max_residual,readout_roundoff_residual=max_readout_residual,ex_post_norm_bound=bound,proxy_ratio_mean=proxy_sum/len(trace) if proxy is not None else None,
        proxy_exceedances=proxy_exceed if proxy is not None else None,
        proxy_window_outside_calibration_grid=proxy_extrapolated,
        diagnostic_heads=list(range(min(2,exact.shape[1]))) if selected else [],innovation_samples=noise_count,
        innovation_mean_squared_norm=float((noise_sum/max(noise_count,1)).square().sum()) if selected else None,
        innovation_propagated_error_inner_product=cross if selected else None,
        adjacent_innovation_inner_product=correlation if selected else None,
        innovation_energy_sum=innovation_energy if selected else None,adjacent_pairs=adjacent_pairs if selected else None,
        adjacent_current_energy=adjacent_current if selected else None,adjacent_previous_energy=adjacent_previous if selected else None,
        centered_adjacent_inner_product=centered_cross,centered_adjacent_current_energy=centered_current,
        centered_adjacent_previous_energy=centered_previous,centered_adjacent_correlation=lag_correlation,
        delta_erasure_effect_energy=delta_erasure,evidence=str(evidence_path) if selected and evidence_path else None,
        curves=str(curve_path) if curve_path else curve,
        interpretation='Numerical recursion residual includes FP32 roundoff; Eq22 proxy is descriptive; observed-innovation norm envelope is ex-post and includes measured roundoff residuals.')


@torch.inference_mode()
def calibrate_measurements(paths,signature):
    layers={}
    for idx,shape in sorted(signature['linear_layers'].items(),key=lambda p:int(p[0])):
        sequences=[(read(Path(p)/'manifest.json')['identity']['id'],Trace(p,idx)) for p in paths]
        initials={identity:trace.initial() for identity,trace in sequences}
        estimates=estimate_layer(sequences,BITS,WINDOWS,RANK,compressor=compress,quantizer_format=FORMAT,initial_states=initials)
        candidates=[]
        for b in BITS:
            for p in WINDOWS:
                rows=[replay(trace,b,p) for _,trace in sequences]
                n=sum(r['output_squared_error'] for r in rows);d=sum(r['output_reference_energy'] for r in rows)
                candidates.append(dict(bits=b,window=p,eligible=True,output_relative_mse=n/max(d,1e-30),
                    squared_error=n,reference_energy=d,scored_samples=sum(r['steps'] for r in rows),
                    initial_state_squared_error=sum(r['initial_state_error'] for r in rows),
                    modeled_steady_window_packed_bytes=costs(shape,b,p,RANK)['state'],
                    theoretical=candidate_metrics(estimates,b,p,MIN_SNR)))
        layers[idx]=dict(theory=estimates,candidates=candidates)
    return layers


def allocate(layers,signature,*,arms=('F','U','J','P','W','E')):
    budget=reference_budget(signature,RANK,bits=6,window=16,precision_bits=6)
    policies={'F':None,'U':{i:dict(bits=6,window=16) for i in layers}}
    allocations={}
    # The mandatory U control is never passed through a theoretical optimizer.
    for arm,mode,objective in [('J','joint','theoretical'),('P','precision','theoretical'),('W','window','theoretical'),('E','joint','empirical')]:
        if arm not in arms:continue
        try:
            options=candidate_options(layers,signature,RANK,mode,6,16,objective,MIN_SNR)
            policy,_,_=solve_mckp_two(options,budget['limit_bytes'],budget['precision']['limit_bit_units'])
        except ValueError as error:
            rejected=[f"layer{idx} b{c['bits']} p{c['window']}: {c['theoretical']['rejection_reason']}, SNR={c['theoretical']['layer_snr']}"
                for idx,layer in layers.items() for c in layer['candidates'] if not c['theoretical']['feasible']]
            raise ValueError(f'Arm{arm} selection failed with min_snr={MIN_SNR}, buffer cap={budget["limit_bytes"]}, precision cap={budget["precision"]["limit_bit_units"]}: {error}. '
                +'First measured rejections: '+'; '.join(rejected[:3])+'; full measurements remain in calibration layer records') from error
        policies[arm]=policy
        allocations[arm]=allocation_report(policy,options,'buffer',budget['limit_bytes'],budget['precision'],objective)
    return dict(format=FORMAT,rank=RANK,layers=layers,budget=budget,policies=policies,allocations=allocations,
                U_diagnostics={i:candidate_metrics(l['theory'],6,16,MIN_SNR) for i,l in layers.items()})


def calibrate(paths,signature):
    return allocate(calibrate_measurements(paths,signature),signature)
