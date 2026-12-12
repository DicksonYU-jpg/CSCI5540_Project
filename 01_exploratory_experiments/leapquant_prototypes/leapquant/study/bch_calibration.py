"""Streaming calibration/inspection/canaries for the constrained BCH reconstruction.

No trace allocation, downloads, or evaluation trajectories. Artifact equality uses
explicit fields/tensors and frozen input tokens, never digests.
"""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from leapquant.bch import ARMS, SPEC, signs
from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import StateAdapter, dense_update

SOLVER = dict(objective='log(E exp(x+y))+log(Q gamma exp(-x))+log(M exp(-y))',
              lower=.05, upper=20., residual=1e-5, feasibility=1e-6, iterations=2000,
              projection='box intersect zero-sum by bisection', dtype='float64', horizon=2048, period=16)


def project(z):
    lo, hi = 2*math.log(.05), 2*math.log(20.)
    left, right = z.amin(-1, keepdim=True)-hi, z.amax(-1, keepdim=True)-lo
    for _ in range(48):
        mid = (left+right)/2
        positive = (z-mid).clamp(lo, hi).sum(-1, keepdim=True) > 0
        left, right = torch.where(positive, mid, left), torch.where(positive, right, mid)
    return (z-(left+right)/2).clamp(lo, hi)


def objective_gradient(E, B, M, x, y):
    loge = E.log() + x.unsqueeze(-1) + y.unsqueeze(-2)
    a = torch.logsumexp(loge.flatten(-2), -1)
    lb, lm = B.log()-x, M.log()-y
    b, c = torch.logsumexp(lb, -1), torch.logsumexp(lm, -1)
    norm = (loge-a[..., None, None]).exp()
    return a+b+c, norm.sum(-1)-(lb-b[..., None]).exp(), norm.sum(-2)-(lm-c[..., None]).exp()


def solve(E, B, M, *, max_iterations=2000, wall_seconds=120.):
    """Batched projected gradient with per-head BB steps and Armijo backtracking.

    A zero total factor makes the original product identically zero: identity is
    explicit degeneracy, not convergence of an epsilon-modified objective.
    """
    if type(max_iterations) is not int or max_iterations < 0 or not 0 < wall_seconds < float('inf'):
        raise ValueError('Solver requires bounded nonnegative iterations and positive finite wall cutoff')
    start = time.monotonic()
    E, B, M = (t.detach().cpu().double() for t in (E,B,M))
    if E.ndim != 3 or B.shape != E.shape[:2] or M.shape != (E.shape[0], E.shape[2]):
        raise ValueError('Solver geometry')
    if any(not bool(torch.isfinite(t).all()) or bool((t < 0).any()) for t in (E,B,M)):
        raise ValueError('Nonfinite/negative statistics')
    degenerate = (E.sum((-1,-2)) == 0) | (B.sum(-1) == 0) | (M.sum(-1) == 0)
    h = E.shape[0]
    x, y = torch.zeros_like(B), torch.zeros_like(M)
    ids = (~degenerate).nonzero().flatten()
    reports = [dict(status='identity-degenerate', success=True, iterations=0, initial_objective=None,
                    final_objective=None, residual=0., feasibility=0.) for _ in range(h)]
    if ids.numel():
        e,b,m = E[ids],B[ids],M[ids]
        u,v = x[ids],y[ids]
        f,g,k = objective_gradient(e,b,m,u,v)
        initial = f.clone(); step = torch.full_like(f, 64.)
        done = torch.zeros_like(f, dtype=torch.bool); iters = torch.zeros_like(f, dtype=torch.long)
        for iteration in range(min(max_iterations, 2000)+1):
            residual = torch.maximum((project(u-g)-u).abs().amax(-1), (project(v-k)-v).abs().amax(-1))
            feasible = torch.maximum(u.sum(-1).abs(), v.sum(-1).abs())
            newly = (~done) & (residual <= 1e-5) & (feasible <= 1e-6) & f.isfinite()
            iters[newly] = iteration; done |= newly
            if bool(done.all()) or iteration == min(max_iterations, 2000) or time.monotonic()-start >= wall_seconds:
                iters[~done] = iteration
                break
            accepted = done.clone()
            for _ in range(60):
                nu,nv = project(u-step[:,None]*g), project(v-step[:,None]*k)
                nf,ng,nk = objective_gradient(e,b,m,nu,nv)
                slope = ((nu-u)*g).sum(-1)+((nv-v)*k).sum(-1)
                ok = nf.isfinite() & (nf <= f + 1e-4*slope + 1e-14)
                accepted |= ok
                if bool(accepted.all()): break
                step = torch.where(accepted, step, step/2)
            if not bool(accepted.all()):
                iters[~done] = iteration
                break
            du,dv,dg,dk = nu-u,nv-v,ng-g,nk-k
            ss = du.square().sum(-1)+dv.square().sum(-1)
            sy = (du*dg).sum(-1)+(dv*dk).sum(-1)
            step = torch.where(sy > 0, ss/sy.clamp_min(1e-300), step*2).clamp(1e-4,1e6)
            active = (~done)[:,None]
            u,v = torch.where(active,nu,u),torch.where(active,nv,v)
            f,g,k = objective_gradient(e,b,m,u,v)
        x[ids],y[ids] = u,v
        for n, head in enumerate(ids.tolist()):
            reports[head] = dict(status='converged' if bool(done[n]) else 'failed', success=bool(done[n]),
                                 iterations=int(iters[n]), initial_objective=float(initial[n]), final_objective=float(f[n]),
                                 residual=float(residual[n]), feasibility=float(feasible[n]))
    elapsed = time.monotonic()-start
    for r in reports: r['batch_solver_seconds'] = elapsed
    return (x/2).exp(), (y/2).exp(), reports


def gamma_from_rho(rho, horizon=2048, period=16):
    rho = rho.double().clamp(0,1-1e-6)
    z = rho.log()*2
    gamma = torch.expm1(z*horizon)/torch.expm1(z*period)
    return torch.where(z.abs() < 1e-12, torch.full_like(z,horizon/period), gamma)


class Statistics:
    def __init__(self, model, period=16):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNormGated
        self.period, self.states, self.steps, self.sums = period, {}, {}, {}
        for mod in model.modules():
            if not isinstance(mod,Qwen3_5GatedDeltaNet): continue
            h,k,v = mod.num_v_heads,mod.head_k_dim,mod.head_v_dim
            # Pinned real norm has a directly multiplicative weight, unlike the
            # separate Qwen3_5RMSNorm class's (1+weight) convention.
            if (not isinstance(mod.norm,Qwen3_5RMSNormGated) or mod.norm.weight.shape != (v,)
                    or mod.out_proj.weight.shape != (mod.hidden_size,h*v) or mod.out_proj.bias is not None):
                raise ValueError('Unsupported pinned output projection/norm geometry')
            weight = mod.out_proj.weight.detach().cpu().double().reshape(mod.hidden_size,h,v)
            norm = mod.norm.weight.detach().cpu().double()
            self.sums[str(mod.layer_idx)] = dict(E=torch.zeros(h,k,v,dtype=torch.float64),
                Q=torch.zeros(h,k,dtype=torch.float64), rho=torch.zeros(h,k,dtype=torch.float64),
                M=(weight*norm).square().sum(0), n=0, boundaries=0)

    def __call__(self, idx, event, value):
        idx = str(idx); s = self.sums[idx]
        if event == 'initial':
            if idx in self.states: raise ValueError('Repeated initial state within stream')
            self.states[idx] = value.detach().float().clone(); self.steps[idx] = 0
            return
        if event != 'step' or idx not in self.states: raise ValueError('Capture event ordering')
        q,k,v,g,b = value
        state = self.states[idx] = dense_update(self.states[idx],k,v,g,b)
        self.steps[idx] += 1
        s['Q'] += q.detach().cpu().double().square().sum(0)
        s['rho'] += (g.double().exp()[...,None]*(1-b.double()[...,None]*k.double().square())).cpu().sum(0)
        s['n'] += q.shape[0]
        if self.steps[idx] % self.period == 0:
            s['E'] += state.detach().cpu().double().square().sum(0)
            s['boundaries'] += state.shape[0]

    def end_stream(self, steps):
        if set(self.steps) != set(self.sums) or any(n != steps for n in self.steps.values()):
            raise ValueError('Incomplete capture stream')
        self.states.clear(); self.steps.clear()

    def finish(self):
        out = {}
        for idx,s in self.sums.items():
            if not s['n'] or not s['boundaries']: raise ValueError('Missing statistics')
            out[idx] = dict(E=s['E']/s['boundaries'], Q=s['Q']/s['n'], rho=(s['rho']/s['n']).clamp(0,1-1e-6), M=s['M'],
                            count=s['n'], boundaries=s['boundaries'])
            if any(not bool(out[idx][k].isfinite().all()) or bool((out[idx][k]<0).any()) for k in ('E','Q','rho','M')):
                raise ValueError('Invalid aggregated statistics')
        return out


def input_identity(config, data, geometry):
    from .tasks import validate_inputs
    validate_inputs(data, benchmark=config.benchmark)
    spec = config.models['9B']
    streams = data['tokens']['9B']['calibration']
    if len(streams) != 8 or any(len(s['tokens']) != 2080 for s in streams):
        raise ValueError('Require eight frozen 2080-token calibration streams')
    tokenizer = dict(identifier=spec.identifier,revision=spec.revision)
    if data['sources']['tokenizers']['9B'] != tokenizer: raise ValueError('Tokenizer revision mismatch')
    return dict(model=tokenizer, tokenizer=tokenizer, geometry=geometry,
                sources=data['sources'], streams=streams, prefill=32, steps=2048,
                spec=SPEC, solver=SOLVER, surrogate='projection energy with learned gated RMSNorm weight; excludes nonlinear normalization/gate sensitivity')


def fit(stats, wall_seconds=120.):
    layers = {}; ready = True
    for idx,s in stats.items():
        gamma = gamma_from_rho(s['rho'])
        full = solve(s['E'],s['Q']*gamma,s['M'],wall_seconds=wall_seconds)
        no = solve(s['E'],s['Q'],s['M'],wall_seconds=wall_seconds)
        h,k,v = s['E'].shape
        sk,sv = signs(idx,h,k,v)
        layers[idx] = dict(full=dict(wk=full[0],wv=full[1]), no_temporal=dict(wk=no[0],wv=no[1]),
                           sk=sk,sv=sv, full_solver=full[2], no_temporal_solver=no[2],
                           gamma=gamma, gamma_min=gamma.amin(-1), gamma_max=gamma.amax(-1),
                           gamma_std=gamma.std(-1,correction=0),
                           weight_difference=dict(wk=(full[0]-no[0]).abs().amax(-1), wv=(full[1]-no[1]).abs().amax(-1)))
        ready &= all(r['success'] for r in full[2]+no[2])
    return dict(schema=1,ready=ready,layers=layers,statistics=stats)


def validate_artifact(artifact, identity):
    if artifact.get('schema') != 1 or artifact.get('identity') != identity or artifact.get('ready') is not True:
        raise ValueError('Calibration readiness/identity mismatch')
    expected = identity['geometry']['linear_layers']
    if set(artifact['layers']) != set(expected) or set(artifact['statistics']) != set(expected):
        raise ValueError('Calibration layer coverage mismatch')
    for idx,geo in expected.items():
        h,k,v = geo['num_value_heads'],geo['key_dim'],geo['value_dim']
        layer=artifact['layers'][idx]; sk,sv=signs(idx,h,k,v)
        if not torch.equal(layer['sk'],sk) or not torch.equal(layer['sv'],sv): raise ValueError('Sign identity mismatch')
        s=artifact['statistics'][idx]
        if any(s[n].shape != shape or not bool(s[n].isfinite().all()) or bool((s[n]<0).any())
               for n,shape in [('E',(h,k,v)),('Q',(h,k)),('rho',(h,k)),('M',(h,v))]):
            raise ValueError('Raw statistics mismatch')
        if s['count'] != 8*2048 or s['boundaries'] != 8*128 or bool((s['rho']>1-1e-6).any()):
            raise ValueError('Statistics coverage/rho mismatch')
        gamma=gamma_from_rho(s['rho'])
        if any(not torch.equal(layer[n],t) for n,t in [('gamma',gamma),('gamma_min',gamma.amin(-1)),
                ('gamma_max',gamma.amax(-1)),('gamma_std',gamma.std(-1,correction=0))]):
            raise ValueError('Gamma diagnostics mismatch')
        for name,reports,B in [('full','full_solver',s['Q']*gamma_from_rho(s['rho'])),('no_temporal','no_temporal_solver',s['Q'])]:
            wk,wv=layer[name]['wk'],layer[name]['wv']
            if wk.shape != (h,k) or wv.shape != (h,v) or any(not bool(w.isfinite().all()) or bool(((w<.05)|(w>20.)).any()) for w in (wk,wv)):
                raise ValueError('Invalid fitted weights')
            x,y=2*wk.double().log(),2*wv.double().log()
            if max(float(x.sum(-1).abs().max()),float(y.sum(-1).abs().max()))>1e-6: raise ValueError('Weight feasibility')
            deg=(s['E'].sum((-1,-2))==0)|(B.sum(-1)==0)|(s['M'].sum(-1)==0)
            if len(layer[reports]) != h or not all(r['success'] for r in layer[reports]): raise ValueError('Solver failure')
            for head in deg.nonzero().flatten().tolist():
                if (layer[reports][head].get('status') != 'identity-degenerate'
                        or not bool((wk[head] == 1).all() and (wv[head] == 1).all())):
                    raise ValueError('Degenerate head must explicitly retain identity')
            ids=(~deg).nonzero().flatten()
            if ids.numel():
                f,g,j=objective_gradient(s['E'][ids],B[ids],s['M'][ids],x[ids],y[ids])
                residual=max(float((project(x[ids]-g)-x[ids]).abs().max()),float((project(y[ids]-j)-y[ids]).abs().max()))
                if not bool(f.isfinite().all()) or residual>1e-5: raise ValueError('Fitted objective residual')
                for n,head in enumerate(ids.tolist()):
                    report=layer[reports][head]
                    initial=objective_gradient(s['E'][head:head+1],B[head:head+1],s['M'][head:head+1],
                                               torch.zeros_like(x[head:head+1]),torch.zeros_like(y[head:head+1]))[0]
                    if (report.get('status')!='converged' or not 0<=report['iterations']<=2000
                            or abs(report['final_objective']-float(f[n]))>1e-8
                            or abs(report['initial_objective']-float(initial[0]))>1e-8
                            or not 0<=report['residual']<=1e-5 or not 0<=report['feasibility']<=1e-6
                            or not 0<=report['batch_solver_seconds']<float('inf')):
                        raise ValueError('Solver report differs from actual fitted objective')
        for name in ('wk','wv'):
            difference=(layer['full'][name]-layer['no_temporal'][name]).abs().amax(-1)
            if not torch.equal(layer['weight_difference'][name],difference):
                raise ValueError('Weight-difference diagnostics mismatch')
    return artifact


def vectors_for(artifact, arm):
    if arm not in ARMS: raise ValueError('Unknown arm')
    out={}
    for idx,s in artifact['layers'].items():
        w=s['full' if arm==ARMS[0] else 'no_temporal']
        out[idx]=dict(wk=w['wk'].float() if arm in ARMS[:2] else torch.ones_like(w['wk'],dtype=torch.float32),
                      wv=w['wv'].float() if arm in ARMS[:2] else torch.ones_like(w['wv'],dtype=torch.float32),sk=s['sk'],sv=s['sv'])
    return out


@torch.inference_mode()
def bch_smoke(runtime, data, cutoff=float('inf')):
    """Fixed development tokens: two boundaries plus a partial window, batch4."""
    from .tasks import prompt
    dev = next(d for d in data['dev'] if d['workload'] == 'math')
    tokens = runtime.tokens(prompt(dev, 'math'))
    tokens = (tokens * (72//len(tokens)+1))[:72]
    ids = torch.tensor(tokens, device=runtime.device)[None].expand(4,-1)
    reports = {}
    for arm in ARMS:
        if time.time() >= cutoff: raise TimeoutError('BCH smoke deadline')
        if runtime.device.type == 'cuda': torch.cuda.reset_peak_memory_stats(runtime.device)
        with runtime.adapter(dict(bch_arm=arm, **runtime.bch_settings)) as adapter:
            cache = adapter.make_cache()
            logits = runtime.model(input_ids=ids[:,:32], past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            if not bool(logits.isfinite().all()): raise ValueError('Nonfinite BCH prefill smoke')
            for t in range(40):
                if time.time() >= cutoff: raise TimeoutError('BCH smoke deadline')
                logits = runtime.model(input_ids=ids[:,32+t:33+t], past_key_values=cache, use_cache=True, logits_to_keep=1).logits
                if not bool(logits.isfinite().all()): raise ValueError('Nonfinite BCH cached smoke')
            state, memory = adapter.stats(), runtime.memory(cache,adapter)
            if (state['decode_steps'] != 40 or state['quantization_boundaries'] != 3*state['linear_layers']
                    or any(w.pending != 8 for w in adapter.windows.values())
                    or state['recurrent_state_bytes'] != sum(memory[k] for k in ('packed_codes','group_scales','transform_vectors','fp32_update_buffers'))):
                raise ValueError('BCH smoke boundary/storage validation')
            reports[arm] = dict(status='passed', input_kind='fixed development prompt tokens; teacher forced',
                                cached_steps=40, state=state, memory=memory,
                                logits_finite=True, comparison='finite mechanics only; no native-BF16/FP32 parity assertion')
    return dict(status='passed', arms=reports)


@torch.inference_mode()
def calibrate(runtime, config, data, *, wall_seconds=120.):
    identity=input_identity(config,data,runtime.signature)
    stats=Statistics(runtime.model)
    cutoff=__import__('datetime').datetime.fromisoformat(config.deadline).timestamp()
    for stream in identity['streams']:
        ids=torch.tensor(stream['tokens'],device=runtime.device)[None]
        with StateAdapter(runtime.model,'fp32',capture=stats) as adapter:
            cache=adapter.make_cache()
            runtime.model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True,logits_to_keep=1)
            for t in range(2048):
                if time.time()>=cutoff: raise TimeoutError('Calibration deadline')
                runtime.model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True,logits_to_keep=1)
        stats.end_stream(2048)
    result=fit(stats.finish(),wall_seconds)
    result['identity']=identity
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['calibrate','inspect','canary'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--artifact',required=True)
    parser.add_argument('--output',help='Canary receipt directory')
    parser.add_argument('--solver-wall-seconds',type=float,default=120.)
    args=parser.parse_args(argv)
    from .config import load
    from .store import read, atomic
    config=load(args.config); data=read(config.inputs); path=Path(args.artifact)
    if args.mode=='calibrate':
        if path.exists(): raise ValueError('Existing artifact; inspect rather than recalibrating')
        from .runtime import Runtime
        # Calibration deliberately loads without requiring its own artifact.
        config.bch=None
        runtime=Runtime.load(config,'9B')
        try: result=calibrate(runtime,config,data,wall_seconds=args.solver_wall_seconds)
        finally: runtime.close()
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream: torch.save(result,stream)
        if not result['ready']: raise RuntimeError('Solver failed; artifact not ready')
    elif args.mode=='inspect':
        artifact=torch.load(path,map_location='cpu',weights_only=True)
        expected=input_identity(config,data,artifact['identity']['geometry'])
        from .runtime import validate_assignment
        validate_assignment(expected['geometry'],'9B')
        validate_artifact(artifact,expected)
        print(json.dumps(dict(ready=True,identity=expected,solver={k:dict(full=v['full_solver'],no_temporal=v['no_temporal_solver']) for k,v in artifact['layers'].items()})))
    else:
        if not args.output or not config.bch or str(Path(config.bch['artifact']).resolve())!=str(path.resolve()):
            raise ValueError('Canary requires output and matching configured artifact')
        from .runtime import Runtime
        from .native_baseline import canary, lock, immutable
        from datetime import datetime
        config.arms=list(ARMS)
        with lock(Path(args.output)/'canary.lock'):
            runtime=Runtime.load(config,'9B')
            try:
                startup=runtime.startup_check(native_only=True)
                immutable(Path(args.output)/'startup.json',startup)
                immutable(Path(args.output)/'bch-smoke.json',bch_smoke(runtime,data,__import__('datetime').datetime.fromisoformat(config.deadline).timestamp()))
                for arm in ARMS:
                    canary(runtime,data,Path(args.output),datetime.fromisoformat(config.deadline).timestamp(),time.time,config,arm)
                atomic(Path(args.output)/'completion.json',dict(status='passed',arms=list(ARMS),artifact=str(path.resolve())))
            finally: runtime.close()
    return 0

if __name__=='__main__': raise SystemExit(main())
