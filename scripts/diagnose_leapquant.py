#!/usr/bin/env python3
"""Controlled one-shot/repeated/window and frozen-grid update-retention probes."""
import argparse
from dataclasses import asdict, replace
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from leapquant.policy import prepare_policy
from leapquant.core import WindowState, compress, relative_mse
from leapquant.experiment import add_arguments, load, config_from, metadata, run, logits_metrics, save


@torch.inference_mode()
def replay(trace, config, injection=None, layer_idx=0):
    engine = WindowState(config,layer_idx)
    states, outputs = [], []
    for t, data in enumerate(trace):
        outputs.append(engine.step(*data))
        states.append(engine.materialize().clone())
        if injection == t:
            # Inject once into a nonzero boundary, then continue with no further quantization.
            engine.boundary = compress(states[-1], config.bits, config.compensators)
            engine.unquantized_boundary = None
            engine.updates.clear()
            states[-1] = engine.materialize().clone()
    return engine, states, outputs


def frozen_grid_delta(base, updated, bits, rank):
    representation = compress(base, bits, rank)
    def encode(x):
        residual = x - representation.left @ representation.right
        codes = (residual / representation.smoothing / representation.scale).round()
        limit = 2**(bits-1)-1
        return codes.clamp(-limit,limit)*representation.scale*representation.smoothing
    truth = updated-base
    retained = encode(updated)-encode(base)
    return dict(relative_delta_error=relative_mse(retained,truth),
                retained_energy_ratio=float(retained.square().sum()/truth.square().sum().clamp_min(1e-20)),
                unchanged_fraction=float((retained==0).float().mean()),
                note='Frozen base scales/smoothing/compensators isolate grid effects; clipping included')


@torch.inference_mode()
def layer_probe(trace, args, layer_idx=0):
    config = config_from(args, quantize=False, online_window=False, online_precision=False)
    _, reference, outputs = replay(trace,config,layer_idx=layer_idx)
    injection = args.inject_after-1
    if not 0 <= injection < len(trace)-1:
        raise ValueError("inject-after must leave at least one later token; increase text/max-tokens")
    _, one_states, one_outputs = replay(trace,config,injection=injection,layer_idx=layer_idx)
    sweeps={}
    for p in args.windows:
        cfg = replace(config, quantize=True, window=p, min_window=min(args.min_window,p), max_window=max(args.max_window,p))
        engine, states, observed = replay(trace,cfg,layer_idx=layer_idx)
        sweeps[str(p)] = dict(state_relative_mse=[relative_mse(a,b) for a,b in zip(states,reference)],
            output_relative_mse=[relative_mse(a,b) for a,b in zip(observed,outputs)], events=engine.events,
            pending_updates=len(engine.updates),
            post_first_boundary_tokens=max(0,len(trace)-p),
            sufficient_boundaries=len(engine.events)>=2)
    retention={}
    base=reference[injection]
    # Roll the same future frozen inputs from base; compare final state with its decay-only propagation.
    for p in args.windows:
        available=trace[injection+1:injection+1+p]
        if len(available)<p:
            continue
        state=base.clone()
        propagated=base.clone()
        for q,k,v,g,beta in available:
            decay=g.exp()[...,None,None]
            propagated=propagated*decay
            state=state*decay
            delta=(v-(state*k.unsqueeze(-1)).sum(-2))*beta.unsqueeze(-1)
            state=state+k.unsqueeze(-1)*delta.unsqueeze(-2)
        retention[str(p)]=frozen_grid_delta(propagated,state,args.bits,args.compensators)
    digest=hashlib.sha256()
    for entry in trace:
        for x in entry:
            digest.update(x.contiguous().numpy().tobytes())
    return dict(trace_sha256=digest.hexdigest(),steps=len(trace), injection_after_token=injection+1,
        one_shot=dict(immediate_state_relative_mse=relative_mse(one_states[injection],reference[injection]),
                      state_relative_mse=[relative_mse(a,b) for a,b in zip(one_states,reference)],
                      output_relative_mse=[relative_mse(a,b) for a,b in zip(one_outputs,outputs)],
                      note='Injection occurs after readout; injected token output is unchanged, future outputs carry error'),
        repeated=sweeps, update_retention=retention)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.set_defaults(output='output/leapquant/diagnostics.json',max_tokens=128)
    parser.add_argument('--windows',type=int,nargs='+',default=[4,8,16,32])
    parser.add_argument('--inject-after',type=int,default=8)
    args=parser.parse_args()
    if any(p<1 for p in args.windows) or args.inject_after<1:
        parser.error('windows and inject-after must be positive')
    model,ids=load(args)
    if args.cases:
        from leapquant.evaluation import evaluate_cases
        report=evaluate_cases(args,model,args.cases)
        probes={}
        exact_config=config_from(args,quantize=False,online_window=False,online_precision=False)
        for case in args.cases:
            if case['provenance']['status']!='ready':
                probes[case['id']]=dict(status=case['provenance']['status']);continue
            if case['ids'].shape[1] <= args.inject_after:
                probes[case['id']]=dict(status='skipped_injection_coverage');continue
            _,_,traces,_=run(model,case['ids'],exact_config,capture=True)
            probes[case['id']]=dict(status='ok',layers={str(i):layer_probe(trace,args,layer_idx=i) for i,trace in traces.items()})
        report['controlled_probes']=probes
        report['probe_note']='Each benchmark example has fresh state/cache; controlled probes disable layerwise/online controls'
        save(args.output,report);print(args.output);return
    base=config_from(args)
    _,policy,profile=prepare_policy(args,model,ids,base)
    baseline,_,_,_=run(model,ids)
    exact,_,traces,_=run(model,ids,config_from(args,quantize=False,online_window=False,online_precision=False),capture=True)
    layers={str(i):layer_probe(trace,args,layer_idx=i) for i,trace in traces.items()}
    variants={}
    combinations=[(False,False),(False,True),(True,False),(True,True)] if profile else [(False,False)]
    for dynamic,mixed in combinations:
        from leapquant.policy import resolve_policy,model_signature
        config=config_from(args,online_window=False,online_precision=False)
        resolved=resolve_policy(config,model_signature(model)['linear_layers'],profile,dynamic,mixed)
        logits,events,_,elapsed=run(model,ids,resolved)
        from leapquant.budget import selected_budget
        variants[f'layer_windows={dynamic},layer_bits={mixed}']=dict(budget=selected_budget(profile,config,dynamic,mixed) if profile else dict(constrained=False),config=asdict(config),
            metrics=logits_metrics(logits,baseline,ids),layers=events,reference_wall_seconds=elapsed)
    if args.online_window or args.online_precision:
        logits,events,_,elapsed=run(model,ids,base)
        variants['separate_online_experiment']=dict(config=asdict(base),metrics=logits_metrics(logits,baseline,ids),
            layers=events,reference_wall_seconds=elapsed)
    result=dict(metadata=metadata(args,model,ids),policy=policy,
        omitted_variants=None if profile else "Offline layerwise variants omitted; run calibrate_leapquant.py then pass --layer-policy",
        unquantized_adapter_metrics=logits_metrics(exact,baseline,ids),layers=layers,variants=variants,
        interpretation='One-shot probes local distortion/persistence; repeated window sweeps probe frequency effects. '
          'Frozen layer inputs isolate recurrence, not interlayer/autoregressive feedback. '
          'Small samples/short traces cannot establish benchmark accuracy or a definitive bottleneck.')
    save(args.output,result)
    print(args.output)
    print({k:v['metrics']['mean_kl'] for k,v in variants.items()})


if __name__=='__main__':
    main()
