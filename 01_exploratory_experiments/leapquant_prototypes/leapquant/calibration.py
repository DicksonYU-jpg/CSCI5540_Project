"""Independent-sequence frozen-input calibration, not a hardware/global optimizer."""
from dataclasses import replace
import hashlib
import math
import torch
from .core import WindowState


def modeled_bytes(shape,bits,window,rank):
    """Steady-window packed proxy; excludes initial zero dense boundary and temporaries."""
    batch,heads,key_dim,value_dim=shape
    rank=min(rank,key_dim,value_dim)
    return (math.ceil(batch*heads*key_dim*value_dim*bits/8)
        +4*batch*heads*(key_dim+value_dim+rank*(key_dim+value_dim))
        +4*window*batch*heads*(1+key_dim+value_dim))


@torch.inference_mode()
def calibrate_layer_sequences(sequences,base,bits,windows,threshold,layer_idx,objective='memory'):
    if objective not in ('memory','error'):raise ValueError('selection objective must be memory or error')
    if not sequences or not all(trace for _,trace in sequences):raise ValueError('Empty calibration layer trace')
    eligible_windows=[p for p in windows if all(len(trace)>2*p for _,trace in sequences)]
    if not eligible_windows:raise ValueError('Calibration too short: need more than 2*window tokens for at least one candidate')
    common_start=max(eligible_windows)
    common=[(identity,trace) for identity,trace in sequences if len(trace)>2*common_start]
    excluded=[dict(id=identity,tokens=len(trace),reason='insufficient coverage for largest eligible window')
              for identity,trace in sequences if len(trace)<=2*common_start]
    references={}
    for identity,trace in common:
        exact=WindowState(replace(base,quantize=False,online_window=False,online_precision=False),layer_idx)
        references[identity]=[exact.step(*entry) for entry in trace]
    trace=common[0][1]
    shape=(*trace[0][1].shape,trace[0][2].shape[-1])
    candidates=[]
    for b in bits:
        for p in windows:
            eligible=p in eligible_windows
            numerator=denominator=0.;items=[]
            if eligible:
                for identity,trace in common:
                    state=WindowState(replace(base,bits=b,window=p,min_window=min(base.min_window,p),
                        max_window=max(base.max_window,p),quantize=True,online_window=False,online_precision=False),layer_idx)
                    outputs=[state.step(*entry) for entry in trace]
                    reference=references[identity]
                    n=sum(float((a-r).square().sum()) for a,r in zip(outputs[common_start:],reference[common_start:]))
                    d=sum(float(r.square().sum()) for r in reference[common_start:])
                    numerator+=n;denominator+=d
                    items.append(dict(id=identity,tokens=len(trace),squared_error=n,reference_energy=d,
                        scored_samples=len(trace)-common_start,completed_boundaries=len(state.events)))
            error=numerator/max(denominator,1e-20) if eligible else None
            candidates.append(dict(bits=b,window=p,output_relative_mse=error,squared_error=numerator,reference_energy=denominator,
                score_start_token_zero_based=common_start,scored_samples=sum(i['scored_samples'] for i in items),
                scored_items=len(items),items=items,
                rejection_reason=None if eligible else 'every calibration example must have more than 2*window tokens',eligible=eligible,
                target_met=eligible and error<=threshold,
                modeled_steady_window_packed_bytes=modeled_bytes(shape,b,p,base.compensators)))
    valid=[c for c in candidates if c['eligible']]
    feasible=[c for c in valid if c['target_met']]
    if objective=='memory' and feasible:
        selected=min(feasible,key=lambda c:(c['modeled_steady_window_packed_bytes'],c['output_relative_mse'],c['bits'],c['window']))
    else:
        selected=min(valid,key=lambda c:(c['output_relative_mse'],c['modeled_steady_window_packed_bytes']))
    digest=hashlib.sha256()
    for identity,trace in sequences:
        digest.update(identity.encode())
        for entry in trace:
            for x in entry:digest.update(x.detach().cpu().contiguous().numpy().tobytes())
    return dict(bits=selected['bits'],window=selected['window'],target_met=selected['target_met'],objective=objective,
        selection=selected,candidates=candidates,trace_sha256=digest.hexdigest(),
        coverage=dict(scored_ids=[i for i,_ in common],excluded_items=excluded,
                      policy='all ready examples and same suffix across all eligible candidates; each needs >2*window tokens; state reset per example'))


def calibrate_layer(trace,base,bits,windows,threshold,layer_idx,objective='memory'):
    return calibrate_layer_sequences([('explicit-sequence',trace)],base,bits,windows,threshold,layer_idx,objective)
