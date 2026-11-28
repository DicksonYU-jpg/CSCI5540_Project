"""Frozen-input, per-layer offline selection; not hardware/global optimization."""
from dataclasses import replace
import hashlib
import math
import torch
from .core import WindowState


def modeled_bytes(shape,bits,window,rank):
    """Steady-window logical persistent proxy (excludes initial zero dense boundary): packed boundary+FP32 metadata/lowrank+full tuple buffer."""
    batch,heads,key_dim,value_dim=shape
    rank=min(rank,key_dim,value_dim)
    boundary=math.ceil(batch*heads*key_dim*value_dim*bits/8)
    metadata=4*batch*heads*(key_dim+value_dim+rank*(key_dim+value_dim))
    buffer=4*window*batch*heads*(1+key_dim+value_dim)
    return boundary+metadata+buffer


@torch.inference_mode()
def calibrate_layer(trace,base,bits,windows,threshold,layer_idx):
    if not trace:
        raise ValueError('Empty calibration layer trace')
    exact=WindowState(replace(base,quantize=False,online_window=False,online_precision=False),layer_idx)
    reference=[exact.step(*entry) for entry in trace]
    candidates=[]
    eligible_windows=[p for p in windows if len(trace)>2*p]
    common_start=max(eligible_windows) if eligible_windows else 0
    shape=(*trace[0][1].shape,trace[0][2].shape[-1])
    for b in bits:
        for p in windows:
            cfg=replace(base,bits=b,window=p,min_window=min(base.min_window,p),max_window=max(base.max_window,p),
                        quantize=True,online_window=False,online_precision=False)
            state=WindowState(cfg,layer_idx)
            outputs=[state.step(*entry) for entry in trace]
            # Require two boundaries plus at least one readout influenced by the second boundary.
            eligible=len(trace)>2*p
            start=common_start
            numerator=sum(float((a-r).square().sum()) for a,r in zip(outputs[start:],reference[start:]))
            denominator=sum(float(r.square().sum()) for r in reference[start:])
            error=numerator/max(denominator,1e-20) if eligible else None
            candidates.append(dict(bits=b,window=p,output_relative_mse=error,
                score_start_token_zero_based=start,scored_samples=len(trace)-start if eligible else 0,
                rejection_reason=None if eligible else 'need more than 2*window tokens',
                post_boundary_samples=max(0,len(trace)-p),completed_boundaries=len(state.events),eligible=eligible,
                target_met=eligible and error<=threshold,
                modeled_steady_window_packed_bytes=modeled_bytes(shape,b,p,base.compensators)))
    valid=[c for c in candidates if c['eligible']]
    if not valid:
        raise ValueError('Calibration too short: need more than 2*window tokens for at least one candidate')
    feasible=[c for c in valid if c['target_met']]
    if feasible:
        selected=min(feasible,key=lambda c:(c['modeled_steady_window_packed_bytes'],c['output_relative_mse'],c['bits'],c['window']))
    else:
        selected=min(valid,key=lambda c:(c['output_relative_mse'],c['modeled_steady_window_packed_bytes']))
    digest=hashlib.sha256()
    for entry in trace:
        for x in entry:
            digest.update(x.detach().cpu().contiguous().numpy().tobytes())
    return dict(bits=selected['bits'],window=selected['window'],target_met=selected['target_met'],
                selection=selected,candidates=candidates,trace_sha256=digest.hexdigest())
