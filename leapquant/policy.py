"""Offline per-layer policies. Resolution is pure; no choices change during decode."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import torch
from .core import LeapConfig

SCHEMA_VERSION = 1


def token_hash(ids):
    return hashlib.sha256(ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def model_identity(args, model):
    revision = getattr(args,'resolved_revision',None) or getattr(model.config, '_commit_hash', None)
    if args.tiny:
        return dict(identifier='random-tiny-qwen3.5', revision=f'seed:{args.seed}')
    return dict(identifier=args.model, revision=revision or args.revision)


def model_signature(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
    layers = {str(m.layer_idx): dict(num_value_heads=m.num_v_heads, num_key_heads=m.num_k_heads,
                 key_dim=m.head_k_dim, value_dim=m.head_v_dim)
              for m in model.modules() if isinstance(m,Qwen3_5GatedDeltaNet)}
    if not layers:
        raise ValueError('No supported Qwen3.5 linear layers')
    text=model.config.get_text_config()
    return dict(linear_layers=layers, hidden_size=text.hidden_size, vocab_size=text.vocab_size,
                layer_types=list(text.layer_types))


def validate_profile(profile, identity, signature):
    if not isinstance(profile,dict) or type(profile.get('schema_version')) is not int or profile.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported layer-policy schema_version; recalibrate this profile')
    if profile.get('model') != identity:
        raise ValueError('Layer-policy model identifier/revision differs; use the same checkpoint or recalibrate')
    if profile.get('model_signature') != signature:
        raise ValueError('Layer-policy model shape/layer signature differs; recalibrate')
    expected=set(signature['linear_layers'])
    layers=profile.get('layers')
    if not isinstance(layers,dict) or set(layers)!=expected:
        raise ValueError('Layer-policy must include exactly all linear layer IDs, and no full-attention IDs')
    for idx,entry in layers.items():
        if not isinstance(entry,dict) or type(entry.get('bits')) is not int or entry['bits'] not in (4,6,8):
            raise ValueError(f'Invalid bits in layer {idx}')
        if type(entry.get('window')) is not int or entry['window']<1:
            raise ValueError(f'Invalid window in layer {idx}')
    representation=profile.get('representation')
    if not isinstance(representation,dict) or representation.get('format') != 'symmetric-row-smoothed-svd-fp32-v1':
        raise ValueError('Layer-policy representation format is unsupported; recalibrate')
    if type(representation.get('compensators')) is not int or representation['compensators'] < 0:
        raise ValueError('Layer-policy compensators must be a nonnegative integer')
    calibration=profile.get('calibration')
    if not isinstance(calibration,dict) or not isinstance(calibration.get('token_ids_sha256'),str):
        raise ValueError('Layer-policy is missing calibration provenance')
    from .budget import validate_budget
    if profile.get('selection',{}).get('objective')=='budget' and 'budget' not in profile:
        raise ValueError('Budget-selected profile is missing its budget metadata')
    validate_budget(profile,signature)
    return profile


def read_profile(path, identity, signature):
    profile=json.loads(Path(path).read_text())
    if isinstance(profile,dict) and profile.get('kind')=='leapquant-precision-budget-sweep':
        raise ValueError('This is a precision-budget sweep index; choose a listed -b4/-b6/-b8 profile for --layer-policy')
    return validate_profile(profile,identity,signature)


def resolve_policy(base, layer_ids, profile=None, dynamic_window=False, mixed_precision=False):
    if (dynamic_window or mixed_precision) and profile is None:
        raise ValueError('--dynamic-window/--mixed-precision require --layer-policy; run scripts/calibrate_leapquant.py first')
    if profile is not None and (base.online_window or base.online_precision):
        raise ValueError('Offline layer policies cannot be combined with --online-window/--online-precision')
    from .budget import selected_budget
    budget_report=selected_budget(profile,base,dynamic_window,mixed_precision) if profile else None
    allocation=budget_report['layers'] if budget_report and budget_report['constrained'] else None
    resolved={}
    for idx in layer_ids:
        entry=profile['layers'][str(idx)] if profile else {}
        p=allocation[str(idx)]['window'] if allocation else entry['window'] if dynamic_window else base.window
        b=allocation[str(idx)]['bits'] if allocation else entry['bits'] if mixed_precision else base.bits
        resolved[int(idx)]=replace(base,bits=b,window=p,min_window=min(base.min_window,p),max_window=max(base.max_window,p))
    return resolved


def prepare_policy(args, model, ids, base):
    if (args.dynamic_window or args.mixed_precision) and (args.online_window or args.online_precision):
        raise ValueError('Offline per-layer switches and online switches are separate experiments')
    signature=model_signature(model)
    profile=read_profile(args.layer_policy,model_identity(args,model),signature) if args.layer_policy else None
    if profile and (profile.get('representation',{}).get('compensators') != base.compensators or
                    profile.get('representation',{}).get('format') != 'symmetric-row-smoothed-svd-fp32-v1'):
        raise ValueError('Layer-policy compensator count or representation format differs; use the calibration setting or recalibrate')
    resolved=resolve_policy(base,signature['linear_layers'],profile,args.dynamic_window,args.mixed_precision)
    reused=bool(profile and profile['calibration']['token_ids_sha256']==token_hash(ids))
    from .benchmarks import check_calibration_overlap
    overlap=check_calibration_overlap(profile['calibration'],getattr(args,'corpus',None)) if profile else dict(checked=False,warning='No calibration profile')
    from .budget import selected_budget
    budget_report=selected_budget(profile,base,args.dynamic_window,args.mixed_precision) if profile else dict(constrained=False,note='No profile')
    report=dict(budget=budget_report,overlap_check=overlap,mode='offline-fixed-per-layer' if profile else ('online-experiment' if base.online_window or base.online_precision else 'fixed-global'),
                profile_path=args.layer_policy, dynamic_window=args.dynamic_window,mixed_precision=args.mixed_precision,
                calibration_input_reused=reused,
                effective_layers={str(i):asdict(c) for i,c in resolved.items()})
    return resolved,report,profile
