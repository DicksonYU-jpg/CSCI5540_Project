"""Provider-free evidence checks shared by finalization, status and report."""
import json
import math
from pathlib import Path
from .config import required_records,error_policies


def reference(root,value):
    if not isinstance(value,str) or not value:raise ValueError('Missing evidence reference')
    path=Path(value)
    return path if path.is_absolute() else Path(root)/path


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value) and value>=0


def error_book_missing(store,state,model,book):
    key=f'error/{model}/book-{book}/summary';missing=[]
    def fail(label):missing.append(key+':'+label)
    try:
        geometry=store.get(f'geometry/{model}')['signature']['linear_layers']
        layers=sorted(geometry,key=int);selected=layers[:2]
        if not layers:raise ValueError('No geometry layers')
        policies=state['resolved']['policies'][model]
        sources=state['resolved']['inputs']['test'][model]
        steps=state['scientific']['protocol']['error']['steps']
        if type(steps) is not int or steps<=0:raise ValueError('Invalid frozen steps')
        summary=store.get(key)
        if summary.get('model')!=model or summary.get('source')!=sources[book]:raise ValueError('Wrong source/model')
        rows=summary['layers']
        expected={(idx,arm) for idx in layers for arm in error_policies(model,book)}
        membership=[(r.get('layer'),r.get('arm')) for r in rows]
        if len(membership)!=len(set(membership)) or set(membership)!=expected:fail('layer-arm-membership')
    except (OSError,KeyError,ValueError,TypeError,IndexError,AttributeError):
        return [key+':missing-or-malformed-summary/geometry/plan']
    from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
    required=('initial_state_error','output_squared_error','output_reference_energy','output_relative_mse',
              'state_squared_error','state_reference_energy','recursion_residual','readout_roundoff_residual',
              'ex_post_norm_bound','delta_erasure_effect_energy')
    curve_fields=('output_error','output_reference_energy','state_error','state_reference_energy','pre_state_error',
                  'innovation_energy','recursion_residual','recursion_residual_max','observed_transition_norm','ex_post_norm_bound')
    for idx,arm in sorted(expected):
        label=f'{arm}/layer-{idx}'
        matches=[r for r in rows if (r.get('layer'),r.get('arm'))==(idx,arm)]
        if len(matches)!=1:fail(label+':summary-membership');continue
        row=matches[0];length=min(2048,steps) if arm=='6:1' else steps
        if arm=='F':bits,window=None,16
        elif ':' in arm:bits,window=map(int,arm.split(':'))
        else:
            try:bits,window=policies[arm][idx]['bits'],policies[arm][idx]['window']
            except (KeyError,TypeError):fail(label+':policy');continue
        if (row.get('steps')!=length or row.get('bits')!=bits or row.get('window')!=window
                or row.get('rank')!=6 or row.get('format')!=(FORMAT if bits else 'fp32')
                or any(not _finite(row.get(k)) for k in required)):
            fail(label+':summary-fields/steps')
        identity=dict(model=model,source=sources[book],layer=idx,arm=arm)
        nullable=('proxy_ratio_mean','proxy_exceedances','proxy_window_outside_calibration_grid','diagnostic_heads',
            'innovation_samples','innovation_mean_squared_norm','innovation_propagated_error_inner_product',
            'adjacent_innovation_inner_product','innovation_energy_sum','adjacent_pairs',
            'adjacent_current_energy','adjacent_previous_energy','centered_adjacent_inner_product',
            'centered_adjacent_current_energy','centered_adjacent_previous_energy','centered_adjacent_correlation')
        if any(k not in row for k in nullable):fail(label+':summary-diagnostic-fields')
        if row.get('proxy_ratio_mean') is not None and not _finite(row['proxy_ratio_mean']):fail(label+':proxy-fields')
        if bits and (not _finite(row.get('proxy_ratio_mean')) or type(row.get('proxy_exceedances')) is not int
                     or not 0<=row['proxy_exceedances']<=length):fail(label+':proxy-coverage')
        if type(row.get('proxy_window_outside_calibration_grid')) is not bool:fail(label+':proxy-fields')
        record=f'error/{model}/book-{book}/{arm.replace(":","-")}/layer-{idx}'
        try:
            if store.get(record)!={k:v for k,v in row.items() if k not in ('arm','layer')}:fail(label+':record-conflict')
        except (OSError,ValueError):fail(label+':record')
        try:
            path=reference(store.root,row.get('curves'));count=0
            sums=dict(output_error=0.,output_reference_energy=0.,state_error=0.,state_reference_energy=0.)
            with path.open() as stream:
                for count,line in enumerate(stream,1):
                    curve=json.loads(line)
                    if not isinstance(curve,dict) or (count==1 and curve.get('identity')!=identity):raise ValueError('Wrong curve identity')
                    if type(curve.get('step')) is not int or curve.get('step')!=count or any(not _finite(curve.get(k)) for k in curve_fields):raise ValueError('Curve coverage/fields')
                    for field in sums:sums[field]+=curve[field]
                    if 'calibrated_proxy' not in curve:raise ValueError('Missing curve proxy field')
                    proxy=curve.get('calibrated_proxy')
                    if proxy is not None and not _finite(proxy):raise ValueError('Curve proxy')
            if count!=length:raise ValueError('Curve step count')
            for field,target in [('output_error','output_squared_error'),('output_reference_energy','output_reference_energy'),
                                 ('state_error','state_squared_error'),('state_reference_energy','state_reference_energy')]:
                if not math.isclose(sums[field],row[target],rel_tol=1e-9,abs_tol=1e-12):raise ValueError('Curve/summary raw sums differ')
        except (OSError,ValueError,TypeError,KeyError):fail(label+':curve')
        if idx in selected:
            try:
                import torch
                evidence=torch.load(reference(store.root,row.get('evidence')),weights_only=True,map_location='cpu')
                if evidence.get('identity')!=identity or evidence.get('steps')!=length:raise ValueError('Wrong tensor identity/steps')
                fields=['initial_error_first_two_heads','mean_innovation_first_two_heads','lag_current_sum','lag_previous_sum']
                if bits:
                    for step in (window,2*window):
                        if step<=length:fields.extend([f'innovation_step_{step}',f'pre_error_step_{step}'])
                shape=geometry[idx];heads=min(2,shape['num_value_heads'])
                for field in fields:
                    tensor=evidence[field]
                    if (not isinstance(tensor,torch.Tensor) or tensor.ndim!=4 or tensor.shape[0]!=1
                            or tuple(tensor.shape[1:])!=(heads,shape['key_dim'],shape['value_dim'])
                            or not bool(torch.isfinite(tensor).all())):raise ValueError('Malformed selected tensor evidence')
                if row.get('diagnostic_heads')!=list(range(heads)):raise ValueError('Wrong selected heads')
            except Exception:fail(label+':tensor-evidence')
    return missing


def missing_inventory(store,state=None):
    state=state or store.state()
    missing=[key for key in required_records(state) if not store.has(key)]
    if not state.get('freeze'):return missing
    for model,count in [('9B',8),('0.8B',2)]:
        if not store.has(f'geometry/{model}'):missing.append(f'geometry/{model}')
        for book in range(count):
            missing.extend(error_book_missing(store,state,model,book))
    if (store.root/'evaluator-owned.json').exists():missing.append('evaluator-owned:cleanup-unreconciled')
    return sorted(set(missing))
