"""Exact one-resource MCKP over measured layer errors, not model accuracy or GPU peaks."""
import math
from fractions import Fraction
from .calibration import modeled_bytes

MODES=('fixed','window','precision','joint')


def mode_name(windows,bits):
    return 'joint' if windows and bits else 'window' if windows else 'precision' if bits else 'fixed'


def positive_integer(value,name):
    if type(value) is not int or value<1:raise ValueError(f'{name} must be a positive integer')
    return value


def costs(shape,bits,window,rank):
    positive_integer(window,'window')
    if type(bits) is not int or bits not in (4,6,8):raise ValueError('bits must be 4, 6, or 8')
    if type(rank) is not int or rank<0:raise ValueError('compensators must be a nonnegative integer')
    heads=positive_integer(shape['num_value_heads'],'num_value_heads')
    dk=positive_integer(shape['key_dim'],'key_dim');dv=positive_integer(shape['value_dim'],'value_dim')
    buffer=4*heads*(1+dk+dv)*window
    return dict(buffer=buffer,state=modeled_bytes((1,heads,dk,dv),bits,window,rank))


def reference_budget(signature,rank,bits=4,window=16,scope='buffer'):
    if scope not in ('state','buffer'):raise ValueError('budget scope must be state or buffer')
    per_layer={i:costs(s,bits,window,rank) for i,s in signature['linear_layers'].items()}
    total={scope:sum(c[scope] for c in per_layer.values()) for scope in ('state','buffer')}
    return dict(schema_version=1,scope=scope,reference_bits=bits,reference_window=window,
        limit_bytes=total[scope],reference_totals=total,reference_layers=per_layer,
        scope_note='Primary buffer scope does not charge bit width or total recurrent-state storage; higher precision may use more total memory. state = hypothetical packed steady-window residual + FP32 scales/smoothing/compensators + full tuple buffer; buffer = actual FP32 tuple capacity only; excludes initial dense state, temporaries, native caches/weights and GPU peaks')


def candidate_options(layers,signature,rank,mode,reference_bits,reference_window):
    if mode not in MODES:raise ValueError('Unknown allocation mode')
    if set(layers)!=set(signature['linear_layers']):raise ValueError('Measured candidates must cover exactly the model linear layers')
    options={}
    for idx in sorted(layers,key=int):
        entries=[];seen=set()
        if not isinstance(layers[idx],dict) or not isinstance(layers[idx].get('candidates'),list):
            raise ValueError('Every layer must provide its measured candidate array')
        for c in layers[idx]['candidates']:
            if not isinstance(c,dict):raise ValueError('Candidate entries must be objects')
            if not c.get('eligible'):continue
            b,p=c.get('bits'),c.get('window')
            resources=costs(signature['linear_layers'][idx],b,p,rank)
            if (b,p) in seen:raise ValueError('Duplicate eligible bit/window candidate')
            seen.add((b,p))
            if 'modeled_steady_window_packed_bytes' in c and (type(c['modeled_steady_window_packed_bytes']) is not int or c['modeled_steady_window_packed_bytes']!=resources['state']):
                raise ValueError('Measured candidate cost differs from recomputed model dimensions/rank')
            error=c.get('output_relative_mse')
            if type(error) not in (float,int) or not math.isfinite(error) or error<0:
                raise ValueError('Eligible candidate errors must be finite and nonnegative')
            if mode in ('fixed','window') and b!=reference_bits:continue
            if mode in ('fixed','precision') and p!=reference_window:continue
            entries.append(dict(bits=b,window=p,error=float(error),costs=resources))
        if not entries:raise ValueError(f'No eligible candidates for layer {idx}, mode {mode}; measure the reference pair with sufficient per-example coverage')
        options[idx]=sorted(entries,key=lambda c:(c['bits'],c['window'],c['error']))
    return options


def solve_mckp(options,scope,limit):
    """Exact sparse DP. Dominated states are safely pruned after every layer.

    Frontier cost->(sum error, path). With nonnegative independent future costs,
    a no-cheaper state with >=error can never improve a future feasible solution.
    """
    if scope not in ('state','buffer'):raise ValueError('budget scope must be state or buffer')
    positive_integer(limit,'limit')
    frontier={0:(Fraction(0),())}
    ordered=sorted(options,key=int)
    for idx in ordered:
        if not options[idx]:raise ValueError(f'No candidates for layer {idx}')
        prepared=[]
        for candidate in options[idx]:
            error=candidate['error']
            if type(error) not in (float,int) or not math.isfinite(error) or error<0:raise ValueError('Candidate error must be finite and nonnegative')
            prepared.append((candidate,Fraction.from_float(float(error))))
        combined={}
        for old_cost,(old_error,path) in sorted(frontier.items()):
            for candidate,exact_error in prepared:
                cost=positive_integer(candidate['costs'][scope],'candidate cost')
                error=candidate['error']
                if type(error) not in (float,int) or not math.isfinite(error) or error<0:raise ValueError('Candidate error must be finite and nonnegative')
                total=old_cost+cost
                if total>limit:continue
                value=(old_error+exact_error,path+((candidate['bits'],candidate['window']),))
                if total not in combined or value<combined[total]:combined[total]=value
        frontier={};best_error=math.inf
        for cost,value in sorted(combined.items()):
            if value[0]<best_error:
                frontier[cost]=value;best_error=value[0]
        if not frontier:raise ValueError(f'Infeasible global {scope} budget {limit} bytes at layer {idx}; budget is not relaxed')
    cost,(error,path)=min(frontier.items(),key=lambda entry:(entry[1][0],entry[0],entry[1][1]))
    allocation={idx:dict(bits=pair[0],window=pair[1]) for idx,pair in zip(ordered,path)}
    return allocation,cost,float(error)


def allocation_report(allocation,options,scope,limit):
    selected={idx:next(c for c in options[idx] if (c['bits'],c['window'])==(entry['bits'],entry['window'])) for idx,entry in sorted(allocation.items(),key=lambda item:int(item[0]))}
    totals={name:sum(c['costs'][name] for c in selected.values()) for name in ('state','buffer')}
    used=totals[scope]
    return dict(layers=allocation,used_bytes=used,remaining_bytes=limit-used,used_over_limit=used/limit,
        costs=totals,error_proxy_sum=math.fsum(c['error'] for c in selected.values()),
        layer_weights={idx:1.0 for idx in allocation},
        error_proxy='sum of independently measured per-layer output-relative-MSE values; not end-to-end accuracy')


def allocate_budget(layers,signature,rank,bits=4,window=16,scope='buffer'):
    """Reusable on saved measured candidate arrays. Never invent missing reference data."""
    budget=reference_budget(signature,rank,bits,window,scope)
    modes={}
    for mode in MODES:
        options=candidate_options(layers,signature,rank,mode,bits,window)
        allocation,_,_=solve_mckp(options,scope,budget['limit_bytes'])
        modes[mode]=allocation_report(allocation,options,scope,budget['limit_bytes'])
    budget.update(allocations=modes,solver='exact Pareto sparse MCKP; minimizes local error proxy under one global byte cap',
                  solver_optimality='only for the supplied measured grid and additive proxy, not benchmark accuracy or GPU latency')
    return budget


def validate_budget(profile,signature):
    budget=profile.get('budget')
    if budget is None:return None
    if not isinstance(budget,dict) or type(budget.get('schema_version')) is not int or budget['schema_version']!=1:
        raise ValueError('Unsupported or malformed budget schema')
    expected=reference_budget(signature,profile['representation']['compensators'],budget.get('reference_bits'),
                              budget.get('reference_window'),budget.get('scope'))
    for key in ('limit_bytes','reference_totals','reference_layers'):
        if budget.get(key)!=expected[key]:raise ValueError(f'Budget {key} does not match recomputed reference costs')
    if not isinstance(budget.get('allocations'),dict) or set(budget['allocations'])!=set(MODES):
        raise ValueError('Budget profile must contain fixed/window/precision/joint allocations')
    for mode in MODES:
        entry=budget['allocations'][mode]
        if not isinstance(entry,dict) or not isinstance(entry.get('layers'),dict) or set(entry['layers'])!=set(signature['linear_layers']):
            raise ValueError('Allocation must cover exactly all model linear layers')
        options=candidate_options(profile['layers'],signature,profile['representation']['compensators'],mode,
                                  budget['reference_bits'],budget['reference_window'])
        for idx,choice in entry['layers'].items():
            if (not isinstance(choice,dict) or type(choice.get('bits')) is not int or type(choice.get('window')) is not int
                    or not any(choice==dict(bits=c['bits'],window=c['window']) for c in options[idx])):
                raise ValueError(f'Allocation {mode}/{idx} is not an eligible candidate permitted by its mode')
        actual=allocation_report(entry['layers'],options,budget['scope'],budget['limit_bytes'])
        if actual['used_bytes']>budget['limit_bytes']:raise ValueError(f'Allocation {mode} exceeds global budget')
        for key in ('used_bytes','remaining_bytes','used_over_limit','costs','error_proxy_sum','layer_weights'):
            if entry.get(key)!=actual[key]:raise ValueError(f'Allocation {mode} {key} differs from recomputed costs/errors')
    if profile['layers'].keys()!=budget['allocations']['joint']['layers'].keys():raise ValueError('Joint layer IDs mismatch')
    for idx,c in budget['allocations']['joint']['layers'].items():
        if any(profile['layers'][idx][k]!=c[k] for k in ('bits','window')):raise ValueError('Compatibility layers differ from joint allocation')
    return budget


def selected_budget(profile,base,windows,bits):
    budget=validate_budget(profile,profile['model_signature'])
    if budget is None:return dict(constrained=False,note='Legacy unconstrained profile; no global resource cap was enforced')
    if (base.bits,base.window)!=(budget['reference_bits'],budget['reference_window']):
        raise ValueError('Global --bits/--window must match the budget reference; do not compare with a different baseline')
    mode=mode_name(windows,bits)
    return dict(constrained=True,mode=mode,scope=budget['scope'],limit_bytes=budget['limit_bytes'],
                reference_bits=budget['reference_bits'],reference_window=budget['reference_window'],
                **budget['allocations'][mode])
