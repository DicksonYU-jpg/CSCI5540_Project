"""Exact independent buffer/precision-resource MCKP over measured layer errors, not model accuracy or GPU peaks."""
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
    elements=heads*dk*dv
    return dict(buffer=buffer,state=modeled_bytes((1,heads,dk,dv),bits,window,rank),
                elements=elements,precision_bit_units=elements*bits,logical_code_bytes=math.ceil(elements*bits/8))


def reference_budget(signature,rank,bits=4,window=16,scope='buffer',precision_bits=None):
    if scope not in ('state','buffer'):raise ValueError('budget scope must be state or buffer')
    if precision_bits is not None:
        if type(precision_bits) is not int or precision_bits not in (4,6,8):raise ValueError('Precision budget bits must be 4, 6, or 8')
        if scope!='buffer':raise ValueError('Dual precision budget requires independent --budget-scope buffer')
        if bits!=precision_bits:raise ValueError('Fixed baseline bits must match precision budget bits')
    raw={i:costs(s,bits,window,rank) for i,s in signature['linear_layers'].items()}
    keys=('state','buffer') if precision_bits is None else ('state','buffer','elements','precision_bit_units','logical_code_bytes')
    per_layer={i:{k:c[k] for k in keys} for i,c in raw.items()}
    total={name:sum(c[name] for c in raw.values()) for name in ('state','buffer')}
    result=dict(schema_version=1 if precision_bits is None else 2,scope=scope,reference_bits=bits,reference_window=window,
        limit_bytes=total[scope],reference_totals=total,reference_layers=per_layer,
        scope_note='Buffer charges FP32 tuple capacity only; residual precision has its own independent bit-unit cap when enabled. State is an optional legacy hypothetical packed state+buffer cap. Excludes metadata from the precision cap, initial dense state, temporaries, native caches/weights and GPU peaks')
    if precision_bits is not None:
        elements=sum(c['elements'] for c in raw.values())
        result['precision']=dict(constrained=True,cap_average_bits=precision_bits,elements=elements,
            limit_bit_units=elements*precision_bits,limit_unpadded_code_bytes=elements*precision_bits/8,
            reference_logical_code_bytes=sum(c['logical_code_bytes'] for c in raw.values()),
            scope='logical packed residual codes only; exact sum(N_l*b_l) constraint, independent of buffer; FP32 scales/smoothing/compensators excluded; code-byte estimates include per-layer padding')
    return result


def objective_spec(error_model='empirical',theory_min_snr=10.0):
    if error_model not in ('empirical','theoretical'):raise ValueError('error-model must be empirical or theoretical')
    if error_model=='theoretical':
        if type(theory_min_snr) not in (int,float) or not math.isfinite(theory_min_snr) or theory_min_snr<=0:raise ValueError('theory-min-snr must be positive and finite')
        return dict(error_model=error_model,theory_min_snr=float(theory_min_snr),score_units='absolute channel state-error energy proxy',
                    theory='PDF section1.3 Eq22 calibrated channelwise surrogate; no certified guarantee')
    return dict(error_model=error_model,score_units='relative empirical layer output MSE')


def candidate_options(layers,signature,rank,mode,reference_bits,reference_window,error_model='empirical',theory_min_snr=10.0):
    objective_spec(error_model,theory_min_snr)
    if mode not in MODES:raise ValueError('Unknown allocation mode')
    if set(layers)!=set(signature['linear_layers']):raise ValueError('Measured candidates must cover exactly the model linear layers')
    options={}
    for idx in sorted(layers,key=int):
        entries=[];seen=set()
        if not isinstance(layers[idx],dict) or not isinstance(layers[idx].get('candidates'),list):
            raise ValueError('Every layer must provide its measured candidate array')
        if error_model=='theoretical':
            from .theory import validate_estimates,candidate_metrics
            estimates=validate_estimates(layers[idx].get('theory'),[signature['linear_layers'][idx]['num_value_heads'],signature['linear_layers'][idx]['key_dim']])
            eligible=[c for c in layers[idx]['candidates'] if isinstance(c,dict) and c.get('eligible')]
            if (set(estimates['noise_by_bits'])!={str(c.get('bits')) for c in eligible}
                    or set(estimates['window_signal_energy'])!={str(c.get('window')) for c in eligible}):
                raise ValueError('Theoretical noise/window measurements differ from eligible candidate grid')
            from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
            quantizer = estimates.get('quantizer', {})
            if quantizer.get('format') not in ('symmetric-row-smoothed-svd-fp32-v1', FORMAT) or quantizer!={'format':quantizer.get('format'),'compensators':rank,
                'error':'compress(exact_state,b,rank).restore()-exact_state; sum over value channels, mean over common samples'}:
                raise ValueError('Theoretical estimates use a different quantizer format or compensator count')
        baseline_rejection=None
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
            if error_model=='theoretical':
                metrics=candidate_metrics(estimates,b,p,theory_min_snr)
                if c.get('theoretical')!=metrics:raise ValueError('Theoretical candidate score/SNR differs from recomputed channel estimates')
                if not metrics['feasible']:
                    if (b,p)==(reference_bits,reference_window):baseline_rejection=f"{metrics['rejection_reason']}; layer_snr={metrics['layer_snr']}, observed_min_snr={metrics['observed_min_snr']} (channel diagnostic), threshold={theory_min_snr}"
                    continue
                error=metrics['score']
            if mode in ('fixed','window') and b!=reference_bits:continue
            if mode in ('fixed','precision') and p!=reference_window:continue
            entries.append(dict(bits=b,window=p,error=float(error),costs=resources))
        if not entries and mode=='fixed' and baseline_rejection:
            raise ValueError(f'Theoretical fixed baseline b={reference_bits}, p={reference_window} is infeasible for layer {idx}: {baseline_rejection}. Choose a deliberately different SNR threshold/reference or use --error-model empirical; no condition was relaxed')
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


def _pareto_two_resources(states):
    """Sort buffer, then precision; Fenwick prefix-min error finds 2D domination.

    Already-visited states have <=buffer. Querying <=precision identifies a state
    with no larger resource use. An equal-or-lower error safely dominates because
    every future layer adds independent nonnegative costs/errors. O(K log K).
    """
    coordinates=sorted({cost[1] for cost in states})
    indices={value:i+1 for i,value in enumerate(coordinates)}
    tree=[None]*(len(coordinates)+1)
    kept={}
    for cost,value in sorted(states.items()):
        index=indices[cost[1]];query=index;best=None
        while query:
            if tree[query] is not None and (best is None or tree[query]<best):best=tree[query]
            query-=query&-query
        if best is not None and best<=value[0]:continue
        kept[cost]=value
        while index<len(tree):
            if tree[index] is None or value[0]<tree[index]:tree[index]=value[0]
            index+=index&-index
    return kept


def solve_mckp_two(options,buffer_limit,precision_limit):
    """Exact two-cap sparse DP; buffer bytes and weighted precision bit-units."""
    positive_integer(buffer_limit,'buffer limit');positive_integer(precision_limit,'precision bit-unit limit')
    frontier={(0,0):(Fraction(0),())}
    ordered=sorted(options,key=int)
    for idx in ordered:
        prepared=[]
        for candidate in options[idx]:
            error=candidate['error']
            if type(error) not in (float,int) or not math.isfinite(error) or error<0:raise ValueError('Candidate error must be finite and nonnegative')
            resource=(positive_integer(candidate['costs']['buffer'],'buffer cost'),
                      positive_integer(candidate['costs']['precision_bit_units'],'precision bit-unit cost'))
            prepared.append((candidate,resource,Fraction.from_float(float(error))))
        combined={}
        for old_cost,(old_error,path) in sorted(frontier.items()):
            for candidate,resource,error in prepared:
                cost=(old_cost[0]+resource[0],old_cost[1]+resource[1])
                if cost[0]>buffer_limit or cost[1]>precision_limit:continue
                value=(old_error+error,path+((candidate['bits'],candidate['window']),))
                if cost not in combined or value<combined[cost]:combined[cost]=value
        frontier=_pareto_two_resources(combined)
        if not frontier:raise ValueError(f'Infeasible independent buffer/precision caps at layer {idx}; neither cap is relaxed')
    cost,(error,path)=min(frontier.items(),key=lambda entry:(entry[1][0],entry[0],entry[1][1]))
    return {idx:dict(bits=p[0],window=p[1]) for idx,p in zip(ordered,path)},cost,float(error)


def allocation_report(allocation,options,scope,limit,precision_budget=None,error_model='empirical'):
    selected={idx:next(c for c in options[idx] if (c['bits'],c['window'])==(entry['bits'],entry['window'])) for idx,entry in sorted(allocation.items(),key=lambda item:int(item[0]))}
    totals={name:sum(c['costs'][name] for c in selected.values()) for name in ('state','buffer')}
    used=totals[scope]
    bit_units=sum(c['costs']['precision_bit_units'] for c in selected.values())
    elements=sum(c['costs']['elements'] for c in selected.values())
    precision=dict(constrained=precision_budget is not None,elements=elements,used_bit_units=bit_units,
        weighted_average_bits=bit_units/elements,logical_code_bytes_estimate=sum(c['costs']['logical_code_bytes'] for c in selected.values()),
        limit_bit_units=precision_budget['limit_bit_units'] if precision_budget else None,
        cap_average_bits=precision_budget['cap_average_bits'] if precision_budget else None)
    if precision_budget:
        precision.update(remaining_bit_units=precision_budget['limit_bit_units']-bit_units,used_over_limit=bit_units/precision_budget['limit_bit_units'],
            used_unpadded_code_bytes=bit_units/8,limit_unpadded_code_bytes=precision_budget['limit_bit_units']/8,
            remaining_unpadded_code_bytes=(precision_budget['limit_bit_units']-bit_units)/8,
            reference_logical_code_bytes_estimate=precision_budget['reference_logical_code_bytes'],
            byte_note='Unpadded byte equivalents can be fractional; per-layer padded code bytes are informational, not the feasibility constraint')
    return dict(precision=precision,layers=allocation,used_bytes=used,remaining_bytes=limit-used,used_over_limit=used/limit,
        costs=totals,error_proxy_sum=math.fsum(c['error'] for c in selected.values()),
        layer_weights={idx:1.0 for idx in allocation},
        error_proxy=('sum of channelwise sigma_q^2/(1-rho_eff^(2p)); absolute state-error energy surrogate, not certified or end-to-end accuracy' if error_model=='theoretical' else 'sum of independently measured per-layer output-relative-MSE values; not end-to-end accuracy'))


def allocate_budget(layers,signature,rank,bits=4,window=16,scope='buffer',precision_bits=None,error_model='empirical',theory_min_snr=10.0):
    """Reusable on saved measured candidate arrays. Never invent missing reference data."""
    budget=reference_budget(signature,rank,bits,window,scope,precision_bits)
    budget['objective']=objective_spec(error_model,theory_min_snr)
    modes={}
    for mode in MODES:
        options=candidate_options(layers,signature,rank,mode,bits,window,error_model,theory_min_snr)
        if precision_bits is None:
            allocation,_,_=solve_mckp(options,scope,budget['limit_bytes'])
        else:
            allocation,_,_=solve_mckp_two(options,budget['limit_bytes'],budget['precision']['limit_bit_units'])
        modes[mode]=allocation_report(allocation,options,scope,budget['limit_bytes'],budget.get('precision'),error_model)
    budget.update(allocations=modes,solver='exact sparse Pareto MCKP; independent buffer bytes + precision bit-units with Fenwick dominance pruning' if precision_bits is not None else 'exact Pareto sparse MCKP; one legacy resource cap',
                  solver_optimality='only for the supplied measured grid and additive proxy, not benchmark accuracy or GPU latency')
    return budget


def validate_budget(profile,signature):
    budget=profile.get('budget')
    if budget is None:return None
    if not isinstance(budget,dict) or type(budget.get('schema_version')) is not int or budget['schema_version'] not in (1,2):
        raise ValueError('Unsupported or malformed budget schema')
    precision=None
    if budget['schema_version']==2:
        if not isinstance(budget.get('precision'),dict):raise ValueError('Dual-budget profile is missing precision cap metadata')
        precision=budget['precision'].get('cap_average_bits')
        if type(precision) is not int or precision not in (4,6,8):raise ValueError('Dual precision cap must be 4, 6, or 8')
    expected=reference_budget(signature,profile['representation']['compensators'],budget.get('reference_bits'),
                              budget.get('reference_window'),budget.get('scope'),precision)
    if budget['schema_version']==2 and budget['precision']!=expected['precision']:
        raise ValueError('Precision cap metadata differs from recomputed model dimensions')
    if budget['schema_version']==1 and budget.get('precision') is not None:
        raise ValueError('Legacy schema1 cannot claim a precision cap; use schema2')
    for key in ('limit_bytes','reference_totals','reference_layers'):
        if budget.get(key)!=expected[key]:raise ValueError(f'Budget {key} does not match recomputed reference costs')
    if not isinstance(budget.get('allocations'),dict) or set(budget['allocations'])!=set(MODES):
        raise ValueError('Budget profile must contain fixed/window/precision/joint allocations')
    objective=budget.get('objective',objective_spec())
    if not isinstance(objective,dict) or objective!=objective_spec(objective.get('error_model'),objective.get('theory_min_snr',10.0)):
        raise ValueError('Malformed budget error-model metadata')
    if profile.get('selection',{}).get('error_model',objective['error_model'])!=objective['error_model']:
        raise ValueError('Profile selection error-model differs from budget objective')
    if objective['error_model']=='theoretical' and profile.get('selection',{}).get('theory_min_snr')!=objective['theory_min_snr']:
        raise ValueError('Profile selection theory-min-snr differs from budget objective')
    for mode in MODES:
        entry=budget['allocations'][mode]
        if not isinstance(entry,dict) or not isinstance(entry.get('layers'),dict) or set(entry['layers'])!=set(signature['linear_layers']):
            raise ValueError('Allocation must cover exactly all model linear layers')
        options=candidate_options(profile['layers'],signature,profile['representation']['compensators'],mode,
                                  budget['reference_bits'],budget['reference_window'],objective['error_model'],objective.get('theory_min_snr',10.0))
        for idx,choice in entry['layers'].items():
            if (not isinstance(choice,dict) or type(choice.get('bits')) is not int or type(choice.get('window')) is not int
                    or not any(choice==dict(bits=c['bits'],window=c['window']) for c in options[idx])):
                raise ValueError(f'Allocation {mode}/{idx} is not an eligible candidate permitted by its mode')
        actual=allocation_report(entry['layers'],options,budget['scope'],budget['limit_bytes'],budget.get('precision'),objective['error_model'])
        if 'objective' in budget and entry.get('error_proxy')!=actual['error_proxy']:
            raise ValueError('Allocation error-model label differs from recomputed objective units')
        if actual['used_bytes']>budget['limit_bytes']:raise ValueError(f'Allocation {mode} exceeds global buffer/resource budget')
        if budget.get('precision') and actual['precision']['used_bit_units']>budget['precision']['limit_bit_units']:
            raise ValueError(f'Allocation {mode} exceeds independent precision budget')
        if budget['schema_version']==2 or 'precision' in entry:
            if entry.get('precision')!=actual['precision']:raise ValueError(f'Allocation {mode} precision use differs from recomputed costs')
        for key in ('used_bytes','remaining_bytes','used_over_limit','costs','error_proxy_sum','layer_weights'):
            if entry.get(key)!=actual[key]:raise ValueError(f'Allocation {mode} {key} differs from recomputed costs/errors')
    if profile['layers'].keys()!=budget['allocations']['joint']['layers'].keys():raise ValueError('Joint layer IDs mismatch')
    for idx,c in budget['allocations']['joint']['layers'].items():
        if any(profile['layers'][idx][k]!=c[k] for k in ('bits','window')):raise ValueError('Compatibility layers differ from joint allocation')
    return budget


def selected_budget(profile,base,windows,bits):
    budget=validate_budget(profile,profile['model_signature'])
    if budget is None:return dict(constrained=False,precision_constrained=False,note='Legacy unconstrained profile; no global resource cap was enforced')
    if (base.bits,base.window)!=(budget['reference_bits'],budget['reference_window']):
        raise ValueError('Global --bits/--window must match the budget reference; do not compare with a different baseline')
    mode=mode_name(windows,bits)
    allocation=budget['allocations'][mode]
    precision_report=allocation.get('precision')
    if precision_report is None:
        options=candidate_options(profile['layers'],profile['model_signature'],profile['representation']['compensators'],mode,budget['reference_bits'],budget['reference_window'])
        precision_report=allocation_report(allocation['layers'],options,budget['scope'],budget['limit_bytes'])['precision']
    return dict(constrained=True,objective=budget.get('objective',objective_spec()),precision_constrained=budget['schema_version']==2,mode=mode,scope=budget['scope'],limit_bytes=budget['limit_bytes'],
                reference_bits=budget['reference_bits'],reference_window=budget['reference_window'],
                **dict(allocation,precision=precision_report))
