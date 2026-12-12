"""Provider-free evidence checks shared by finalization, status and report."""
import json
import math
from pathlib import Path
from .config import required_records,error_policies,candidate_pairs


def reference(root,value):
    if not isinstance(value,str) or not value:raise ValueError('Missing evidence reference')
    path=Path(value)
    return path if path.is_absolute() else Path(root)/path


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value) and value>=0


def error_book_missing(store,state,model,book,*,panel="error"):
    key=f'{panel}/{model}/book-{book}/summary';missing=[]
    def fail(label):missing.append(key+':'+label)
    try:
        geometry=store.get(f'geometry/{model}')['signature']['linear_layers']
        layers=sorted(geometry,key=int);selected=layers[:2]
        if not layers:raise ValueError('No geometry layers')
        policies=state['resolved']['policies'][model]
        sources=state['resolved']['inputs']['test'][model]
        protocol=state['scientific']['protocol']
        steps=protocol['theory_grid' if panel=='theory-grid' else 'error']['steps']
        if type(steps) is not int or steps<=0:raise ValueError('Invalid frozen steps')
        summary=store.get(key)
        if summary.get('model')!=model or summary.get('source')!=sources[book]:raise ValueError('Wrong source/model')
        rows=summary['layers']
        arms=[f'{b}:{p}' for b,p in candidate_pairs(protocol)] if panel=='theory-grid' else error_policies(model,book)
        if panel=='theory-grid' and (summary.get('panel')!=panel or summary.get('book')!=book):raise ValueError('Wrong panel')
        expected={(idx,arm) for idx in layers for arm in arms}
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
    initials={};initial_errors={};initial_energies={}
    if panel=='theory-grid':
        try:
            trace=summary['trace'];trace_path=reference(store.root,trace)
            if Path(trace).is_absolute() or '..' in Path(trace).parts:raise ValueError('Relative trace required')
            manifest=json.loads((trace_path/'manifest.json').read_text())
            prefill=protocol['theory_grid']['prefill']
            if (summary.get('manifest')!=f'{trace}/manifest.json' or summary.get('prefill')!=prefill
                    or summary.get('steps')!=steps or len(summary['source_tokens'])!=prefill+steps
                    or summary['source_tokens']!=manifest['tokens'][:prefill+steps]
                    or manifest['identity']['id']!=sources[book] or not manifest['complete']
                    or manifest['signature']['linear_layers']!=geometry or manifest['steps']<steps):
                raise ValueError('Shared capture/source prefix conflict')
            calibration=store.get(f'calibration/{model}/summary')
        except Exception:return [key+':missing-or-malformed-shared-provenance']
    for idx,arm in sorted(expected):
        label=f'{arm}/layer-{idx}'
        matches=[r for r in rows if (r.get('layer'),r.get('arm'))==(idx,arm)]
        if len(matches)!=1:fail(label+':summary-membership');continue
        row=matches[0];length=min(2048,steps) if arm=='6:1' else steps
        if arm=='FP32-reference':bits,window=None,16
        elif ':' in arm:bits,window=map(int,arm.split(':'))
        else:
            try:bits,window=policies[arm][idx]['bits'],policies[arm][idx]['window']
            except (KeyError,TypeError):fail(label+':policy');continue
        if (type(row.get('steps')) is not int or type(row.get('window')) is not int or type(row.get('rank')) is not int
                or (bits is not None and type(row.get('bits')) is not int) or row.get('steps')!=length or row.get('bits')!=bits or row.get('window')!=window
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
        numeric_diagnostics=nullable[5:]+('innovation_samples',)
        if any(row.get(k) is not None and (type(row[k]) not in (int,float) or not math.isfinite(row[k])) for k in numeric_diagnostics):fail(label+':nonfinite-diagnostic')
        if row.get('proxy_ratio_mean') is not None and not _finite(row['proxy_ratio_mean']):fail(label+':proxy-fields')
        if bits and ((not _finite(row.get('proxy_ratio_mean')) and not (row.get('calibrated_score')==0 and row.get('proxy_ratio_mean') is None)) or type(row.get('proxy_exceedances')) is not int
                     or not 0<=row['proxy_exceedances']<=length):fail(label+':proxy-coverage')
        if _finite(row.get('output_relative_mse')) and _finite(row.get('output_squared_error')) and _finite(row.get('output_reference_energy')) and not math.isclose(row.get('output_relative_mse',-1),row['output_squared_error']/max(row['output_reference_energy'],1e-30),rel_tol=1e-9,abs_tol=1e-12):fail(label+':relative-mse')
        if type(row.get('proxy_window_outside_calibration_grid')) is not bool:fail(label+':proxy-fields')
        if panel=='theory-grid':
            try:
                from .replay import panel_identity
                identity=panel_identity(trace,manifest,model,sources[book],idx,arm,panel,prefill,length)
                if row.get('trace')!=trace or row.get('identity')!=identity:fail(label+':identity')
                if store.has(f'capture/{model}/test-{book}') and reference(store.root,store.get(f'capture/{model}/test-{book}')['path']).resolve()!=trace_path.resolve():fail(label+':capture-conflict')
                expected_curve=f'curves/theory-grid/{model}/book-{book}/{bits}-{window}/layer-{idx}.jsonl'
                if row.get('curves')!=expected_curve or (idx in selected and row.get('evidence')!=str(Path(expected_curve).with_suffix('.pt'))):fail(label+':evidence-reference')
                import torch
                from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import compress
                if idx not in initials:
                    initial=torch.load(trace_path/f'initial-{idx}.pt',weights_only=True,map_location='cpu')
                    shape=geometry[idx]
                    if (tuple(initial.shape)!=(1,shape['num_value_heads'],shape['key_dim'],shape['value_dim'])
                            or not bool(torch.isfinite(initial).all())):raise ValueError('Invalid initial tensor')
                    initials[idx]=initial
                initial=initials[idx]
                if (idx,bits) not in initial_errors:
                    initial_errors[idx,bits]=compress(initial,bits,6).restore().double()-initial.double()
                    initial_energies[idx,bits]=initial_errors[idx,bits].square().sum().item()
                e0=initial_energies[idx,bits]
                if not math.isclose(e0,row['initial_state_error'],rel_tol=1e-9,abs_tol=1e-12):fail(label+':initial-error')
                from leapquant.theory import candidate_metrics
                expected_proxy=candidate_metrics(calibration['layers'][idx]['theory'],bits,window,protocol['min_snr'])['score']
                if not _finite(row.get('calibrated_score')) or row.get('calibrated_score')!=expected_proxy:fail(label+':calibration-proxy')
                if type(row.get('post_boundary_count')) is not int:fail(label+':post-boundary-count')
            except Exception:fail(label+':identity/calibration')
        record=f'{panel}/{model}/book-{book}/{arm.replace(":","-")}/layer-{idx}'
        try:
            if store.get(record)!={k:v for k,v in row.items() if k not in ('arm','layer')}:fail(label+':record-conflict')
        except (OSError,ValueError):fail(label+':record')
        try:
            path=reference(store.root,row.get('curves'));count=0
            post_sum=0.;post_count=0;exceedances=0;ratios=0.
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
                    if panel=='theory-grid':
                        if proxy!=row.get('calibrated_score'):raise ValueError('Calibration proxy identity')
                        exceedances+=int(curve['state_error']>proxy)
                        if proxy>0:ratios+=curve['state_error']/proxy
                        if count%window==0:post_sum+=curve['state_error'];post_count+=1
            if count!=length:raise ValueError('Curve step count')
            if panel=='theory-grid':
                if post_count!=length//window:raise ValueError('Boundary count')
                if row.get('proxy_exceedances')!=exceedances:raise ValueError('Proxy exceedance sum')
                if row['calibrated_score']>0:
                    if not math.isclose(row['proxy_ratio_mean'],ratios/length,rel_tol=1e-9,abs_tol=1e-12):raise ValueError('Proxy ratio sum')
                elif row.get('proxy_ratio_mean') is not None or row.get('proxy_ratio_reason')!='zero proxy':raise ValueError('Zero proxy reason')
                if row.get('proxy_window_outside_calibration_grid') is not False:raise ValueError('Grid proxy coverage')
                for field,value in [('state_error_mean',sums['state_error']/length),('post_boundary_state_error_sum',post_sum),('post_boundary_count',post_count),('post_boundary_state_error_mean',post_sum/post_count if post_count else None)]:
                    if value is None:
                        if row.get(field) is not None:raise ValueError('Post-boundary mean')
                    elif not _finite(row.get(field)) or not math.isclose(row[field],value,rel_tol=1e-9,abs_tol=1e-12):raise ValueError('Energy summary')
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
                if panel=='theory-grid' and not torch.equal(evidence['initial_error_first_two_heads'],initial_errors[idx,bits][:,:2]):raise ValueError('Initial error tensor conflict')
                if row.get('diagnostic_heads')!=list(range(heads)):raise ValueError('Wrong selected heads')
            except Exception:fail(label+':tensor-evidence')
    return missing


def missing_inventory(store,state=None):
    state=state or store.state()
    missing=[key for key in required_records(state) if not store.has(key)]
    if not state.get('freeze'):return missing
    error=state['scientific']['protocol']['error']
    for model,count in [('9B',error['primary_books']),('0.8B',error['secondary_books'])]:
        if not store.has(f'geometry/{model}'):missing.append(f'geometry/{model}')
        for book in range(count):
            missing.extend(error_book_missing(store,state,model,book))
    panel=state.get('scientific',{}).get('protocol',{}).get('theory_grid')
    if panel:
        for book in range(panel['books']):missing.extend(error_book_missing(store,state,panel['model'],book,panel='theory-grid'))
        try:
            model=panel['model'];layers=store.get(f'geometry/{model}')['signature']['linear_layers']
            expected={f'theory-grid/{model}/book-{book}/summary.json' for book in range(panel['books'])}
            expected.update(f'theory-grid/{model}/book-{book}/{b}-{p}/layer-{idx}.json' for book in range(panel['books']) for b,p in candidate_pairs(state['scientific']['protocol']) for idx in layers)
            for file in (store.root/'records/theory-grid').rglob('*.json'):
                name=str(file.relative_to(store.root/'records'))
                if name not in expected:missing.append(name+':unexpected-grid-cell')
        except (OSError,KeyError,TypeError,ValueError):missing.append('theory-grid:missing-or-malformed-geometry')
    if (store.root/'evaluator-owned.json').exists():missing.append('evaluator-owned:cleanup-unreconciled')
    return sorted(set(missing))
