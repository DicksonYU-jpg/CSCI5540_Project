"""Recomputable exports from committed raw records; never loads a checkpoint."""
import csv
import itertools
import json
from pathlib import Path
import random
from .store import atomic, read
from .source import identity


def bootstrap(values):
    if not values:return None
    rng=random.Random(0);n=len(values)
    draws=sorted(sum(values[rng.randrange(n)] for _ in range(n))/n for _ in range(2000))
    return dict(mean=sum(values)/n,low=draws[49],high=draws[1949],n=n,seed=0,resamples=2000,
                scope='Paired item-level single-sampling-seed uncertainty; no training/run-seed robustness inference')


def _candidate_rows(model,layer,table):
    rows=[]
    for candidate in table['candidates']:
        theory=candidate['theoretical']
        rows.append(dict(model=model,layer=layer,
            **{k:candidate[k] for k in ('bits','window','output_relative_mse','squared_error','reference_energy','modeled_steady_window_packed_bytes')},
            theoretical_score=theory['score'],theoretical_feasible=theory['feasible'],layer_snr=theory['layer_snr'],
            min_snr=theory['min_snr_threshold'],rejection_reason=theory['rejection_reason']))
    return rows


def summarize(store):
    state=store.state();expected=state.get('resolved',{}).get('quality_tasks',[])
    expected_groups={}
    for task in expected:
        key=(task['model'],task['arm'],task['workload'])
        expected_groups[key]=expected_groups.get(key,0)+1
    samples={};batches=[];grades={};profiles=[];errors=[];allocations={};profile_diagnostics=[];numerical={};calibration_candidates=[];pilot_diagnostics=[];grader_cost_probes=[];startup_gates=[];invalid_records=[]
    for path in sorted((store.root/'records').rglob('*.json')):
        relative=str(path.relative_to(store.root/'records'))
        try:r=read(path)
        except (OSError,ValueError):
            invalid_records.append(relative+':malformed');continue
        if relative.startswith('startup/') or relative=='smoke/startup.json':
            startup_gates.append(dict(model=relative.split('/')[1].removesuffix('.json') if relative.startswith('startup/') else 'synthetic-tiny',**r))
        elif relative.startswith('grader-cost/'):grader_cost_probes.append(r)
        elif relative.startswith('quality/'):
            batches.append({k:r[k] for k in ('generation_seconds','generated_tokens')})
            for row in r['rows']:
                samples[(row['model'],row['arm'],row['workload'],row['id'])]={k:row[k] for k in ('truncated','generation_status')}
        elif relative.startswith('grades/'):
            for row in r['rows']:grades[(row['model'],row['arm'],row['workload'],row['id'])]=row
        elif relative.startswith('profile/') and '/repeat-' in relative:profiles.append(r)
        elif relative.startswith('profile-diagnostic/'):profile_diagnostics.append(r)
        elif relative.startswith('error/') and '/summary' in relative:
            if isinstance(r,dict) and isinstance(r.get('layers'),list) and all(isinstance(row,dict) for row in r['layers']) and r.get('model') and r.get('source'):errors.append(r)
        elif relative.startswith('calibration/') and relative.endswith('/summary.json'):
            allocations[relative.split('/')[1]]={k:r[k] for k in ('policies','allocations','budget','U_diagnostics','format','rank')}
        elif relative.startswith('calibration/') and '/layer-' in relative:
            model=relative.split('/')[1];layer=Path(relative).stem.removeprefix('layer-')
            calibration_candidates.extend(_candidate_rows(model,layer,r))
        elif relative.startswith('pilotreplay/'):
            pilot_diagnostics.append(dict(record=relative,**{k:r[k] for k in ('steps','bits','window','initial_state_error','output_squared_error',
                'output_reference_energy','recursion_residual','state_squared_error','state_reference_energy')}))
        elif relative in ('smoke/summary.json','smoke/replay.json'):
            numerical[Path(relative).stem]=r
        elif relative=='smoke/calibration.json':
            allocations['synthetic-tiny']={k:r[k] for k in ('policies','allocations','budget','U_diagnostics','format','rank')}
            for layer,table in r['layers'].items():calibration_candidates.extend(_candidate_rows('synthetic-tiny',layer,table))
    groups=[]
    for group in sorted(set(expected_groups)|{k[:3] for k in samples}|{k[:3] for k in grades}):
        planned_ids={t['id'] for t in expected if (t['model'],t['arm'],t['workload'])==group}
        all_rows={k[3]:v for k,v in samples.items() if k[:3]==group}
        all_grades={k[3]:v for k,v in grades.items() if k[:3]==group}
        rows={i:v for i,v in all_rows.items() if i in planned_ids}
        graded={i:v for i,v in all_grades.items() if i in rows}
        statuses={}
        for r in graded.values():statuses[r['status']]=statuses.get(r['status'],0)+1
        correct=sum(bool(r['correct']) for r in graded.values());planned=expected_groups.get(group,0)
        groups.append(dict(model=group[0],arm=group[1],workload=group[2],planned=planned,generated=len(rows),
            graded=len(graded),correct=correct,accuracy_on_planned=correct/planned if planned else None,
            accuracy_on_graded=correct/len(graded) if graded else None,
            truncations=sum(bool(r['truncated']) for r in rows.values()),
            generation_failures=sum(r['generation_status']!='ok' for r in rows.values()),
            pending_generation=max(0,planned-len(rows)),pending_grading=max(0,len(rows)-len(graded)),grade_statuses=statuses,
            unexpected_generation=len(all_rows.keys()-planned_ids),unmatched_grades=len(all_grades.keys()-rows.keys())))
    expected_keys={(t['model'],t['arm'],t['workload'],t['id']) for t in expected}
    grades={k:v for k,v in grades.items() if k in expected_keys and k in samples}
    def planned(model,arm,workload):
        return {t['id'] for t in expected if (t['model'],t['arm'],t['workload'])==(model,arm,workload)}
    def observed(model,arm,workload):
        return {k[3]:v for k,v in grades.items() if k[:3]==(model,arm,workload)}
    def coverage(plan,seen):
        plan=set(plan);seen=set(seen)&plan
        return dict(planned_common_n=len(plan),planned_common_ids=sorted(plan),paired_graded_n=len(seen),
            paired_graded_ids=sorted(seen),ids=sorted(seen),missing_n=len(plan-seen),missing_ids=sorted(plan-seen),
            interval_scope='Observed paired graded items only; missing planned items excluded from interval')
    paired=[]
    keys=sorted({(t['model'],t['workload']) for t in expected})
    for model,workload in keys:
        arms=sorted({t['arm'] for t in expected if (t['model'],t['workload'])==(model,workload)})
        for a,b in itertools.combinations(arms,2):
            left=observed(model,a,workload);right=observed(model,b,workload)
            plan=planned(model,a,workload)&planned(model,b,workload)
            ids=sorted(plan&left.keys()&right.keys())
            paired.append(dict(model=model,workload=workload,left=a,right=b,**coverage(plan,ids),
                uncertainty=bootstrap([int(left[i]['correct'])-int(right[i]['correct']) for i in ids])))
    cross=[];degradation=[]
    for workload in ('math','code'):
        for arm in ('F','U','J'):
            primary=observed('9B',arm,workload);secondary=observed('0.8B',arm,workload)
            plan=planned('9B',arm,workload)&planned('0.8B',arm,workload)
            ids=sorted(plan&primary.keys()&secondary.keys())
            cross.append(dict(workload=workload,arm=arm,**coverage(plan,ids),
                secondary_minus_primary=bootstrap([int(secondary[i]['correct'])-int(primary[i]['correct']) for i in ids])))
            if arm!='F':
                fprimary=observed('9B','F',workload);fsecondary=observed('0.8B','F',workload)
                fourplan=plan&planned('9B','F',workload)&planned('0.8B','F',workload)
                common=sorted(fourplan&primary.keys()&secondary.keys()&fprimary.keys()&fsecondary.keys())
                pdelta=[int(primary[i]['correct'])-int(fprimary[i]['correct']) for i in common]
                sdelta=[int(secondary[i]['correct'])-int(fsecondary[i]['correct']) for i in common]
                degradation.append(dict(workload=workload,arm=arm,**coverage(fourplan,common),
                    primary_arm_minus_F=bootstrap(pdelta),secondary_arm_minus_F=bootstrap(sdelta),
                    secondary_degradation_minus_primary=bootstrap([s-p for s,p in zip(sdelta,pdelta)])))
    seconds=sum(r['generation_seconds'] for r in batches);tokens=sum(r['generated_tokens'] for r in batches)
    pending=[dict(model=g['model'],arm=g['arm'],workload=g['workload'],generation=g['pending_generation'],grading=g['pending_grading'],
                  unexpected_generation=g['unexpected_generation'],unmatched_grades=g['unmatched_grades'])
             for g in groups if any(g[k] for k in ('pending_generation','pending_grading','generation_failures','unexpected_generation','unmatched_grades'))]
    from .inventory import missing_inventory
    missing_records=sorted(set(missing_inventory(store,state)+invalid_records))
    actual_status='incomplete' if state.get('status')=='complete' and (pending or missing_records) else state.get('status','not-started')
    measured_categories={}
    for event in store.events():
        if event['event']=='end':
            category=event['key'].split('/')[0]
            measured_categories[category]=measured_categories.get(category,0)+event['seconds']
    profile_groups={}
    for row in profiles:
        group=f'{row["arm"]}/b{row["batch"]}-p{row["prompt"]}'
        p=profile_groups.setdefault(group,dict(repeats=0,cached_token_work=0,prefill_seconds=0.,decode_seconds=0.))
        p['repeats']+=1;p['cached_token_work']+=row['batch']*row['measured_cached_forwards']
        p['prefill_seconds']+=row['prefill_seconds'];p['decode_seconds']+=row['decode_seconds']
    for p in profile_groups.values():p['decode_tokens_per_second']=p['cached_token_work']/p['decode_seconds'] if p['decode_seconds'] else None
    return dict(label=state.get('label','Production study records; validation scope recorded separately'),status=actual_status,declared_status=state.get('status'),
        execution_source=state.get('execution_source'),report_source=identity(),
        preparation_complete=bool(state.get('preparation_completed_at')),preparation_completed_at=state.get('preparation_completed_at'),
        decision_pending=state.get('decision_pending',False),operator_selection=state.get('operator_selection'),
        tier=state.get('tier'),quality=groups,paired=paired,cross_model=cross,cross_model_degradation=degradation,spending=store.spending(),
        throughput=dict(generated_tokens=tokens,batch_seconds=seconds,tokens_per_second=tokens/seconds if seconds else None,
            convention='Sum tokens / sum batch wall seconds, each physical batch counted once'),
        profiles=profiles,profile_groups=profile_groups,profile_diagnostics=profile_diagnostics,errors=errors,
        allocations=allocations,numerical_mechanics=numerical,measured_cost_seconds=measured_categories,
        calibration_candidates=calibration_candidates,pilot_diagnostics=pilot_diagnostics,grader_cost_probes=grader_cost_probes,startup_gates=startup_gates,
        pending_inventory=pending,missing_records=missing_records,admission=store.admission(state),
        failure=state.get('failure'),complete=state.get('status')=='complete' and not pending and not missing_records and bool(groups))


def export(store):
    result=summarize(store);dest=store.root/'exports';dest.mkdir(parents=True,exist_ok=True)
    atomic(dest/'report.json',result)
    fields=['model','arm','workload','planned','generated','graded','correct','accuracy_on_planned','truncations','generation_failures','pending_generation','pending_grading','unexpected_generation','unmatched_grades']
    with (dest/'quality.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(result['quality'])
    lines=[f"Study status: {result['status']}",result['label'],
           f"Selected tier: {result['tier']}; main complete: {result['complete']}",
           f"Preparation complete: {result['preparation_complete']}; decision pending: {result['decision_pending']}",
           'Quality denominators include all frozen tasks. Missing grades never disappear from planned denominators.',
           'Paired intervals use seed0/2000 item resamples at one sampling seed; they do not measure run-seed robustness.',
           'Logical packed bytes are hypothetical. Actual int8 containers and GPU peaks are separate.',
           '', '| Model | Arm | Task | Planned | Generated | Graded | Correct | Truncated |',
           '|---|---|---|---:|---:|---:|---:|---:|']
    for row in result['quality']:
        lines.append('| '+' | '.join(str(row[k]) for k in ('model','arm','workload','planned','generated','graded','correct','truncations'))+' |')
    lines+=['',f"Spending: {result['spending']}",f"Throughput: {result['throughput']}",
            f"Diagnostics: {len(result['errors'])} committed long-stream summaries; {len(result['profiles'])} primary fixed-work repeats; {len(result['profile_groups'])} cells.",
            f"Startup gates: {len(result['startup_gates'])}; tolerances and maximum absolute/relative errors are in startup.csv and report.json.",
            f"Calibration: {len(result['calibration_candidates'])} candidate rows; {len(result['pilot_diagnostics'])} development replay summaries.",
            f"Incomplete inventory: {result['pending_inventory']}",f"Missing panel records: {result['missing_records']}",f"Admission: {result['admission']}",f"Failure: {result['failure']}"]
    (dest/'report.md').write_text('\n'.join(lines)+'\n')
    # Standalone SVG, intentionally labeled incomplete when any evidence is missing.
    from html import escape
    bars=[]
    for i,row in enumerate(result['quality']):
        value=row['accuracy_on_planned'] or 0;y=55+i*24
        bars.append(f'<text x="10" y="{y+12}">{escape(row["model"]+" "+row["arm"]+" "+row["workload"])}</text>'
                    f'<rect x="150" y="{y}" width="{value*400:.3f}" height="16" fill="#237a93"/>')
    (dest/'quality.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="700" height="{100+len(bars)*24}">'
        f'<text x="10" y="22">{escape(result["label"])}</text><text x="10" y="42">Status: {escape(result["status"])}; correct / planned</text>'+''.join(bars)+'</svg>')
    detailed_exports(result,dest)
    decision_export(result,dest)
    return result


def decision_export(result,dest):
    admission=result.get('admission')
    if not admission:return
    if admission.get('support')=='legacy-read-only':
        (dest/'decision.md').write_text(
            '# Legacy admission (read-only)\n\n'
            'This historical forecast does not establish explicit operator approval or current tier eligibility.\n'
            'Execution is unsupported; the saved forecast is available in report.json.\n')
        return
    current=admission['current']
    lines=['# Operator decision', '',
        f"Preparation complete: {result['preparation_complete']} at {result['preparation_completed_at']}.",
        f"Main study complete: {result['complete']}. Decision pending: {result['decision_pending']}.",
        f"Preparation recommendation: {admission['recommendation'] or 'neither'}; current recommendation: {current['recommendation'] or 'neither'}.",
        f"Selected tier: {result['tier'] or 'none'}. A recommendation is not approval.", '',
        '| Tier | Main generations | Forecast seconds | Safety + reserve required seconds | Fits now |',
        '|---|---:|---:|---:|---|']
    for tier in ('full','half'):
        lines.append(f"| {tier} | {admission['generation_counts'][tier]} | {admission['seconds'][tier]:.3f} | {admission['required_seconds'][tier]:.3f} | {current['fits'][tier]} |")
    lines += ['', f"Safety factor: {admission['safety_factor']}; reserve seconds: {admission['reserve_seconds']}.",
        f"Measured spending seconds: {current['spending']['measured_seconds']}; charged seconds: {current['spending']['charged_seconds']}.",
        f"Current cumulative remaining seconds: {current['cumulative_remaining_seconds']:.3f}; deadline remaining seconds: {current['deadline_remaining_seconds']:.3f}; effective remaining seconds: {current['remaining_seconds']:.3f}.",
        f"Budget: {current['budget']}. Budget checked at {current['utc']}.",
        'Counts exclude preparation and pilots. Timing and mechanics do not establish benchmark quality or theory validity.', '',
        'After inspecting report.json components/assumptions, replace PATH with your absolute configuration path:',
        '```bash', 'csci5540-study run --config PATH --tier full',
        'csci5540-study run --config PATH --tier half', '```',
        'Choose only a fitting tier. Half is allowed when full is recommended. If neither fits, stop; do not force-run.',
        'To extend: increase cumulative available_hours and/or deadline in PATH, then retry the chosen command with --extend-budget.',
        'An approved frozen study resumes with csci5540-study run --config PATH; tier changes are rejected.']
    (dest/'decision.md').write_text('\n'.join(lines)+'\n')


def _csv(path,rows,fields):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def detailed_exports(result,dest):
    _csv(dest/'startup.csv',result['startup_gates'],['model','status','prefill','cached_steps','weight_dtype','atol','rtol','max_absolute_error','max_relative_error'])
    _csv(dest/'grader-cost.csv',result['grader_cost_probes'],['workload','id','whole_request_seconds','status','source','purpose'])
    paired_rows=[]
    for kind,rows,metric in [('method',result['paired'],'uncertainty'),('cross_model',result['cross_model'],'secondary_minus_primary'),('degradation',result['cross_model_degradation'],'secondary_degradation_minus_primary')]:
        for row in rows:
            interval=row.get(metric) or {}
            compact=dict(row,kind=kind,metric=metric,mean=interval.get('mean'),low=interval.get('low'),high=interval.get('high'))
            for key in ('planned_common_ids','paired_graded_ids','missing_ids'):compact[key]=json.dumps(row[key])
            paired_rows.append(compact)
    _csv(dest/'paired.csv',paired_rows,['kind','metric','model','workload','left','right','arm','planned_common_n','paired_graded_n','missing_n','mean','low','high','interval_scope','planned_common_ids','paired_graded_ids','missing_ids'])
    allocations=[]
    for model,calibration in result['allocations'].items():
        for arm,policy in calibration['policies'].items():
            if policy:
                for layer,choice in policy.items():allocations.append(dict(model=model,arm=arm,layer=layer,**choice))
    _csv(dest/'allocations.csv',allocations,['model','arm','layer','bits','window'])
    costs=[dict(stage=k,measured_seconds=v) for k,v in sorted(result['measured_cost_seconds'].items())]
    _csv(dest/'measured-costs.csv',costs,['stage','measured_seconds'])
    _csv(dest/'calibration-candidates.csv',result['calibration_candidates'],['model','layer','bits','window','output_relative_mse','squared_error',
        'reference_energy','modeled_steady_window_packed_bytes','theoretical_score','theoretical_feasible','layer_snr','min_snr','rejection_reason'])
    profiles=[dict(r,**r['memory']) for r in result['profiles']]
    _csv(dest/'profile.csv',profiles,['arm','batch','prompt','decode','measured_cached_forwards','prefill_seconds','decode_seconds','instrumented',
        'recurrent_actual_bytes','hypothetical_packed_bytes','weights_bytes','convolution_bytes','full_attention_kv_bytes',
        'int8_containers','scales','smoothing','compensators','fp32_update_buffers','peak_allocated_bytes','peak_reserved_bytes'])
    error_rows=[]
    for book in result['errors']:
        for layer in book['layers']:
            error_rows.append(dict(model=book['model'],source=book['source'],**layer))
    error_fields=['model','source','layer','arm','steps','bits','window','initial_state_error','output_squared_error',
        'output_reference_energy','output_relative_mse','state_squared_error','state_reference_energy','recursion_residual',
        'proxy_ratio_mean','proxy_exceedances','proxy_window_outside_calibration_grid','delta_erasure_effect_energy','ex_post_norm_bound','curves','evidence']
    _csv(dest/'error-summary.csv',error_rows,error_fields)
    # Fixed source/layer choice, never chosen for an attractive result. Stream only
    # the first book and lowest linear layer per model; retain all full raw curves.
    for model in ('9B','0.8B'):
        books=[b for b in result['errors'] if b['model']==model]
        if not books or not books[0]['layers']:continue
        book=books[0]
        try:
            lowest=min(int(r['layer']) for r in book['layers'])
            paths=[r for r in book['layers'] if int(r['layer'])==lowest]
        except (KeyError,TypeError,ValueError):continue
        _error_svg(dest/f'error-{model}.svg',paths,model,lowest,book['source'])


def _error_svg(path,rows,model,layer,source):
    import math
    from html import escape
    colors=['#237a93','#d35c37','#718400','#7f4a9f','#008272','#b05985','#666666','#a37d10']
    lines=[]
    for index,row in enumerate(rows):
        from .inventory import reference
        try:p=reference(path.parent.parent,row.get('curves'))
        except ValueError:continue
        if not p.is_file():continue
        if type(row.get('steps')) is not int or row['steps']<=0:continue
        points=[];stride=max(1,row['steps']//256)
        with p.open() as f:
            for line in f:
                try:r=json.loads(line)
                except ValueError:break
                if (not isinstance(r,dict) or type(r.get('step')) is not int
                        or any(type(r.get(k)) not in (float,int) or not math.isfinite(r[k]) or r[k]<0
                               for k in ('state_error','state_reference_energy'))):break
                if r['step']%stride and r['step']!=row['steps']:continue
                ratio=r['state_error']/max(r['state_reference_energy'],1e-30)
                x=60+600*r['step']/8192;y=40+240*(-min(0,max(-16,math.log10(max(1e-16,ratio))))/16)
                points.append(f'{x:.2f},{y:.2f}')
        color=colors[index%len(colors)]
        lines.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="1.2"/>'
                     f'<text x="{65+index*75}" y="320" fill="{color}">{escape(row["arm"])}</text>')
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="720" height="370">'
        f'<text x="10" y="20">{escape(model+"; "+source+"; fixed lowest linear layer "+str(layer))}</text>'
        '<path d="M60 40V280H660" fill="none" stroke="black"/>'
        '<text x="5" y="45">1</text><text x="5" y="280">1e-16</text>'
        '<text x="60" y="300">0</text><text x="615" y="300">8192 steps</text>'
        '<text x="10" y="350">Post-compression state-error / reference energy; logarithmic axis, floor1e-16</text>'+''.join(lines)+'</svg>')


def refresh_spending(store,result):
    """Close the report attempt before publishing its final budget metadata."""
    result['spending']=store.spending()
    result['admission']=store.admission()
    categories={}
    for event in store.events():
        if event['event']=='end':
            category=event['key'].split('/')[0]
            categories[category]=categories.get(category,0)+event['seconds']
    result['measured_cost_seconds']=categories
    dest=store.root/'exports'
    atomic(dest/'report.json',result)
    decision_export(result,dest)
    _csv(dest/'measured-costs.csv',[dict(stage=k,measured_seconds=v) for k,v in sorted(categories.items())],['stage','measured_seconds'])
    path=dest/'report.md'
    lines=path.read_text().splitlines()
    path.write_text('\n'.join(f"Spending: {result['spending']}" if line.startswith('Spending:') else line for line in lines)+'\n')
