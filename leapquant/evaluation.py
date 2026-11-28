"""Independent benchmark-example fidelity and MMLU continuation likelihood scoring."""
from dataclasses import asdict
import json
from pathlib import Path
import torch
from .experiment import run,logits_metrics,metadata,config_from
from .policy import prepare_policy,resolve_policy,model_signature


def choice_continuations(tokenizer,prompt):
    prefix=tokenizer.encode(prompt,add_special_tokens=False)
    continuations=[]
    for label in 'ABCD':
        full=tokenizer.encode(prompt+' '+label,add_special_tokens=False)
        if full[:len(prefix)]!=prefix or len(full)<=len(prefix):
            raise ValueError('Tokenizer retokenizes the prompt/label boundary; cannot score this item safely')
        continuations.append(full[len(prefix):])
    return continuations


def continuation_score(logits,prefix_length,continuation):
    """Logits[t] predicts token t+1. Sum ALL continuation token log probabilities."""
    values=logits[prefix_length-1:prefix_length+len(continuation)-1].log_softmax(-1)
    if values.shape[0]!=len(continuation):raise ValueError('Missing continuation logits')
    target=torch.tensor(continuation,dtype=torch.long,device=values.device)
    return float(values.gather(-1,target[:,None]).sum())


def score_choices(model,ids,continuations,config,prompt_logits):
    if all(len(c)==1 for c in continuations):
        logprobs=prompt_logits[-1].log_softmax(-1)
        return [float(logprobs[c[0]]) for c in continuations]
    scores=[]
    for continuation in continuations:
        full=torch.cat([ids,torch.tensor([continuation],device=ids.device,dtype=ids.dtype)],-1)
        # Independent rerun: never shallow-copy hybrid recurrent/adapter state.
        logits,_,_,_=run(model,full,config)
        scores.append(continuation_score(logits,ids.shape[1],continuation))
    return scores


def aggregate(records,names):
    summary={}
    for name in names:
        entries=[r['variants'].get(name,{}) for r in records]
        success=[e for e in entries if e.get('status')=='ok']
        accuracy=[e for e in success if 'correct' in e]
        correct=sum(e['correct'] for e in accuracy)
        count_tokens=sum(e['tokens'] for e in success)
        nll_tokens=sum(max(0,e['tokens']-1) for e in success)
        summary[name]=dict(planned=len(records),completed=len(success),
            failed=sum(e.get('status')=='failed' for e in entries),
            skipped=sum(e.get('status','').startswith('skipped') for e in entries),
            accuracy_scored=correct/len(accuracy) if accuracy else None,
            accuracy_correct_over_planned=correct/len(records) if accuracy and records else None,
            scored_answers=len(accuracy),correct_answers=correct,
            token_weighted_mean_kl=sum(e['metrics']['mean_kl']*e['tokens'] for e in success)/count_tokens if count_tokens else None,
            token_weighted_nll=sum(e['metrics']['teacher_forced_nll']*(e['tokens']-1) for e in success)/nll_tokens if nll_tokens else None)
    return summary


def evaluate_cases(args,model,cases,all_variants=True):
    if Path(args.output).exists():raise ValueError('Output already exists; choose a new --output')
    base=config_from(args)
    ready=next((c for c in cases if c['provenance']['status']=='ready'),cases[0])
    resolved,policy,profile=prepare_policy(args,model,ready['ids'],base)
    configs={'native_fp32':None}
    if all_variants and profile:
        for windows,bits in ((False,False),(True,False),(False,True),(True,True)):
            configs[f'layer_windows={windows},layer_bits={bits}']=resolve_policy(base,model_signature(model)['linear_layers'],profile,windows,bits)
    else:
        configs['selected_variant']=resolved
    from .budget import selected_budget
    budget_variants={}
    if profile:
        if all_variants:
            budget_variants={f'layer_windows={w},layer_bits={b}':selected_budget(profile,base,w,b) for w,b in ((False,False),(True,False),(False,True),(True,True))}
        else:budget_variants={'selected_variant':selected_budget(profile,base,args.dynamic_window,args.mixed_precision)}
    report=dict(budget_variants=budget_variants,metadata=metadata(args,model,ready['ids']),corpus=args.corpus,
        items=[c['provenance'] for c in cases],policy=policy,
        effective_variants={name:{str(i):asdict(c) for i,c in config.items()} if isinstance(config,dict) else None for name,config in configs.items()},
        scoring_protocol=('MMLU raw zero-shot prompt, leading-space A-D continuation summed loglikelihood; complete prompts only'
            if args.benchmark=='tinyMMLU' else 'GSM8k raw zero-shot question prompt fidelity only; no answer generation or numeric grading'),
        accuracy_supported=args.benchmark=='tinyMMLU' and not args.tiny,
        gsm_accuracy_note='GSM8k prompt fidelity only; answer generation/grading not implemented',
        omitted_variants=None if profile or not all_variants else 'No layer policy: native and fixed selected baseline only')
    checkpoint=Path(args.output).with_suffix('.items.jsonl')
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    if checkpoint.exists():raise ValueError(f'Checkpoint already exists: {checkpoint}; choose a new --output (no silent overwrite/resume)')
    progress=Path(args.output).with_suffix('.progress.jsonl')
    if progress.exists():raise ValueError(f'Progress checkpoint exists: {progress}; choose a new --output')
    progress.touch(exist_ok=False)
    records=[]
    for number,case in enumerate(cases,1):
        entry=dict(id=case['id'],provenance=case['provenance'],variants={})
        status=case['provenance']['status'];continuations=None
        if status=='ready' and report['accuracy_supported']:
            try:
                continuations=choice_continuations(args.tokenizer,case['prompt'])
                if case['ids'].shape[1]+max(map(len,continuations))>args.max_tokens:status='skipped_length_with_continuation'
            except Exception as exc:
                status='failed';entry['error']=f'{type(exc).__name__}: {exc}'
        baseline=None
        for name,config in configs.items():
            if status!='ready':
                entry['variants'][name]=dict(status=status);continue
            print(f'{number}/{len(cases)} {case["id"]} starting {name}',flush=True)
            try:
                logits,layers,_,elapsed=run(model,case['ids'],config)
                if name=='native_fp32':baseline=logits
                if baseline is None:raise RuntimeError('Native baseline failed for this item')
                result=dict(status='ok',tokens=case['ids'].shape[1],metrics=logits_metrics(logits,baseline,case['ids']),
                            layers=layers,reference_wall_seconds=elapsed)
                if continuations:
                    scores=score_choices(model,case['ids'],continuations,config,logits)
                    prediction=max(range(4),key=lambda i:scores[i])
                    result.update(choice_loglikelihoods=scores,prediction=prediction,gold=case['gold'],correct=prediction==case['gold'])
                entry['variants'][name]=result
            except Exception as exc:
                entry['variants'][name]=dict(status='failed',error=f'{type(exc).__name__}: {exc}')
            with progress.open('a') as stream:
                stream.write(json.dumps(dict(id=case['id'],variant=name,result=entry['variants'][name]),allow_nan=False)+'\n');stream.flush()
        records.append(entry)
        with checkpoint.open('a') as stream:stream.write(json.dumps(entry,allow_nan=False)+'\n');stream.flush()
        print(f'{number}/{len(cases)} {case["id"]}: '+', '.join(f'{n}={r["status"]}' for n,r in entry['variants'].items()),flush=True)
    summary=aggregate(records,configs)
    signature=model_signature(model)
    baseline_bytes=sum(4*s['num_value_heads']*s['key_dim']*s['value_dim'] for s in signature['linear_layers'].values())
    for name in configs:
        if report['accuracy_supported'] and summary[name]['accuracy_correct_over_planned'] is None and records:
            summary[name]['accuracy_correct_over_planned']=0.0
        snapshots=[]
        for record in records:
            result=record['variants'].get(name,{})
            if result.get('status')!='ok':continue
            if name=='native_fp32':snapshots.append((baseline_bytes,baseline_bytes))
            else:snapshots.append((sum(x['actual_bytes'] for x in result['layers'].values()),sum(x['logical_packed_bytes'] for x in result['layers'].values())))
        storage=dict(native_fp32_recurrent_payload_bytes=baseline_bytes,scope='end-of-example recurrent-state + pending update buffer snapshots only; excludes native caches, weights, temporary allocations and GPU peaks',
                     samples=len(snapshots))
        for idx,kind in enumerate(('actual','logical_packed')):
            values=[s[idx] for s in snapshots]
            if values:
                mean=sum(values)/len(values)
                storage[kind]=dict(mean_bytes=mean,min_bytes=min(values),max_bytes=max(values),native_payload_over_mean=baseline_bytes/mean if mean else None)
        summary[name]['state_storage']=storage
    report.update(summary=summary,checkpoint=str(checkpoint),progress_checkpoint=str(progress),records=records,
        reliability='A limited subset is a pilot, not an estimate for the complete benchmark; failures/skips remain visible')
    return report
