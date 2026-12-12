#!/usr/bin/env python3
"""Calibrate fixed per-layer bits/windows on frozen exact Qwen3.5 layer inputs."""
import argparse
import copy
from dataclasses import asdict
import hashlib
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leapquant.experiment import add_arguments,load,config_from,metadata,run,save,logits_metrics
from leapquant.policy import SCHEMA_VERSION,model_identity,model_signature,token_hash
from leapquant.calibration import calibrate_layer_sequences


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.set_defaults(output='output/leapquant/layer-policy.json',max_tokens=128)
    parser.add_argument('--candidate-bits',type=int,choices=[4,6,8],nargs='+',default=[4,6,8])
    parser.add_argument('--candidate-windows',type=int,nargs='+',default=[4,8,16,32])
    parser.add_argument('--error-model',choices=['empirical','theoretical'],default='empirical')
    parser.add_argument('--theory-min-snr',type=float,default=10.0,help='Measured layer Frobenius anti-swamping heuristic; not a certified incoherence threshold')
    parser.add_argument('--selection-objective',choices=['budget','memory','error'],default='budget')
    parser.add_argument('--budget-window',type=int,default=16)
    parser.add_argument('--budget-bits',type=int,choices=[4,6,8],default=None)
    parser.add_argument('--precision-budget-bits',type=int,choices=[4,6,8],nargs='+',default=[6],help='Weighted average residual-bit caps; sweep reuses one measurement pass')
    parser.add_argument('--no-precision-budget',action='store_true',help='Explicit legacy buffer/resource-only allocation')
    parser.add_argument('--budget-scope',choices=['state','buffer'],default='buffer')
    parser.add_argument('--max-output-relative-mse',type=float,default=1e-3)
    args=parser.parse_args()
    if args.error_model=='theoretical' and args.selection_objective!='budget':
        parser.error('--error-model theoretical requires --selection-objective budget')
    if not math.isfinite(args.theory_min_snr) or args.theory_min_snr<=0:parser.error('--theory-min-snr must be positive and finite')
    if args.error_model=='empirical' and any(a.split('=')[0]=='--theory-min-snr' for a in sys.argv[1:]):
        parser.error('--theory-min-snr requires --error-model theoretical')
    if args.dynamic_window or args.mixed_precision or args.layer_policy or args.online_window or args.online_precision:
        parser.error('Calibration sweeps fixed candidates; do not pass policy/online switches')
    if any(p<1 for p in args.candidate_windows) or not math.isfinite(args.max_output_relative_mse) or args.max_output_relative_mse<=0:
        parser.error('candidate windows and output threshold must be positive and finite')
    if args.budget_window<1:parser.error('--budget-window must be positive')
    if args.selection_objective!='budget' and any(a.split('=')[0] in ('--budget-window','--budget-bits','--budget-scope','--precision-budget-bits','--no-precision-budget') for a in sys.argv[1:]):
        parser.error('Budget flags require --selection-objective budget; memory/error are explicitly unconstrained')
    dual=args.selection_objective=='budget' and not args.no_precision_budget
    if dual and args.budget_bits is not None:
        parser.error('--budget-bits is legacy buffer-only; use --precision-budget-bits 4 6 8, or --no-precision-budget')
    if dual and args.budget_scope!='buffer':
        parser.error('Independent precision budget requires --budget-scope buffer; use --no-precision-budget for legacy state scope')
    if args.no_precision_budget and any(a.split('=')[0]=='--precision-budget-bits' for a in sys.argv[1:]):
        parser.error('--no-precision-budget cannot be combined with --precision-budget-bits')
    requested_grid=dict(bits=list(args.candidate_bits),windows=list(args.candidate_windows))
    reference_values=sorted(set(args.precision_budget_bits)) if dual else [args.budget_bits if args.budget_bits is not None else args.bits]
    reference_auto_added=args.selection_objective=='budget' and (any(b not in args.candidate_bits for b in reference_values) or args.budget_window not in args.candidate_windows)
    if args.selection_objective=='budget':
        args.candidate_bits=sorted(set(args.candidate_bits+reference_values))
        args.candidate_windows=sorted(set(args.candidate_windows+[args.budget_window]))
        if reference_auto_added:print('Added all budget reference bits/window to the shared measured grid',flush=True)
    model,ids=load(args,role='calibration')
    base=config_from(args,quantize=False,online_window=False,online_precision=False)
    cases=args.cases or [dict(id='explicit-sequence',ids=ids,provenance=dict(status='ready'))]
    if args.selection_objective=='budget' and any(c['ids'].shape[1]<=2*args.budget_window for c in cases):
        parser.error(f'Budget reference window {args.budget_window} needs >{2*args.budget_window} actual tokens in EVERY calibration example; increase --max-tokens or select longer calibration questions')
    layer_traces={};parity=[]
    for case in cases:
        if case['provenance']['status']!='ready':continue
        # Each run creates a fresh adapter and native cache: no recurrence across examples.
        native,_,_,_=run(model,case['ids'])
        exact,_,traces,_=run(model,case['ids'],base,capture=True)
        parity.append(dict(id=case['id'],metrics=logits_metrics(exact,native,case['ids'])))
        for i,trace in traces.items():layer_traces.setdefault(i,[]).append((case['id'],trace))
    layers={str(i):calibrate_layer_sequences(sequences,base,sorted(set(args.candidate_bits)),
                sorted(set(args.candidate_windows)),args.max_output_relative_mse,i,'error' if args.selection_objective=='budget' else args.selection_objective)
                for i,sequences in layer_traces.items()}
    if args.error_model=='theoretical':
        from leapquant.theory import attach_theory
        attach_theory(layers,layer_traces,base.compensators,args.theory_min_snr)
    provenance=metadata(args,model,ids)
    if args.cases:
        from leapquant.benchmarks import corpus_token_hash
        provenance['token_ids_sha256']=corpus_token_hash(args.cases)
    provenance.update(corpus=args.corpus,items=[c['provenance'] for c in cases],
                      text_sha256=hashlib.sha256(args.text.encode()).hexdigest() if args.text else None)
    profile=dict(schema_version=SCHEMA_VERSION,model=model_identity(args,model),model_signature=model_signature(model),
        representation=dict(compensators=base.compensators,format='symmetric-row-smoothed-svd-fp32-v1'),
        calibration=provenance,
        selection=dict(max_output_relative_mse=args.max_output_relative_mse,
            objective=args.selection_objective,error_model=args.error_model,
            theory_min_snr=args.theory_min_snr if args.error_model=='theoretical' else None,
            requested_grid=requested_grid,measured_grid=dict(bits=args.candidate_bits,windows=args.candidate_windows),
            reference_auto_added=reference_auto_added,
            objective_description='budget: exact global byte-constrained minimum summed layer error for each ablation; memory: least modeled cost satisfying error threshold, else least error; error: least measured error then modeled cost',
            comparison='same post-boundary suffix starting at largest eligible candidate window',
            budget_scope=args.budget_scope if args.selection_objective=='budget' else None,
            memory_scope='candidate state-cost proxy: packed boundary metadata/compensators plus buffer; budget.scope separately defines the hard cap; excludes initial dense state, temporaries, native caches and weights',
            precision_budget_caps=reference_values if dual else [],
            measurement_passes=1,
            no_global_budget=args.selection_objective!='budget',no_hardware_latency_claim=True),
        unquantized_adapter_metrics=parity,layers=layers)
    if args.selection_objective!='budget':
        save(args.output,profile);print(args.output);return
    from leapquant.budget import allocate_budget
    outputs=[]
    for reference_bits in reference_values:
        result=copy.deepcopy(profile)
        budget=allocate_budget(layers,model_signature(model),base.compensators,reference_bits,args.budget_window,
                               args.budget_scope,precision_bits=reference_bits if dual else None,
                               error_model=args.error_model,theory_min_snr=args.theory_min_snr)
        result['budget']=budget
        for idx,choice in budget['allocations']['joint']['layers'].items():
            chosen=next(c for c in result['layers'][idx]['candidates'] if (c['bits'],c['window'])==(choice['bits'],choice['window']))
            result['layers'][idx].update(bits=choice['bits'],window=choice['window'],selection=chosen,target_met=chosen['target_met'],objective='budget')
        destination=Path(args.output)
        if len(reference_values)>1:destination=destination.with_name(destination.stem+f'-b{reference_bits}'+destination.suffix)
        save(destination,result)
        outputs.append(dict(precision_budget_bits=reference_bits if dual else None,path=str(destination.resolve()),
                            evaluation_bits=reference_bits,evaluation_window=args.budget_window))
        print(f'{destination}: evaluate with --bits {reference_bits} --window {args.budget_window}',flush=True)
    if len(outputs)>1:
        save(args.output,dict(kind='leapquant-precision-budget-sweep',schema_version=1,profiles=outputs,
            model=profile['model'],measurement_passes=1,shared_measurement=dict(
                grid=profile['selection']['measured_grid'],calibration=profile['calibration'],
                trace_sha256={idx:entry['trace_sha256'] for idx,entry in profile['layers'].items()}),
            note='Index only. Pass a listed profile, not this index, to --layer-policy. Each fixed baseline uses its precision budget bits and reference window.'))
        print(f'Sweep index: {args.output}',flush=True)



if __name__=='__main__':
    main()
