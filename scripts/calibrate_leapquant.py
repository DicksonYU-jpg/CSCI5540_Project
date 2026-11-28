#!/usr/bin/env python3
"""Calibrate fixed per-layer bits/windows on frozen exact Qwen3.5 layer inputs."""
import argparse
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
    parser.add_argument('--selection-objective',choices=['budget','memory','error'],default='budget')
    parser.add_argument('--budget-window',type=int,default=16)
    parser.add_argument('--budget-bits',type=int,choices=[4,6,8],default=None)
    parser.add_argument('--budget-scope',choices=['state','buffer'],default='buffer')
    parser.add_argument('--max-output-relative-mse',type=float,default=1e-3)
    args=parser.parse_args()
    if args.dynamic_window or args.mixed_precision or args.layer_policy or args.online_window or args.online_precision:
        parser.error('Calibration sweeps fixed candidates; do not pass policy/online switches')
    if any(p<1 for p in args.candidate_windows) or not math.isfinite(args.max_output_relative_mse) or args.max_output_relative_mse<=0:
        parser.error('candidate windows and output threshold must be positive and finite')
    if args.budget_window<1:parser.error('--budget-window must be positive')
    if args.selection_objective!='budget' and any(a.split('=')[0] in ('--budget-window','--budget-bits','--budget-scope') for a in sys.argv[1:]):
        parser.error('Budget flags require --selection-objective budget; memory/error are explicitly unconstrained')
    requested_grid=dict(bits=list(args.candidate_bits),windows=list(args.candidate_windows))
    reference_bits=args.budget_bits if args.budget_bits is not None else args.bits
    reference_auto_added=args.selection_objective=='budget' and (reference_bits not in args.candidate_bits or args.budget_window not in args.candidate_windows)
    if args.selection_objective=='budget':
        args.candidate_bits=sorted(set(args.candidate_bits+[reference_bits]))
        args.candidate_windows=sorted(set(args.candidate_windows+[args.budget_window]))
        if reference_auto_added:
            print('Added budget reference bits/window to measured grid',flush=True)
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
    budget=None
    if args.selection_objective=='budget':
        from leapquant.budget import allocate_budget
        budget=allocate_budget(layers,model_signature(model),base.compensators,reference_bits,args.budget_window,args.budget_scope)
        for idx,choice in budget['allocations']['joint']['layers'].items():
            chosen=next(c for c in layers[idx]['candidates'] if (c['bits'],c['window'])==(choice['bits'],choice['window']))
            layers[idx].update(bits=choice['bits'],window=choice['window'],selection=chosen,target_met=chosen['target_met'],objective='budget')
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
            objective=args.selection_objective,
            requested_grid=requested_grid,measured_grid=dict(bits=args.candidate_bits,windows=args.candidate_windows),
            reference_auto_added=reference_auto_added,
            objective_description='budget: exact global byte-constrained minimum summed layer error for each ablation; memory: least modeled cost satisfying error threshold, else least error; error: least measured error then modeled cost',
            comparison='same post-boundary suffix starting at largest eligible candidate window',
            budget_scope=args.budget_scope if budget else None,
            memory_scope='candidate state-cost proxy: packed boundary metadata/compensators plus buffer; budget.scope separately defines the hard cap; excludes initial dense state, temporaries, native caches and weights',
            no_global_budget=budget is None,no_hardware_latency_claim=True),
        unquantized_adapter_metrics=parity,layers=layers)
    if budget is not None:profile['budget']=budget
    save(args.output,profile)
    print(args.output)
    print({i:dict(bits=x['bits'],window=x['window'],target_met=x['target_met']) for i,x in layers.items()})


if __name__=='__main__':
    main()
