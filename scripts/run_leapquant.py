#!/usr/bin/env python3
"""Compare one independently switched LeapQuant variant with native FP32 logits."""
import argparse
from dataclasses import asdict
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leapquant.policy import prepare_policy
from leapquant.experiment import add_arguments, load, config_from, metadata, run, logits_metrics, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    model, ids = load(args)
    if args.cases:
        from leapquant.evaluation import evaluate_cases
        report=evaluate_cases(args,model,args.cases,all_variants=False)
        save(args.output,report)
        print(args.output);print(report['summary'])
        return
    config = config_from(args)
    resolved,policy,_ = prepare_policy(args,model,ids,config)
    baseline, _, _, baseline_time = run(model, ids)
    logits, layers, _, elapsed = run(model, ids, resolved)
    result = dict(metadata=metadata(args,model,ids), config=asdict(config),policy=policy,
                  metrics=logits_metrics(logits,baseline,ids), layers=layers,
                  reference_wall_seconds=elapsed, native_wall_seconds=baseline_time,
                  timing_note='Unfused reference timings include Python/SVD overhead, not LeapQuant speedups')
    save(args.output,result)
    if not any(layer['events'] for layer in layers.values()):
        print('Warning: no completed quantization boundary; provide more tokens than the window.')
    elif not any(ids.shape[1] > entry['effective_config']['window'] for entry in layers.values()):
        print('Warning: no post-boundary readout; this trace cannot measure propagated quantization error.')
    print(args.output)
    print({k:v for k,v in result['metrics'].items() if k!='kl_per_token'})


if __name__=='__main__':
    main()
