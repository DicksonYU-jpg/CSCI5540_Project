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
from leapquant.calibration import calibrate_layer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.set_defaults(output='output/leapquant/layer-policy.json',max_tokens=128)
    parser.add_argument('--candidate-bits',type=int,choices=[4,6,8],nargs='+',default=[4,6,8])
    parser.add_argument('--candidate-windows',type=int,nargs='+',default=[4,8,16,32])
    parser.add_argument('--max-output-relative-mse',type=float,default=1e-3)
    args=parser.parse_args()
    if args.dynamic_window or args.mixed_precision or args.layer_policy or args.online_window or args.online_precision:
        parser.error('Calibration sweeps fixed candidates; do not pass policy/online switches')
    if any(p<1 for p in args.candidate_windows) or not math.isfinite(args.max_output_relative_mse) or args.max_output_relative_mse<=0:
        parser.error('candidate windows and output threshold must be positive and finite')
    model,ids=load(args)
    base=config_from(args,quantize=False,online_window=False,online_precision=False)
    native,_,_,_=run(model,ids)
    exact,_,traces,_=run(model,ids,base,capture=True)
    layers={str(i):calibrate_layer(trace,base,sorted(set(args.candidate_bits)),
                sorted(set(args.candidate_windows)),args.max_output_relative_mse,i) for i,trace in traces.items()}
    profile=dict(schema_version=SCHEMA_VERSION,model=model_identity(args,model),model_signature=model_signature(model),
        representation=dict(compensators=base.compensators,format='symmetric-row-smoothed-svd-fp32-v1'),
        calibration=dict(**metadata(args,model,ids),text_sha256=hashlib.sha256(args.text.encode()).hexdigest()),
        selection=dict(max_output_relative_mse=args.max_output_relative_mse,
            objective='minimize modeled steady-window logical packed bytes per layer among feasible candidates; otherwise minimum output error',
            comparison='same post-boundary suffix starting at largest eligible candidate window',
            memory_scope='packed boundary metadata/compensators plus a full update buffer; excludes initial dense zero state, temporaries, native caches and weights',
            no_global_budget=True,no_hardware_latency_claim=True),
        unquantized_adapter_metrics=logits_metrics(exact,native,ids),layers=layers)
    save(args.output,profile)
    print(args.output)
    print({i:dict(bits=x['bits'],window=x['window'],target_met=x['target_met']) for i,x in layers.items()})


if __name__=='__main__':
    main()
