#!/usr/bin/env python3
"""Native and four fixed-layer policies on independent tinyBenchmarks test questions."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leapquant.experiment import add_arguments,load,save
from leapquant.evaluation import evaluate_cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.set_defaults(output='output/leapquant/benchmark-evaluation.json',max_tokens=512)
    args=parser.parse_args()
    if args.text is not None or args.tokens_file or args.tiny:
        parser.error('Benchmark evaluation requires real benchmark examples; use run_leapquant.py for explicit mechanics input')
    if args.online_window or args.online_precision:parser.error('Main benchmark compares fixed policies, not online controllers')
    model,_=load(args,role='evaluation')
    report=evaluate_cases(args,model,args.cases)
    save(args.output,report)
    print(args.output)
    print(report['summary'])


if __name__=='__main__':main()
