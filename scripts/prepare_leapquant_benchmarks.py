#!/usr/bin/env python3
"""Download pinned tinyBenchmarks parquet files; never execute archive contents."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leapquant.benchmarks import prepare,SOURCES

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='output/leapquant/benchmarks')
    parser.add_argument('--benchmark',choices=list(SOURCES),nargs='+',default=list(SOURCES))
    args=parser.parse_args()
    print(json.dumps(prepare(args.root,args.benchmark),indent=2))
