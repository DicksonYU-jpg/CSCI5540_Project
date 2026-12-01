import argparse
import json
import sys
from .config import load
from .store import Store,BudgetStop


def main(argv=None):
    parser=argparse.ArgumentParser(prog='csci5540-study',description='One-start/resumable CSCI5540 experiment suite')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('run','plan','status','report'):
        p=sub.add_parser(name)
        p.add_argument('--config',required=True,help='Commented TOML or JSON Config fields')
        if name=='run':p.add_argument('--extend-budget',action='store_true',help='Explicit cumulative hours/deadline extension')
    p=sub.add_parser('smoke',help='Bounded offline numerical integration; synthetic mechanics only')
    p.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    try:
        if args.command=='smoke':
            from .smoke import smoke
            result=smoke(args.output)
        else:
            config=load(args.config);store=Store(config.run_dir)
            if args.command=='plan':
                from .suite import plan
                result=plan(config)
            elif args.command=='status':
                state=store.state()
                from .inventory import missing_inventory
                missing=missing_inventory(store,state)
                status='incomplete' if state.get('status')=='complete' and missing else state.get('status','not-started')
                from dataclasses import replace
                budget=state.get('budget',dict(available_hours=config.available_hours,deadline=config.deadline))
                result=dict(status=status,tier=state.get('tier'),freeze=state.get('freeze',False),
                            spending=store.spending(),budget=budget,remaining_seconds=store.remaining(replace(config,**budget)),failure=state.get('failure'),
                            missing_panel_record_count=len(missing),missing_panel_records=missing[:20])
            elif args.command=='report':
                from .suite import Suite
                with store.writer():result=Suite(config,store=store).report()
            else:
                from .suite import Suite
                result=Suite(config).run(extend=args.extend_budget)
        outcome=result.get('status');complete=result.get('complete',False)
        if args.command in ('run','report'):
            result=dict(status=outcome,complete=complete,tier=result['tier'],spending=result['spending'],
                        missing_panel_record_count=len(result['missing_records']),exports=str(store.root/'exports'))
        print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
        if args.command=='run' and outcome=='insufficient-budget':return 3
        if args.command=='run' and not complete:return 4
        return 0
    except BudgetStop as e:
        print(f'BudgetStop: {e}',file=sys.stderr);return 4
    except (RuntimeError,ValueError,TypeError,TimeoutError,OSError) as e:
        print(f'{type(e).__name__}: {e}',file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
