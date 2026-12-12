"""Fake backend ONLY tests scheduler and crash mechanics, never scientific metrics."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
import pytest
from leapquant.study.config import Config
from leapquant.study.store import Store,atomic
from leapquant.study.suite import Suite
from leapquant.study.report import export,summarize


def raw(model,arm,ident,correct=None):
    row=dict(model=model,arm=arm,workload='math',id=ident,prompt_ids=[1],output_ids=[2],text='2',
             seed=0,finish_reason='length',truncated=True,generation_status='ok')
    if correct is not None:return {k:row[k] for k in ('model','arm','workload','id')}|dict(correct=correct,status='correct' if correct else 'incorrect')
    return row


def test_independent_report_denominators_paired_and_batch_wall_once(tmp_path):
    store=Store(tmp_path)
    with store.writer():
        state=store.configure(Config(run_dir=str(tmp_path)))
        state['label']='Synthetic scheduler mechanics; NOT benchmark results'
        state['resolved']['quality_tasks']=[dict(model='9B',arm=a,workload='math',id=i) for a in ('F','J') for i in ('a','b','missing')]
        state['status']='incomplete';store.save(state)
        for arm,seconds,flags in [('F',2,[True,False]),('J',3,[False,False])]:
            store.put(f'quality/9B/{arm}/math/batch-0',dict(rows=[raw('9B',arm,i) for i in ('a','b')],
                generated_tokens=4,generation_seconds=seconds))
            store.put(f'grades/9B/{arm}/math/batch-0',dict(rows=[raw('9B',arm,i,c) for i,c in zip(('a','b'),flags)]))
        report=export(store)
        assert report['throughput']['tokens_per_second']==8/5
        f=next(g for g in report['quality'] if g['arm']=='F')
        assert (f['planned'],f['generated'],f['graded'],f['correct'])==(3,2,2,1)
        assert f['accuracy_on_planned']==1/3 and f['accuracy_on_graded']==.5
        assert report['paired'][0]['uncertainty']['n']==2
        assert report['paired'][0]['uncertainty']['mean']==.5
        assert not report['complete'] and len(report['pending_inventory'])==2
        for filename in ('report.json','quality.csv','report.md','quality.svg'):assert (tmp_path/'exports'/filename).exists()


def test_generation_is_not_repeated_after_grade_failure_or_committed_batch(tmp_path,monkeypatch):
    config=Config(run_dir=str(tmp_path),available_hours=120)
    store=Store(tmp_path)
    task=dict(model='9B',arm='F',workload='math',id='a',seed=0)
    with store.writer():
        state=store.configure(config)
        state['freeze']=True;state['tier']='half'
        state['resolved']=dict(batch_size=4,quality_tasks=[task],
            policies={m:{a:None for a in arms} for m,arms in [('9B','FUJPWE'),('0.8B','FUJ')]},
            prompt_ids={'9B':{'math':{'a':[1,2]}}})
        store.save(state)
        class Fake:
            calls=0
            def generate(self,items,policy,**kwargs):
                self.calls+=1
                return dict(rows=[dict(raw('9B','F','a'),prompt_ids=items[0]['prompt_ids'])],generated_tokens=1,generation_seconds=.1,aborted=False)
        fake=Fake();suite=Suite(config,store=store);suite.model=lambda name:fake
        import leapquant.study.suite as module
        def fail(*args):raise RuntimeError('mock grader failure')
        monkeypatch.setattr(module,'grade_math',fail)
        with pytest.raises(RuntimeError):suite.quality({'math':{'a':{'answer':'2'}}},state)
        before=store.path('quality/9B/F/math/batch-0000').read_bytes()
        assert fake.calls==1
        monkeypatch.setattr(module,'grade_math',lambda *args:dict(status='correct',correct=True))
        suite.quality({'math':{'a':{'answer':'2'}}},state)
        assert fake.calls==1 and before==store.path('quality/9B/F/math/batch-0000').read_bytes()
        # Completed run inspection and report path requires no runtime or evaluator.
        state['status']='complete';store.save(state)
    suite=Suite(config,store=store,runtime_factory=lambda *_:pytest.fail('model loaded'))
    report=suite.run()
    assert report['status']=='incomplete' and not report['complete'] and report['missing_records']


def test_interrupt_before_after_atomic_commit_and_unclosed_attempt(tmp_path):
    store=Store(tmp_path);config=Config(run_dir=str(tmp_path))
    with store.writer():
        store.configure(config)
        suite=Suite(config,store=store)
        with pytest.raises(KeyboardInterrupt):
            suite.once('before',lambda cutoff:(_ for _ in ()).throw(KeyboardInterrupt()))
        assert not store.has('before')
        def after(cutoff):
            store.put('after',dict(raw=[1,2]));raise KeyboardInterrupt()
        with pytest.raises(KeyboardInterrupt):suite.once('after',after)
        before=store.path('after').read_bytes()
        assert suite.once('after',lambda cutoff:pytest.fail('duplicated generation'))==dict(raw=[1,2])
        assert store.path('after').read_bytes()==before
        store.journal(dict(event='start',attempt='dead-process',key='attempt',reservation=15))
        assert store.spending()['unclosed_conservative_seconds']==15


def test_installed_cli_outside_repo_provider_free_and_smoke(tmp_path):
    root=Path(__file__).resolve().parents[1]
    command=root/'.venv/bin/csci5540-study'
    # This is the no-deps local editable entry installed into the authorized environment.
    assert command.exists()
    result=subprocess.run([str(command),'--help'],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert 'run' in result.stdout and 'plan' in result.stdout
    result=subprocess.run([str(command),'plan','--config',str(root/'leapquant/study/example.toml')],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['counts']==dict(full=3834,half=1917)
    output=tmp_path/'cli-smoke'
    subprocess.run([str(command),'smoke','--output',str(output)],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert 'Synthetic' in json.loads((output/'records/smoke/summary.json').read_text())['label']


def test_interrupted_export_recomputes_without_model_and_preserves_raw(tmp_path,monkeypatch):
    store=Store(tmp_path)
    with store.writer():
        state=store.configure(Config(run_dir=str(tmp_path)))
        state['label']='Synthetic scheduler mechanics';store.save(state)
        store.put('quality/9B/F/math/batch-0000',dict(rows=[raw('9B','F','a')],generated_tokens=1,generation_seconds=1))
        original=store.path('quality/9B/F/math/batch-0000').read_bytes()
        import leapquant.study.report as module
        original_details=module.detailed_exports
        monkeypatch.setattr(module,'detailed_exports',lambda *args:(_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):export(store)
        monkeypatch.setattr(module,'detailed_exports',original_details)
        report=export(store)
        assert not report['complete'] and store.path('quality/9B/F/math/batch-0000').read_bytes()==original


def test_real_run_cli_fails_closed_before_model_or_container_and_reports_saved_state(tmp_path):
    from dataclasses import asdict
    root=Path(__file__).resolve().parents[1]
    command=root/'.venv/bin/csci5540-study'
    config=tmp_path/'config.json'
    config.write_text(json.dumps(asdict(Config(run_dir=str(tmp_path/'run')))))
    result=subprocess.run([str(command),'run','--config',str(config)],cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode==2 and 'Operator-approved isolated evaluator' in result.stderr
    state=json.loads((tmp_path/'run'/'state.json').read_text())
    assert state['status']=='incomplete' and not (tmp_path/'run'/'records').exists()
    before=(tmp_path/'run'/'state.json').read_bytes()
    result=subprocess.run([str(command),'report','--config',str(config)],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert not json.loads(result.stdout)['complete']
    assert (tmp_path/'run'/'state.json').read_bytes()==before
    report=json.loads((tmp_path/'run'/'exports'/'report.json').read_text())
    assert not report['spending']['unclosed_attempts']


def test_cross_model_degradation_uses_four_way_common_ids(tmp_path):
    store=Store(tmp_path)
    with store.writer():
        state=store.configure(Config(run_dir=str(tmp_path)))
        state['label']='Synthetic report arithmetic mechanics'
        state['resolved']['quality_tasks']=[dict(model=m,arm=a,workload='math',id='same') for m in ('9B','0.8B') for a in ('F','U')]
        store.save(state)
        for model,arm,correct in [('9B','F',True),('9B','U',False),('0.8B','F',True),('0.8B','U',True)]:
            store.put(f'quality/{model}/{arm}/math/batch-0',dict(rows=[raw(model,arm,'same')],generated_tokens=1,generation_seconds=1))
            store.put(f'grades/{model}/{arm}/math/batch-0',dict(rows=[raw(model,arm,'same',correct)]))
        store.put('grades/9B/F/math/extra',dict(rows=[raw('9B','F','unmatched',True)]))
        report=summarize(store)
        row=next(r for r in report['cross_model_degradation'] if r['arm']=='U' and r['workload']=='math')
        assert row['ids']==['same']
        assert row['primary_arm_minus_F']['mean']==-1
        assert row['secondary_arm_minus_F']['mean']==0
        assert row['secondary_degradation_minus_primary']['mean']==1
