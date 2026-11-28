import argparse
import copy
import json
from pathlib import Path
import pytest
import torch
from leapquant.benchmarks import format_row,question_provenance,check_calibration_overlap,encode_cases,load_rows,sha
from leapquant.calibration import calibrate_layer_sequences
from leapquant.core import LeapConfig,WindowState
from leapquant.evaluation import continuation_score,choice_continuations,score_choices,aggregate,evaluate_cases
from leapquant.experiment import tiny_model,run
from leapquant.policy import model_signature,model_identity


class Tokens:
    def encode(self,text,add_special_tokens=False):
        # Label continuations are deliberately multi-token here.
        if text.endswith((' A',' B',' C',' D')):
            return [1,2,3,4,ord(text[-1])-ord('A')+5]
        return [1,2,3]


def test_gold_is_never_in_prompt_and_question_template_provenance():
    row=dict(question='What is two plus two?',choices=['1','2','3','4'],answer=0,input_formatted='LEAKED DEMO ANSWERS')
    first=format_row(row,'tinyMMLU',0,'test')
    row['answer']=3
    second=format_row(row,'tinyMMLU',0,'test')
    assert first['prompt']==second['prompt'] and first['gold']!=second['gold']
    assert first['prompt'].endswith('Answer:') and 'LEAKED' not in first['prompt']
    gsm=format_row(dict(question='Compute 2+2',answer='secret reasoning #### 4'),'tinyGSM8k',0,'test')
    assert 'secret' not in gsm['prompt'] and gsm['gold'] is None
    assert question_provenance('HELLO   world')==question_provenance('hello world')


def corpus(question,role='calibration',split='dev'):
    return dict(mode='benchmark',role=role,split=split,items=[dict(id=split+':0',**question_provenance(question))])


def test_overlap_blocks_exact_and_test_source_but_not_shared_boilerplate():
    calibration=dict(corpus=corpus('Unique calibration question'))
    assert check_calibration_overlap(calibration,corpus('Different test question','evaluation','test'))['exact_question_overlap']==0
    with pytest.raises(ValueError,match='exact question'):
        check_calibration_overlap(calibration,corpus('unique   CALIBRATION question','evaluation','test'))
    with pytest.raises(ValueError,match='test source'):
        check_calibration_overlap(dict(corpus=corpus('q','evaluation','test')),corpus('other','evaluation','test'))
    prefix='Shared moral scenario boilerplate. '*6
    warning=check_calibration_overlap(dict(corpus=corpus(prefix+'question A')),corpus(prefix+'question B','evaluation','test'))
    assert warning['prefix_question_overlap']==1 and warning['exact_question_overlap']==0
    assert not check_calibration_overlap(calibration,None)['checked']


def test_local_prepared_native_parquet_sources_and_split_integrity(tmp_path,monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from leapquant import benchmarks
    monkeypatch.setitem(benchmarks.SOURCES,'tinyMMLU',dict(repo='fixture',revision='pinned',directory='all',calibration_split='dev',counts={'dev':2,'test':2}))
    root=tmp_path/'tinyMMLU';root.mkdir()
    files={}
    for split in ('dev','test'):
        rows=[dict(question=f'{split} question {i}',choices=['a','b','c','d'],answer=i) for i in range(2)]
        path=root/f'{split}.parquet';pq.write_table(pa.Table.from_pylist(rows),path)
        files[split]=dict(sha256=sha(path.read_bytes()))
    (root/'manifest.json').write_text(json.dumps(dict(repo='fixture',revision='pinned',files=files)))
    examples,meta=load_rows('tinyMMLU','calibration',tmp_path,1,1)
    assert meta['split']=='dev' and examples[0]['id']=='tinyMMLU:dev:1' and meta['offset']==1
    examples,meta=load_rows('tinyMMLU','evaluation',tmp_path,2)
    assert meta['split']=='test' and all(e['gold'] in (0,1) for e in examples)
    with pytest.raises(ValueError,match='no examples'):load_rows('tinyMMLU','evaluation',tmp_path,1,3)
    with (root/'test.parquet').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):load_rows('tinyMMLU','evaluation',tmp_path,1)


def test_complete_eval_prompt_guard_and_explicit_calibration_truncation():
    row=format_row(dict(question='question',choices=['a','b','c','d'],answer=0),'tinyMMLU',0,'test')
    class LongTokens:
        def encode(self,*args,**kwargs):return list(range(10))
    evaluated=encode_cases([row],LongTokens(),4,'cpu')[0]
    assert evaluated['ids'].shape[1]==10 and not evaluated['provenance']['truncated']
    assert evaluated['provenance']['status']=='skipped_length'
    calibrated=encode_cases([row],LongTokens(),4,'cpu','calibration')[0]
    assert calibrated['ids'].shape[1]==4 and calibrated['provenance']['truncated']
    assert calibrated['provenance']['original_tokens']==10


def trace(length):
    torch.manual_seed(12)
    return [(torch.randn(1,1,4),torch.nn.functional.normalize(torch.randn(1,1,4),dim=-1),
             torch.randn(1,1,4),torch.full((1,1),-.01),torch.full((1,1),.5)) for _ in range(length)]


def test_multisequence_calibration_uses_all_cases_and_reset_same_coverage():
    cfg=LeapConfig(compensators=0,window=4,min_window=1)
    traces=[('short',trace(12)),('long',trace(20))]
    memory=calibrate_layer_sequences(traces,cfg,[4,8],[2,4,8],1.,0,'memory')
    eligible=[c for c in memory['candidates'] if c['eligible']]
    assert all([i['id'] for i in c['items']]==['short','long'] for c in eligible)
    assert all(c['score_start_token_zero_based']==4 for c in eligible)
    assert all(c['scored_samples']==24 for c in eligible)
    assert all(not c['eligible'] for c in memory['candidates'] if c['window']==8)
    error=calibrate_layer_sequences(traces,cfg,[4,8],[2,4,8],1.,0,'error')
    assert error['selection']['output_relative_mse']==min(c['output_relative_mse'] for c in eligible)
    assert memory['selection']['modeled_steady_window_packed_bytes']==min(c['modeled_steady_window_packed_bytes'] for c in eligible)
    # Identical examples must have identical replay error, proving no state leakage.
    repeated=calibrate_layer_sequences([('a',trace(12)),('b',trace(12))],cfg,[4],[2],1.,0)
    a,b=repeated['candidates'][0]['items']
    assert a['squared_error']==b['squared_error'] and a['reference_energy']==b['reference_energy']


def test_multitoken_label_likelihood_and_fast_single_token_path(monkeypatch):
    continuations=choice_continuations(Tokens(),'prompt')
    assert continuations==[[4,5],[4,6],[4,7],[4,8]]
    logits=torch.zeros(6,10);logits[2,4]=2.;logits[3,5]=3.
    expected=float(logits[2].log_softmax(-1)[4]+logits[3].log_softmax(-1)[5])
    assert continuation_score(logits,3,[4,5])==pytest.approx(expected)
    def forbidden(*args,**kwargs):raise AssertionError('single-token labels should not rerun the prompt')
    monkeypatch.setattr('leapquant.evaluation.run',forbidden)
    scores=score_choices(None,torch.tensor([[1,2,3]]),[[1],[2],[3],[4]],None,logits[:3])
    assert len(scores)==4


def test_denominators_include_failed_skipped_cases():
    records=[dict(variants={'v':dict(status='ok',tokens=3,correct=True,metrics=dict(mean_kl=.2,teacher_forced_nll=1.))}),
             dict(variants={'v':dict(status='failed')}),dict(variants={'v':dict(status='skipped_length')})]
    result=aggregate(records,['v'])['v']
    assert result['planned']==3 and result['failed']==1 and result['skipped']==1
    assert result['accuracy_scored']==1. and result['accuracy_correct_over_planned']==pytest.approx(1/3)


@torch.inference_mode()
def test_tiny_hybrid_benchmark_cases_reset_and_fixed_four_way_reports(tmp_path):
    model=tiny_model();torch.set_num_threads(2)
    args=argparse.Namespace(tiny=True,seed=0,data_seed=2,model='tiny',revision='main',resolved_revision='seed:0',
        device='cpu',threads=2,bits=4,window=4,compensators=0,dynamic_window=False,mixed_precision=False,
        online_window=False,online_precision=False,layer_policy=str(tmp_path/'policy.json'),output=str(tmp_path/'result.json'),
        benchmark='tinyMMLU',max_tokens=24,corpus=corpus('held out','evaluation','test'))
    profile=dict(schema_version=1,model=model_identity(args,model),model_signature=model_signature(model),
        representation=dict(compensators=0,format='symmetric-row-smoothed-svd-fp32-v1'),
        calibration=dict(token_ids_sha256='0'*64,corpus=corpus('separate calibration')),
        layers={'0':dict(bits=4,window=2),'1':dict(bits=8,window=4)})
    Path(args.layer_policy).write_text(json.dumps(profile))
    ids=torch.arange(12).reshape(1,-1)
    cases=[dict(id=f'fixture:{i}',ids=ids,prompt='prompt',gold=0,provenance=dict(status='ready',tokens=12)) for i in range(2)]
    result=evaluate_cases(args,model,cases)
    assert len(result['summary'])==5
    assert all(s['completed']==2 and s['planned']==2 for s in result['summary'].values())
    assert len(Path(result['progress_checkpoint']).read_text().splitlines())==10
    first,second=result['records']
    for name in first['variants']:
        assert first['variants'][name]['metrics']==second['variants'][name]['metrics']
    assert result['policy']['overlap_check']['checked']


def test_all_skipped_mmlu_has_visible_denominators_and_existing_checkpoints(tmp_path):
    model=tiny_model()
    args=argparse.Namespace(tiny=False,seed=0,data_seed=2,model='local-fixture',revision='fixture',
        resolved_revision='fixture',device='cpu',threads=2,bits=4,window=4,compensators=0,
        dynamic_window=False,mixed_precision=False,online_window=False,online_precision=False,
        layer_policy=None,output=str(tmp_path/'skipped.json'),benchmark='tinyMMLU',max_tokens=3,
        corpus=corpus('held out','evaluation','test'))
    cases=[dict(id='too-long',ids=torch.arange(12).reshape(1,-1),prompt='prompt',gold=0,
                provenance=dict(status='skipped_length',tokens=12,truncated=False))]
    result=evaluate_cases(args,model,cases)
    assert Path(result['progress_checkpoint']).exists()
    assert Path(result['checkpoint']).exists()
    for entry in result['summary'].values():
        assert entry['planned']==entry['skipped']==1 and entry['completed']==0
        assert entry['accuracy_scored'] is None and entry['accuracy_correct_over_planned']==0.


def test_mmlu_continuation_cap_guard_skips_complete_question_without_running(tmp_path,monkeypatch):
    model=tiny_model()
    args=argparse.Namespace(tiny=False,seed=0,data_seed=2,model='local-fixture',revision='fixture',
        resolved_revision='fixture',device='cpu',threads=2,bits=4,window=4,compensators=0,
        dynamic_window=False,mixed_precision=False,online_window=False,online_precision=False,
        layer_policy=None,output=str(tmp_path/'cap.json'),benchmark='tinyMMLU',max_tokens=4,
        corpus=corpus('held out','evaluation','test'),tokenizer=Tokens())
    cases=[dict(id='continuation-too-long',ids=torch.tensor([[1,2,3]]),prompt='prompt',gold=0,
                provenance=dict(status='ready',tokens=3,truncated=False))]
    def forbidden(*args,**kwargs):raise AssertionError('cap guard must run before any model forward')
    monkeypatch.setattr('leapquant.evaluation.run',forbidden)
    result=evaluate_cases(args,model,cases)
    for entry in result['records'][0]['variants'].values():
        assert entry['status']=='skipped_length_with_continuation'
    assert all(entry['failed']==0 for entry in result['summary'].values())
