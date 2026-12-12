"""Preparation-routing mechanics only: every external source is replaced locally."""
import copy
from dataclasses import replace
from pathlib import Path
import pytest
from leapquant.study.config import Config,Model
from leapquant.study.tasks import prepare,validate_inputs,fixed_source


def test_opt_in_pinned_sources_canonical_eligibility_and_reasoning_offsets(tmp_path,monkeypatch):
    import leapquant.study.tasks as module
    import datasets
    import huggingface_hub
    import evalplus.data
    import evalplus.data.mbpp
    calls=[]
    class API:
        def __init__(self,token):assert token is False
        def dataset_info(self,name,token):
            assert token is False;calls.append(('revision',name))
            return type('Revision',(),dict(sha='synthetic-source-revision'))()
    monkeypatch.setattr(huggingface_hub,'HfApi',API)
    def dataset(name,*args,**kwargs):
        calls.append(('dataset',name,args,kwargs))
        assert kwargs['revision']=='synthetic-source-revision' and kwargs['token'] is False
        if name=='HuggingFaceH4/MATH-500':return [dict(unique_id=f'm{i:03}',problem='q',answer='2') for i in range(500)]
        if name=='openai/gsm8k':
            assert args==('main',) and kwargs['split']=='train'
            return [dict(question=f'gsm{i}',answer='a') for i in range(30)]
        assert name=='google-research-datasets/mbpp' and args==('full',) and kwargs['split']=='train'
        return [dict(task_id=i,text='task',test_list=['assert f(1)==1']) for i in range(400,420)]
    monkeypatch.setattr(datasets,'load_dataset',dataset)
    def plus(**kwargs):
        calls.append(('plus',kwargs));assert kwargs==dict(version='v0.2.0',noextreme=False)
        return {f'Mbpp/{i}':dict(task_id=f'Mbpp/{i}',prompt='p',canonical_solution='code text',atol=0.,entry_point='f',base_input=[[1]],plus_input=[[2]]) for i in range(378)}
    monkeypatch.setattr(evalplus.data,'get_mbpp_plus',plus)
    monkeypatch.setattr(evalplus.data.mbpp,'mbpp_serialize_inputs',lambda identity,inputs:inputs)
    monkeypatch.setattr(evalplus.data.mbpp,'MBPP_OVERRIDE_PATH',None)
    def keys(split,limit):
        calls.append(('listing',split,limit))
        for i in range(20):yield dict(key=f'{split}/{i:05}.txt',etag='listing',generation=None)
    monkeypatch.setattr(module,'_book_keys',keys)
    def download(url):
        calls.append(('book',url));return url.rsplit('/',1)[-1].encode(),{'x-goog-generation':'synthetic-generation','ETag':'synthetic-etag'}
    monkeypatch.setattr(module,'_public_json',download)
    class Tokenizer:
        def encode(self,text,**kwargs):
            if text.endswith('.txt'):return [1]*(8300 if text=='00000.txt' else 9000)
            return [2]*1200
    model_path=tmp_path/'local-model';model_path.mkdir()
    models={name:Model(identifier, str(model_path),'synthetic-tokenizer-revision') for name,identifier in [('9B','Qwen/Qwen3.5-9B'),('0.8B','Qwen/Qwen3.5-0.8B')]}
    config=Config(prepare=True,inputs=str(tmp_path/'prepared.json'),models=models)
    with pytest.raises(ValueError,match='explicitly'):
        prepare(replace(config,prepare=False),{})
    prepared=prepare(config,{name:Tokenizer() for name in models})
    assert validate_inputs(prepared) is prepared
    assert len([c for c in calls if c[0]=='book'])==12
    assert prepared['tokens']['9B']['test'][0]['id']=='pg19:test/00000.txt'
    assert len(prepared['tokens']['9B']['test'][0]['tokens'])==8300
    assert fixed_source(prepared,'9B')['id']=='pg19:test/00001.txt'
    assert prepared['sources']['tokenizers']['9B']['revision']=='synthetic-tokenizer-revision'
    assert [d['source_id'] for d in prepared['dev'][:10]]==list(map(str,range(10)))
    assert all(int(c['id'])>=10 for s in prepared['tokens']['0.8B']['calibration'][4:] for c in s['constituents'])
    assert all('train%2F' not in c[-1] for c in calls if c[0]=='book')
    assert (tmp_path/'prepared.json').exists()
