"""Pinned tinyBenchmarks sources and answer-free, zero-shot independent prompts."""
from pathlib import Path
import hashlib
import json
import shutil

SOURCES={
 'tinyMMLU':dict(repo='tinyBenchmarks/tinyMMLU',revision='cd6a8ee9e1e6f3f18f683535f6c096c386a85da3',
                 directory='all',calibration_split='dev',counts={'dev':285,'test':100}),
 'tinyGSM8k':dict(repo='tinyBenchmarks/tinyGSM8k',revision='b870449ed96ee3e308748b550908332450ec4098',
                  directory='main',calibration_split='train',counts={'train':7473,'test':100})}
LETTERS='ABCD'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def normalized_question(text):
    return ' '.join(text.split()).casefold()


def question_provenance(question):
    normalized=normalized_question(question)
    # Prefix fingerprint detects a shared truncated question, not merely equal whole prompts.
    return dict(question_sha256=sha(normalized.encode()),question_prefix_sha256=sha(normalized[:128].encode()))


def format_row(row,benchmark,index,split):
    question=row.get('question')
    if not isinstance(question,str) or not question.strip():
        raise ValueError('Dataset question must be a nonempty string')
    if benchmark=='tinyMMLU':
        choices=row.get('choices')
        answer=row.get('answer')
        if not isinstance(choices,(list,tuple)) or len(choices)!=4 or not all(isinstance(x,str) for x in choices):
            raise ValueError('MMLU row needs four string choices')
        if type(answer) is not int or not 0<=answer<4:
            raise ValueError('MMLU answer must be an integer 0..3')
        prompt='Question: '+question.strip()+''.join(f'\n{letter}. {choice}' for letter,choice in zip(LETTERS,choices))+'\nAnswer:'
        gold=answer
    else:
        prompt='Question: '+question.strip()+'\nAnswer:'
        gold=None  # GSM accuracy is deliberately unsupported; never include reference reasoning.
    return dict(id=f'{benchmark}:{split}:{index}',source_index=index,split=split,
                prompt=prompt,gold=gold,**question_provenance(question),prompt_sha256=sha(prompt.encode()))


def prepare(root,benchmarks=None):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    result={}
    for name in benchmarks or SOURCES:
        source=SOURCES[name];files={}
        for split,expected in source['counts'].items():
            filename=f"{source['directory']}/{split}-00000-of-00001.parquet"
            cached=Path(hf_hub_download(source['repo'],filename,repo_type='dataset',revision=source['revision']))
            target=root/name/f'{split}.parquet';target.parent.mkdir(parents=True,exist_ok=True)
            if target.resolve()!=cached.resolve():shutil.copyfile(cached,target)
            count=pq.read_metadata(target).num_rows
            if count!=expected:raise ValueError(f'{name}:{split} row count mismatch')
            files[split]=dict(path=str(target.resolve()),source_file=filename,sha256=sha(target.read_bytes()),rows=count)
        manifest=dict(benchmark=name,**source,files=files)
        (root/name/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        result[name]=manifest
    return result


def load_rows(benchmark,role,root=None,limit=8,offset=0):
    import pyarrow.parquet as pq
    if limit<1 or offset<0:raise ValueError('--examples must be positive and --offset nonnegative')
    source=SOURCES[benchmark]
    split=source['calibration_split'] if role=='calibration' else 'test'
    filename=f"{source['directory']}/{split}-00000-of-00001.parquet"
    if root:
        path=Path(root)/benchmark/f'{split}.parquet'
        manifest=json.loads((path.parent/'manifest.json').read_text())
        if manifest.get('revision')!=source['revision'] or manifest.get('repo')!=source['repo']:
            raise ValueError('Prepared dataset identity/revision differs from pinned source')
        expected_hash=manifest['files'][split]['sha256']
        if sha(path.read_bytes())!=expected_hash:raise ValueError('Prepared dataset hash mismatch')
    else:
        from huggingface_hub import hf_hub_download
        path=Path(hf_hub_download(source['repo'],filename,repo_type='dataset',revision=source['revision']))
    rows=pq.read_table(path).to_pylist()
    if len(rows)!=source['counts'][split]:raise ValueError('Pinned dataset row count mismatch')
    if offset>=len(rows):raise ValueError('--offset selects no examples')
    examples=[format_row(row,benchmark,i,split) for i,row in enumerate(rows[offset:offset+limit],start=offset)]
    corpus=dict(mode='benchmark',benchmark=benchmark,dataset=source['repo'],dataset_revision=source['revision'],
        split=split,role=role,source_file=filename,file_sha256=sha(path.read_bytes()),
        available_examples=len(rows),requested_examples=limit,offset=offset,selected_examples=len(examples),selection=f'contiguous source rows offset={offset}, limit={limit}',
        protocol='raw zero-shot question/choices + Answer:, no gold or input_formatted demonstrations',
        official_fewshot_protocol=False,items=[{k:e[k] for k in ('id','question_sha256','question_prefix_sha256','prompt_sha256')} for e in examples])
    corpus['question_set_sha256']=sha(json.dumps(corpus['items'],sort_keys=True).encode())
    return examples,corpus


def encode_cases(examples,tokenizer,max_tokens,device,role="evaluation"):
    import torch
    from .policy import token_hash
    cases=[]
    for example in examples:
        values=tokenizer.encode(example['prompt'],add_special_tokens=False)
        original_tokens=len(values)
        if role=='calibration':values=values[:max_tokens]
        info={k:v for k,v in example.items() if k not in ('prompt','gold')}
        ids=torch.tensor([values],dtype=torch.long,device=device)
        info.update(tokens=len(values),original_tokens=original_tokens,token_ids_sha256=token_hash(ids),truncated=len(values)<original_tokens,
                    status='ready' if 2<=len(values)<=max_tokens else 'skipped_length',max_tokens=max_tokens)
        cases.append(dict(**example,ids=ids,provenance=info))
    return cases


def corpus_token_hash(cases):
    return sha(json.dumps([c['provenance']['token_ids_sha256'] for c in cases]).encode())


def check_calibration_overlap(calibration,evaluation):
    if not evaluation or evaluation.get('mode')!='benchmark':
        return dict(checked=False,warning='Explicit text/token mechanics input: content separation is not guaranteed')
    source=calibration.get('corpus')
    if not source or source.get('mode')!='benchmark':
        raise ValueError('Benchmark evaluation requires a benchmark-calibrated policy with split/question provenance')
    if source.get('role')!='calibration' or source.get('split')=='test':
        raise ValueError('Policy was calibrated on an evaluation/test source; recalibrate on dev/train')
    ref={x['question_sha256'] for x in source['items']}
    prefix={x['question_prefix_sha256'] for x in source['items']}
    exact=[x['id'] for x in evaluation['items'] if x['question_sha256'] in ref]
    partial=[x['id'] for x in evaluation['items'] if x['question_prefix_sha256'] in prefix]
    if exact:
        raise ValueError(f'Calibration/evaluation exact question overlap detected: {exact}')
    return dict(checked=True,exact_question_overlap=0,prefix_question_overlap=len(partial),
                prefix_match_ids=partial,prefix_warning='Shared first-128-character templates are not proof of question leakage',
                normalization='whitespace collapse + casefold; first 128 normalized characters for prefix check')
