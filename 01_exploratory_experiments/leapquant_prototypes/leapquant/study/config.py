"""The reviewed protocol. TOML overrides operational fields only; comments are help."""
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import json
import random
import tomllib

BCH_ARMS = ('BCH-Alt-4-16', 'BCH-Alt-4-16-NoTemporal', 'Hadamard-4-16', 'Window-INT4-16')
BCH_SPEC = dict(format='bch-alt-constrained-fp32-buffer-packed-int4-v1', window=16, group=32, bits=4, codes=[-7, 7],
            rounding='nearest-even', seed=5540, compensators=0,
            sign_rng='CPU torch.Generator seed=5540+1000003*layer; key then value randint(0,2)*2-1',
            rotation='normalized Sylvester; Hk=Dk H0, Hv=Dv H0',
            decay='original-coordinate scalar exp(g)', buffers='FP32')


MODELS = ('9B', '0.8B')
ARMS = {'9B': ('F', 'U', 'J', 'P', 'W', 'E'), '0.8B': ('F', 'U', 'J')}
BITS, WINDOWS, RANK, MIN_SNR = (4, 6, 8), (8, 16, 32, 64), 6, 10.0
SAMPLING = dict(thinking=True, root_seed=0, max_new_tokens=8192, temperature=1.,
                top_p=.95, top_k=20, presence_penalty=1.5)

@dataclass
class Model:
    identifier: str
    path: str = ''                 # Operator-provisioned local post-trained checkpoint.
    revision: str = ''             # Resolved checkpoint revision, required in production.

@dataclass
class Sandbox:
    approved: bool = False         # Explicit operator approval after independent security review.
    image: str = ''                # Existing image ID sha256:... or immutable repo@sha256:... .
    engine: str = 'docker'
    cpus: float = 2.
    memory_mb: int = 2048
    pids: int = 128
    scratch_mb: int = 256
    wall_seconds: int = 180
    output_bytes: int = 1048576

@dataclass
class Config:
    run_dir: str = 'output/study/run'
    inputs: str = 'output/study/inputs.json'  # Prepared manifest; no user-authored banks needed.
    prepare: bool = False           # Only this explicit switch permits public data preparation.
    device: str = 'cuda:0'
    available_hours: float = 120.
    deadline: str = '2026-12-07T20:00:00+08:00'
    safety_factor: float = 1.2
    reserve_hours: float = 12.
    task_seconds: float = 7200.     # Upper bound for any one durable attempt.
    batch_size: int = 4             # Initial batch; only OOM before freeze permits 2 or 1.
    trace_chunk: int = 64
    max_source_books: int = 128      # Bounded lazy listing/download, never full corpus.
    models: dict = field(default_factory=lambda: {
        '9B': Model('Qwen/Qwen3.5-9B'), '0.8B': Model('Qwen/Qwen3.5-0.8B')})
    sandbox: Sandbox = field(default_factory=Sandbox)

    def validate(self):
        if type(self.prepare) is not bool or type(self.sandbox.approved) is not bool:
            raise ValueError('Preparation and sandbox approval must be explicit booleans')
        if any(not isinstance(getattr(self,key),str) for key in ('run_dir','inputs','device','deadline')):
            raise ValueError('Paths, device and deadline must be strings')
        if set(self.models) != set(MODELS):
            raise ValueError('Both prescribed models are required')
        for name, identifier in zip(MODELS, ('Qwen/Qwen3.5-9B', 'Qwen/Qwen3.5-0.8B')):
            if (self.models[name].identifier != identifier or not isinstance(self.models[name].path,str)
                    or not isinstance(self.models[name].revision,str)):
                raise ValueError('Post-trained model identity is fixed')
        for key in ('available_hours','task_seconds','safety_factor'):
            if type(getattr(self,key)) not in (int,float) or not 0 < getattr(self,key) < float('inf'):
                raise ValueError(f'Invalid {key}')
        if (type(self.reserve_hours) not in (int,float) or not 0<=self.reserve_hours<float('inf')
                or self.safety_factor < 1 or type(self.batch_size) is not int or self.batch_size not in (1,2,4)):
            raise ValueError('Invalid budget or batch setting')
        if (type(self.trace_chunk) is not int or type(self.max_source_books) is not int
                or not 1 <= self.trace_chunk <= 256 or not 8 <= self.max_source_books <= 1024):
            raise ValueError('Invalid bounded preparation/capture setting')
        if datetime.fromisoformat(self.deadline).tzinfo is None:
            raise ValueError('Deadline must include timezone')
        return self

    def scientific(self):
        d = self.serialized() if isinstance(self, PanelConfig) else asdict(self)
        for key in ('available_hours','deadline','prepare'):
            d.pop(key)
        return json.loads(json.dumps(dict(config=d, protocol=protocol())))


@dataclass
class PanelConfig(Config):
    """Explicit bounded 9B panel; legacy Config serialization stays unchanged."""
    panel: str = 'mgsm-mbpp'
    benchmark: str = 'mgsm_en'
    max_new_tokens: int = 16384
    arms: list = field(default_factory=lambda: ['F'])
    bch: dict | None = None

    def validate(self):
        super().validate()
        if self.panel != 'mgsm-mbpp' or self.benchmark != 'mgsm_en':
            raise ValueError('Unknown bounded benchmark panel')
        if type(self.max_new_tokens) is not int or self.max_new_tokens <= 0:
            raise ValueError('max_new_tokens must be a positive integer')
        if (not isinstance(self.arms, list) or not self.arms
                or any(a not in ('F', 'LQ4-16-reference', *BCH_ARMS) for a in self.arms)
                or len(set(self.arms)) != len(self.arms)):
            raise ValueError('Select unique registered panel arms')
        if self.bch is not None and (not isinstance(self.bch, dict) or set(self.bch) != {'artifact', 'spec'}
                or not isinstance(self.bch['artifact'], str) or not self.bch['artifact'] or self.bch['spec'] != BCH_SPEC):
            raise ValueError('BCH settings require artifact path and immutable variant spec')
        if any(a in BCH_ARMS for a in self.arms):
            if self.bch is None:
                raise ValueError('BCH arms require calibrated artifact settings')
            if (self.max_new_tokens != 16384 or self.batch_size != 4
                    or self.models['9B'].revision != 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'):
                raise ValueError('BCH benchmark requires pinned 9B revision, batch4, cap16384')
        if self.prepare:
            raise ValueError('Panel requires already prepared inputs')
        return self

    def serialized(self):
        result = asdict(self)
        if self.bch is None:
            result.pop('bch')
        return result

    def sampling(self, cap=None):
        return dict(SAMPLING, max_new_tokens=self.max_new_tokens if cap is None else cap)


def panel_tasks(math_ids, code_ids, arms):
    """Paired streams; retain canonical legacy MBPP ordering and seeds."""
    if set(math_ids) != {f'MGSM/en/{i:03}' for i in range(250)} or len(code_ids) != 378:
        raise ValueError('Require exact MGSM English250 and MBPP+378 memberships')
    tasks = []
    for arm in arms:
        for workload, ids in [('math', membership(math_ids)), ('code', membership(code_ids))]:
            for item in ids:
                seed = int(item.rsplit('/', 1)[1]) if workload == 'math' else 10000 + sorted(ids).index(item)
                tasks.append(dict(model='9B', arm=arm, workload=workload, id=item, seed=seed))
    return tasks


def load(path):
    p = Path(path)
    d = tomllib.loads(p.read_text()) if p.suffix == '.toml' else json.loads(p.read_text())
    if not isinstance(d,dict):raise ValueError('Configuration must be an object')
    if 'models' in d:
        if not isinstance(d['models'],dict):raise ValueError('Models configuration must be an object')
        d['models'] = {k: Model(**v) for k,v in d['models'].items()}
    if 'sandbox' in d:
        d['sandbox'] = Sandbox(**d['sandbox'])
    return (PanelConfig if 'panel' in d else Config)(**d).validate()


def candidate_pairs(saved=None):
    """One canonical Cartesian grid; reports use the frozen protocol."""
    return [(b,p) for b in (saved["bits"] if saved is not None else BITS)
            for p in (saved["windows"] if saved is not None else WINDOWS)]


def protocol():
    from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
    return dict(models=MODELS, arms=ARMS, bits=BITS, windows=WINDOWS, rank=RANK, min_snr=MIN_SNR,
                compressor_format=FORMAT,
                inference_semantics=dict(F='native Qwen inference; unmodified kernels and cache; native state dtype',
                    capture='internal custom FP32 frozen-input reference', replay_control='FP32-reference'),
                sampling=SAMPLING, bootstrap=dict(seed=0,resamples=2000),
                graders=dict(math_verify='0.9.0',math_final='last complete boxed answer after </think>, verified parser',
                    evalplus='0.3.1',mbpp='v0.2.0',noextreme=False,base_only=False,fast_check=False,
                    min_time_limit=1.,gt_time_limit_factor=4.,math_parser_seconds=5,math_verify_seconds=5,
                    code_prompt='EvalPlus task prompt stripped plus newline, in thinking chat',code_extraction='EvalPlus sanitize on post-thinking final text'),
                calibration=dict(natural=4, reasoning=4,prefill=32,steps=2048),
                theory_grid=dict(model="9B",books=2,prefill=32,steps=2048,pilot_steps=256),
                error=dict(primary_books=8,secondary_books=2,prefill=32,steps=8192),
                profile=dict(cells=12,warmups_per_cell=1,repeats_per_cell=5,cached_forwards=256))


def membership(ids):
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate canonical IDs')
    out = sorted(ids)
    random.Random(0).shuffle(out)
    return out


def quality_tasks(math_ids, code_ids, tier):
    if tier not in ('full','half') or len(math_ids)!=500 or len(code_ids)!=378:
        raise ValueError('Require exact MATH500 and sanitized MBPP+378 memberships')
    math_ids, code_ids = membership(math_ids), membership(code_ids)
    main = (500,378) if tier=='full' else (250,189)
    nested = (100,100) if tier=='full' else (50,50)
    tasks=[]
    for model in MODELS:
        for arm in ARMS[model]:
            for workload, ids, count in zip(('math','code'), (math_ids,code_ids), main if model=='9B' and arm in ('F','U','J') else nested):
                for item in ids[:count]:
                    # Identical item random stream across methods, independent of batch/resume.
                    seed = sorted(ids).index(item) + (10000 if workload=='code' else 0)
                    tasks.append(dict(model=model,arm=arm,workload=workload,id=item,seed=seed))
    return tasks


def profile_cells():
    return [dict(arm=a,batch=b,prompt=p,decode=256,repeats=5,warmups=1)
            for a in ('F','U','J') for b in (1,4) for p in (2048,8192)]


def error_policies(model, book):
    if model=='0.8B':
        return ['FP32-reference','U','J'] if book<2 else []
    return ['FP32-reference','J','4:16','6:8','6:16','6:32','8:16'] + (['6:1'] if book<2 else [])


def required_records(state):
    """Derive durable panel inventory from the one resolved plan, without a model."""
    if not state.get('freeze') or state.get('tier') not in ('full','half'):return []
    resolved=state['resolved'];batch=resolved['batch_size'];groups={}
    for task in resolved['quality_tasks']:
        group=(task['model'],task['arm'],task['workload']);groups[group]=groups.get(group,0)+1
    keys=[]
    for (model,arm,workload),n in groups.items():
        for i in range((n+batch-1)//batch):
            for stage in ('quality','grades'):keys.append(f'{stage}/{model}/{arm}/{workload}/batch-{i:04}')
    saved=state['scientific']['protocol']
    for model,books in [('9B',saved['error']['primary_books']),('0.8B',saved['error']['secondary_books'])]:
        keys.extend([f'geometry/{model}',f'startup/{model}',f'calibration/{model}/summary'])
        keys.extend(f'error/{model}/book-{i}/summary' for i in range(books))
    panel=state['scientific']['protocol'].get('theory_grid')
    if panel:
        keys.extend(f'theory-grid/{panel["model"]}/book-{i}/summary' for i in range(panel['books']))
    for cell in profile_cells():
        name=f'{cell["arm"]}/b{cell["batch"]}-p{cell["prompt"]}'
        keys.extend(f'profile/{name}/'+('warmup' if i==0 else f'repeat-{i}') for i in range(6))
        keys.append(f'profile-diagnostic/{name}')
    return keys
