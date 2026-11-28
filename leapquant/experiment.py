"""Shared single-stream teacher-forcing experiment utilities."""
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
import torch
import transformers
from .core import LeapConfig
from .qwen import LeapQuantAdapter


def tiny_model():
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    config = Qwen3_5TextConfig(vocab_size=97, hidden_size=32, intermediate_size=48,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=['linear_attention', 'linear_attention', 'full_attention'],
        rope_parameters={'rope_type':'default', 'rope_theta':10000., 'partial_rotary_factor':1., 'mrope_section':[2, 1, 1]})
    config._attn_implementation = 'eager'
    return Qwen3_5ForCausalLM(config).eval()


def add_arguments(parser):
    parser.add_argument('--model', default='Qwen/Qwen3.5-0.8B-Base')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--text', help='Explicit mechanics input; overrides benchmark data')
    parser.add_argument('--benchmark', choices=['tinyMMLU','tinyGSM8k'],default='tinyMMLU')
    parser.add_argument('--dataset-root',help='Prepared parquet directory from prepare_leapquant_benchmarks.py')
    parser.add_argument('--examples',type=int,default=8)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--tokens-file', help='JSON array of token IDs; avoids tokenizer differences')
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--data-seed', type=int, default=1, help='Tiny-model input RNG only; model seed stays fixed')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--tiny', action='store_true', help='Random tiny hybrid model; mechanics only, not quality evidence')
    parser.add_argument('--bits', type=int, choices=[4,6,8], default=4)
    parser.add_argument('--window', type=int, default=16)
    parser.add_argument('--dynamic-window', action='store_true', help='Use OFFLINE profile windows, fixed per layer')
    parser.add_argument('--mixed-precision', action='store_true', help='Use OFFLINE profile bits, fixed per layer')
    parser.add_argument('--layer-policy', help='Offline calibration profile JSON')
    parser.add_argument('--online-window', action='store_true', help='Separate experiment: change windows during decode')
    parser.add_argument('--online-precision', action='store_true', help='Separate experiment: change bits during decode')
    parser.add_argument('--min-window', type=int, default=4)
    parser.add_argument('--max-window', type=int, default=64)
    parser.add_argument('--target-relative-mse', type=float, default=1e-3)
    parser.add_argument('--min-signal-to-noise', type=float, default=10.)
    parser.add_argument('--compensators', type=int, default=4)
    parser.add_argument('--output', default='output/leapquant/result.json')


def load(args,role="evaluation"):
    if (args.dynamic_window or args.mixed_precision) and not args.layer_policy:
        raise ValueError('--dynamic-window/--mixed-precision require --layer-policy; run scripts/calibrate_leapquant.py first')
    if args.layer_policy and (args.online_window or args.online_precision):
        raise ValueError('Offline layer policies and online switches are separate experiments')
    if args.text and args.tokens_file:
        raise ValueError('Choose --text OR --tokens-file')
    args.corpus=None
    args.cases=None
    if args.max_tokens < 2 or args.threads < 1:
        raise ValueError('max-tokens >= 2 and threads >= 1 required')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.tiny:
        model = tiny_model().to(args.device)
        args.resolved_revision = f'seed:{args.seed}'
        generator = torch.Generator().manual_seed(args.data_seed)
        ids = torch.randint(0, model.config.vocab_size, (1,args.max_tokens), generator=generator).to(args.device)
        if args.tokens_file:
            raise ValueError('--tokens-file cannot be combined with --tiny')
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils.hub import cached_file, extract_commit_hash
        configuration_path = cached_file(args.model, 'config.json', revision=args.revision)
        args.resolved_revision = extract_commit_hash(configuration_path,None)
        checkpoint_revision = args.resolved_revision or args.revision
        if args.resolved_revision is None:
            # Local weights have no Hub revision. Explicitly weaker provenance.
            args.resolved_revision = 'local-config-sha256:' + hashlib.sha256(Path(configuration_path).read_bytes()).hexdigest()
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=checkpoint_revision,
                    dtype=torch.float32, attn_implementation='eager').to(args.device).eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=checkpoint_revision)
        args.tokenizer=tokenizer
        if args.tokens_file:
            values = json.loads(Path(args.tokens_file).read_text())
            vocabulary = model.config.get_text_config().vocab_size
            if not isinstance(values,list) or not all(type(x) is int and 0 <= x < vocabulary for x in values):
                raise ValueError('tokens-file must contain a JSON array of integer IDs within vocabulary')
            ids = torch.tensor([values[:args.max_tokens]], dtype=torch.long, device=args.device)
        elif args.text is not None:
            ids = tokenizer(args.text, return_tensors='pt').input_ids[:, :args.max_tokens].to(args.device)
        else:
            from .benchmarks import load_rows,encode_cases
            examples,args.corpus=load_rows(args.benchmark,role,args.dataset_root,args.examples,args.offset)
            args.cases=encode_cases(examples,tokenizer,args.max_tokens,args.device,role)
            ready=[c for c in args.cases if c['provenance']['status']=='ready']
            ids=(ready[0] if ready else args.cases[0])['ids']
    if ids.shape[1] < 2:
        raise ValueError('Need at least two tokens')
    return model, ids


def config_from(args, **overrides):
    fields = LeapConfig.__dataclass_fields__
    values = {name:getattr(args,name) for name in fields if hasattr(args,name)}
    values.update(overrides)
    return LeapConfig(**values)


def metadata(args, model, ids):
    return dict(model=args.model if not args.tiny else 'random-tiny-qwen3.5',
                model_revision=getattr(args,'resolved_revision',None), requested_revision=args.revision,
                tokens=ids.shape[1], tokens_scope=('first_ready_example' if any(c['provenance']['status']=='ready' for c in args.cases) else 'first_selected_example_all_skipped') if getattr(args,'cases',None) else 'single_sequence',
                corpus_selected_examples=len(args.cases) if getattr(args,'cases',None) else None,
                corpus_ready_examples=sum(c['provenance']['status']=='ready' for c in args.cases) if getattr(args,'cases',None) else None,
                corpus_total_actual_input_tokens_scope='encoded selected prompts including skipped; not a forwarded-token count' if getattr(args,'cases',None) else None,
                corpus_total_actual_input_tokens=sum(c['ids'].shape[1] for c in args.cases) if getattr(args,'cases',None) else None,
                token_ids_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                seed=args.seed, data_seed=args.data_seed, torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version(), device=args.device, dtype='float32', threads=args.threads,
                scope='numerical reference, int8 containers for 4/6/8-bit codes, no speedup claim')


@torch.inference_mode()
def run(model, ids, config=None, capture=False):
    cache, logits = None, []
    start = time.perf_counter()
    if config is None:
        for t in range(ids.shape[1]):
            result = model(input_ids=ids[:,t:t+1], cache=cache, use_cache=True)
            cache = result.past_key_values
            logits.append(result.logits[0,-1].float().cpu())
        return torch.stack(logits), {}, {}, time.perf_counter()-start
    with LeapQuantAdapter(model, config, capture=capture) as adapter:
        for t in range(ids.shape[1]):
            result = model(input_ids=ids[:,t:t+1], cache=cache, use_cache=True)
            cache = result.past_key_values
            logits.append(result.logits[0,-1].float().cpu())
        info = {str(i):dict(effective_config=asdict(s.config), events=s.events, pending_updates=len(s.updates), **s.storage())
                for i,s in adapter.states.items()}
        return torch.stack(logits), info, adapter.traces, time.perf_counter()-start


def logits_metrics(logits, baseline, ids):
    ref_log = baseline.log_softmax(-1)
    test_log = logits.log_softmax(-1)
    kl = (ref_log.exp() * (ref_log-test_log)).sum(-1)
    target = ids[0,1:].cpu()
    nll = -test_log[:-1].gather(-1,target[:,None]).squeeze(-1)
    return dict(mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                top1_agreement=float((logits.argmax(-1)==baseline.argmax(-1)).float().mean()),
                teacher_forced_nll=float(nll.mean()), kl_per_token=kl.tolist())


def save(path, result):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
