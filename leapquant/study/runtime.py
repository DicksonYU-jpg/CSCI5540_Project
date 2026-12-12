"""Native F inference and custom compressed GDN; local checkpoint loading only."""
from contextlib import contextmanager
import gc
import importlib.metadata
from pathlib import Path
import time
import torch
from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import StateAdapter, _Window, tensor_bytes
from .config import SAMPLING, RANK
from .replay import Capture, scratch_bytes,reset_incomplete_capture
from .store import read


def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize(device)


def signature(model):
    from leapquant.policy import model_signature
    return model_signature(model)


def validate_assignment(geometry,name):
    required={'0.8B':(24,18,6,16),'9B':(32,24,8,32)}
    if name not in required:raise ValueError('Unknown assigned model')
    total,linear,full,heads=required[name]
    types=geometry.get('layer_types',[]);layers=geometry.get('linear_layers',{})
    if (len(types)!=total or types.count('linear_attention')!=linear or types.count('full_attention')!=full
            or len(layers)!=linear or set(layers)!={str(i) for i,k in enumerate(types) if k=='linear_attention'}
            or any((layer.get('num_value_heads'),layer.get('key_dim'),layer.get('value_dim'))!=(heads,128,128) for layer in layers.values())):
        raise ValueError(f'{name}: local checkpoint geometry does not match assigned production model')
    return geometry


def config_geometry(config):
    text=config.get_text_config()
    return dict(layer_types=list(text.layer_types),linear_layers={str(i):dict(num_value_heads=text.linear_num_value_heads,
        key_dim=text.linear_key_head_dim,value_dim=text.linear_value_head_dim) for i,k in enumerate(text.layer_types) if k=='linear_attention'})


def eos_and_pad(model,tokenizer):
    config=model.generation_config
    eos=config.eos_token_id
    if type(eos) is int:eos=[eos]
    if not isinstance(eos,(list,tuple)) or not eos or any(type(i) is not int or i<0 for i in eos):
        raise ValueError('Require real generation-config EOS IDs')
    pad=config.pad_token_id
    if pad is None:pad=tokenizer.pad_token_id
    if pad is None:pad=eos[0]
    if type(pad) is not int or pad<0:raise ValueError('Invalid padding ID')
    return list(eos),pad


def sample_row(logits,seen,generator):
    scores=logits.float().clone()/SAMPLING['temperature']
    if seen:scores[list(seen)]-=SAMPLING['presence_penalty']
    k=min(SAMPLING['top_k'],scores.numel())
    sorted_scores,sorted_ids=scores.sort(descending=True,stable=True)
    sorted_scores[k:]=-float('inf')
    probabilities=sorted_scores.softmax(-1)
    # Retain the first token crossing top_p, as in Transformers TopPLogitsWarper.
    remove=probabilities.cumsum(-1)-probabilities>=SAMPLING['top_p']
    sorted_scores[remove]=-float('inf')
    selected=torch.multinomial(sorted_scores.softmax(-1),1,generator=generator)
    return int(sorted_ids[selected].item())


class NativeObservation:
    def __init__(self, model):
        self.model = model
        self.originals = []
        self.windows = {}
        self.layers = {}
        self.cache = None
        self.hook = None
        self.decode_steps = 0

    def __enter__(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
        if self.hook is not None:
            raise RuntimeError('Observer is already entered')
        self.originals = [(m, m.recurrent_gated_delta_rule) for m in self.model.modules()
                          if isinstance(m, Qwen3_5GatedDeltaNet)]
        expected = {i for i, kind in enumerate(self.model.config.get_text_config().layer_types)
                    if kind == 'linear_attention'}
        if not expected or {m.layer_idx for m, _ in self.originals} != expected:
            raise ValueError('Native linear layer discovery differs from configuration')
        self.hook = self.model.register_forward_pre_hook(self._observe, with_kwargs=True)
        return self

    def _observe(self, model, args, kwargs):
        if self.cache is None or kwargs.get('past_key_values') is not self.cache:
            return
        ids = kwargs.get('input_ids', args[0] if args else None)
        embeds = kwargs.get('inputs_embeds')
        length = ids.shape[-1] if ids is not None else embeds.shape[-2] if embeds is not None else None
        if length == 1 and self.layers and all(
                layer.is_recurrent_states_initialized for layer in self.layers.values()):
            self.decode_steps += 1

    def make_cache(self):
        from transformers.cache_utils import DynamicCache
        if self.hook is None or self.cache is not None:
            raise RuntimeError('Use an entered observer and a fresh cache per batch')
        self.cache = DynamicCache(config=self.model.config.get_text_config())
        self.layers = {m.layer_idx: self.cache.layers[m.layer_idx] for m, _ in self.originals}
        return self.cache

    def stats(self):
        states = [layer.recurrent_states for layer in self.layers.values()]
        if not states or any(s is None for s in states):
            raise RuntimeError('Missing native recurrent state')
        dtypes = {str(s.dtype).split('.')[-1] for s in states}
        if len(dtypes) != 1:
            raise RuntimeError('Mixed native recurrent state dtypes')
        dtype = next(iter(dtypes))
        actual = sum(tensor_bytes(s) for s in states)
        return dict(mode='native', semantics='Unmodified native Qwen inference and DynamicCache',
                    linear_layers=len(states), recurrent_state_dtype=dtype, code_bits=None,
                    state_quantized=False, quantization_boundaries=0, decode_steps=self.decode_steps,
                    batch_size=states[0].shape[0], recurrent_state_bytes=actual,
                    logical_packed_state_bytes=actual, window=None, compensators=None,
                    format=dtype, effective_layers=None, correction_buffer_bytes=0)

    def __exit__(self, *args):
        if self.hook is not None:
            self.hook.remove()
        # Diagnostic timing may temporarily replace these callables.
        for module, original in self.originals:
            if module.recurrent_gated_delta_rule is not original:
                module.recurrent_gated_delta_rule = original
        self.hook = None
        self.originals.clear()
        self.layers.clear()
        self.cache = None
        self.decode_steps = 0


class Runtime:
    def __init__(self,model,tokenizer,device):
        self.model=model;self.tokenizer=tokenizer;self.device=torch.device(device)
        self.signature=signature(model);self.eos,self.pad=eos_and_pad(model,tokenizer)
        if any(token>=self.signature['vocab_size'] for token in self.eos+[self.pad]):
            raise ValueError('Generation-config EOS/pad IDs exceed model vocabulary')

    @classmethod
    def load(cls,config,name):
        if importlib.metadata.version('transformers')!='5.6.2':raise RuntimeError('Native adapter requires Transformers5.6.2')
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration
        spec=config.models[name]
        if not str(config.device).startswith('cuda') or not torch.cuda.is_available():
            raise ValueError('Production run requires an assigned compatible CUDA device; use smoke for CPU mechanics')
        if not spec.path or not Path(spec.path).is_dir() or not spec.revision:
            raise ValueError(f'{name}: provision local checkpoint/tokenizer and resolved revision')
        checkpoint_config=AutoConfig.from_pretrained(spec.path,local_files_only=True,trust_remote_code=False,token=False)
        validate_assignment(config_geometry(checkpoint_config),name)
        tokenizer=AutoTokenizer.from_pretrained(spec.path,local_files_only=True,trust_remote_code=False,token=False)
        model=Qwen3_5ForConditionalGeneration.from_pretrained(spec.path,local_files_only=True,trust_remote_code=False,
                    token=False,dtype=torch.bfloat16,attn_implementation='sdpa').to(config.device).eval()
        if model.get_input_embeddings().weight.dtype!=torch.bfloat16:raise ValueError('Production weights must be BF16')
        resolved=getattr(model.config,'_commit_hash',None)
        if resolved and resolved!=spec.revision:raise ValueError('Checkpoint resolved revision differs from configuration')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        runtime=cls(model,tokenizer,config.device)
        validate_assignment(runtime.signature,name)
        runtime.checkpoint=dict(identifier=spec.identifier,revision=spec.revision,
            revision_attestation='checkpoint-metadata' if resolved else 'operator-declared',
            post_training='operator-provisioned; identity alone does not attest weights')
        if getattr(config, 'bch', None) is not None:
            from .bch_calibration import input_identity, validate_artifact, vectors_for
            from .config import BCH_ARMS
            from .store import read
            identity = input_identity(config, read(config.inputs), runtime.signature)
            artifact = torch.load(config.bch['artifact'], map_location='cpu', weights_only=True)
            validate_artifact(artifact, identity)
            runtime.bch_vectors = {arm: vectors_for(artifact, arm) for arm in BCH_ARMS}
            runtime.bch_settings = config.bch
            del artifact  # E/Q/rho/M never enter generation GPU storage.
        return runtime

    def facts(self):
        details=dict(type=self.device.type)
        if self.device.type=='cuda':
            props=torch.cuda.get_device_properties(self.device)
            details.update(name=props.name,total_memory=props.total_memory,capability=list(torch.cuda.get_device_capability(self.device)),cuda=torch.version.cuda)
        return dict(signature=self.signature,eos_ids=self.eos,pad_id=self.pad,checkpoint=getattr(self,'checkpoint',None),
            weight_dtype=str(self.model.get_input_embeddings().weight.dtype),device=details,
            versions={p:importlib.metadata.version(p) for p in ('torch','transformers','math-verify','evalplus')})

    @torch.inference_mode()
    def startup_check(self,native_only=False):
        """Fixed inputs test native/F parity and two U flushes; no task answers."""
        from transformers.cache_utils import DynamicCache
        dtype=self.model.get_input_embeddings().weight.dtype
        if dtype not in (torch.float32,torch.bfloat16):raise ValueError('Unsupported startup weight dtype')
        atol,rtol=(1e-5,1e-5) if dtype==torch.float32 else (.05,.01)
        ids=(torch.arange(72,device=self.device)%self.signature['vocab_size'])[None]
        def pass_logits(cache):
            rows=[self.model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True,logits_to_keep=1).logits[:,-1].float().cpu()]
            for t in range(40):
                rows.append(self.model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True,logits_to_keep=1).logits[:,-1].float().cpu())
            return torch.cat(rows)
        reference_cache=DynamicCache(config=self.model.config.get_text_config())
        native=pass_logits(reference_cache)
        reference_states=[layer.recurrent_states for layer in reference_cache.layers if hasattr(layer,'recurrent_states')]
        reference_dtype={str(s.dtype).split('.')[-1] for s in reference_states}
        reference_bytes=sum(tensor_bytes(s) for s in reference_states)
        with self.adapter() as adapter:
            actual=pass_logits(adapter.make_cache());fstats=adapter.stats()
            if (fstats['decode_steps']!=40 or {fstats['recurrent_state_dtype']}!=reference_dtype
                    or fstats['linear_layers']!=len(reference_states) or fstats['recurrent_state_bytes']!=reference_bytes):
                raise ValueError('F startup recurrence mechanics failed')
        if native.shape!=actual.shape or not bool(torch.isfinite(native).all() and torch.isfinite(actual).all()):
            raise ValueError('Nonfinite or mismatched native/F startup logits')
        difference=(actual-native).abs();max_abs=float(difference.max())
        max_rel=float((difference/native.abs().clamp_min(1e-8)).max())
        if not torch.allclose(actual,native,atol=atol,rtol=rtol):
            raise ValueError(f'Native/F parity failed: max_abs={max_abs}, max_rel={max_rel}, atol={atol}, rtol={rtol}')
        if native_only:
            sync(self.device)
            return dict(status='passed',scope='Native/F interface/parity mechanics only; no task-quality evidence',
                prefill=32,cached_steps=40,weight_dtype=str(dtype),atol=atol,rtol=rtol,
                max_absolute_error=max_abs,max_relative_error=max_rel,F=fstats)
        policy={idx:dict(bits=6,window=16) for idx in self.signature['linear_layers']}
        with self.adapter(policy) as adapter:
            cache=adapter.make_cache()
            self.model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True,logits_to_keep=1)
            for t in range(41):
                stats=adapter.stats()
                if (stats['decode_steps']!=t or stats['quantization_boundaries']!=(1+t//16)*len(policy)
                        or stats['recurrent_state_dtype']!='int8' or not stats['state_quantized']
                        or any(layer.recurrent_states is not None for layer in adapter.layers.values())):
                    raise ValueError('U startup count/storage/no-dense-shadow failed')
                for window in adapter.windows.values():
                    if (window.pending!=t%16 or window.boundaries!=1+t//16 or window.rank!=6
                            or window.boundary.codes.dtype!=torch.int8 or window.boundary.scale.dtype!=torch.float32
                            or any(part.dtype!=torch.float32 for part in window.buffer)):
                        raise ValueError('U startup window/flush/buffer mechanics failed')
                if t<40:
                    output=self.model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True,logits_to_keep=1).logits
                    if not bool(torch.isfinite(output).all()):raise ValueError('Nonfinite U startup output')
            ustats=adapter.stats();memory=self.memory(cache,adapter)
            if sum(memory[k] for k in ('int8_containers','scales','smoothing','compensators','fp32_update_buffers'))!=memory['recurrent_actual_bytes']:
                raise ValueError('U startup storage accounting failed')
        sync(self.device)
        return dict(status='passed',scope='Interface/parity mechanics only; no task-quality evidence',prefill=32,cached_steps=40,
            weight_dtype=str(dtype),atol=atol,rtol=rtol,max_absolute_error=max_abs,max_relative_error=max_rel,
            F=fstats,U=ustats,U_memory=memory)

    def tokens(self,text):
        ids=self.tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=True,
                        add_generation_prompt=True,enable_thinking=True,return_dict=False)
        if not isinstance(ids,list) or not ids:raise ValueError('Thinking chat template must produce token IDs')
        return ids

    @contextmanager
    def adapter(self,policy=None,capture=None):
        if capture is not None:
            raise ValueError('Capture requires the explicit internal FP32 reference path')
        if isinstance(policy, dict) and 'bch_arm' in policy:
            from leapquant.bch import BCHAdapter
            arm = policy['bch_arm']
            if (not hasattr(self, 'bch_vectors') or arm not in self.bch_vectors
                    or policy != dict(bch_arm=arm, **self.bch_settings)):
                raise ValueError('BCH generation requires validated calibration identity')
            observer = BCHAdapter(self.model, arm, self.bch_vectors[arm])
        else:
            observer=NativeObservation(self.model) if policy is None else StateAdapter(
                self.model,'leap6',policies=policy,rank=RANK)
        with observer as adapter:
            yield adapter

    def _forward(self,ids,mask,cache,position):
        return self.model(input_ids=ids,attention_mask=mask,past_key_values=cache,use_cache=True,
                          position_ids=position,logits_to_keep=1).logits[:,-1]

    @torch.inference_mode()
    def generate(self,items,policy,*,max_tokens=8192,cutoff=float('inf'),clock=time.time,sampling_settings=None):
        # Explicit metadata only: the sampler and all numerical settings stay fixed.
        effective_sampling = dict(SAMPLING) if sampling_settings is None else dict(sampling_settings)
        if sampling_settings is not None and effective_sampling != dict(SAMPLING, max_new_tokens=max_tokens):
            raise ValueError('Explicit sampling settings must match actual cap and fixed sampler')
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError('max_tokens must be a positive integer')
        if not items or any(not i['prompt_ids'] for i in items):raise ValueError('Nonempty prompts required')
        width=max(len(i['prompt_ids']) for i in items);batch=len(items)
        maxpos=self.model.config.get_text_config().max_position_embeddings
        if width+max_tokens>maxpos:raise ValueError('Prompt plus unchanged generation cap exceeds context')
        ids=torch.full((batch,width),self.pad,dtype=torch.long,device=self.device)
        mask=torch.zeros_like(ids)
        for row,item in enumerate(items):
            ids[row,-len(item['prompt_ids']):]=torch.tensor(item['prompt_ids'],device=self.device)
            mask[row,-len(item['prompt_ids']):]=1
        position=(mask.cumsum(-1)-1).clamp_min(0)
        generators=[torch.Generator(device=self.device).manual_seed(item['seed']) for item in items]
        seen=[set() for _ in items];outputs=[[] for _ in items];finished=[False]*batch;reasons=['length']*batch
        aborted=False;forwards=0
        if self.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.device)
        sync(self.device);started=time.monotonic()
        with self.adapter(policy) as adapter:
            cache=adapter.make_cache()
            logits=self._forward(ids,mask,cache,position)
            sync(self.device);prefill_seconds=time.monotonic()-started;decode_started=time.monotonic()
            for step in range(max_tokens):
                if clock()>=cutoff:
                    aborted=True
                    for i in range(batch):
                        if not finished[i]:reasons[i]='budget'
                    break
                next_ids=[]
                for row in range(batch):
                    if finished[row]:next_ids.append(self.pad);continue
                    token=sample_row(logits[row],seen[row],generators[row]);next_ids.append(token)
                    outputs[row].append(token);seen[row].add(token)
                    if token in self.eos:finished[row]=True;reasons[row]='eos'
                if all(finished) or step+1==max_tokens:break
                # Finished rows stay in the physical batch, feed pad with a zero KV mask,
                # consume no RNG and contribute no further scored output tokens.
                active=torch.tensor([not f for f in finished],device=self.device,dtype=mask.dtype)[:,None]
                mask=torch.cat((mask,active),dim=-1)
                position=position[:,-1:]+active
                decode_ids=[self.pad if finished[i] else token for i,token in enumerate(next_ids)]
                logits=self._forward(torch.tensor(decode_ids,device=self.device)[:,None],mask,cache,position)
                forwards+=1
            sync(self.device);decode_seconds=time.monotonic()-decode_started
            stats=adapter.stats();memory=self.memory(cache,adapter)
        rows=[]
        for item,out,reason in zip(items,outputs,reasons):
            text_ids=out[:-1] if reason=='eos' else out
            rows.append(dict(item,output_ids=out,text=self.tokenizer.decode(text_ids,skip_special_tokens=False),
                             finish_reason=reason,truncated=reason=='length',generation_status='budget' if reason=='budget' else 'ok'))
        return dict(rows=rows,prefill_seconds=prefill_seconds,decode_seconds=decode_seconds,
            generation_seconds=prefill_seconds+decode_seconds,padded_prompt_tokens=batch*width,
            actual_cached_decode_forwards=forwards,padded_decode_token_work=batch*forwards,
            generated_tokens=sum(map(len,outputs)),aborted=aborted,state=stats,memory=memory,
            sampling=effective_sampling,eos_ids=self.eos,pad_id=self.pad,
            padding='left prompt padding; finished rows feed pad, mask0, no RNG; physical batch retained')

    def memory(self,cache,adapter):
        state=adapter.stats();weights=sum(p.numel()*p.element_size() for p in self.model.parameters())
        conv=sum(tensor_bytes(getattr(l,'conv_states',None)) for l in cache.layers)
        kv=sum(tensor_bytes(getattr(l,a,None)) for l in cache.layers for a in ('keys','values'))
        parts=dict(int8_containers=0,scales=0,smoothing=0,compensators=0,fp32_update_buffers=0)
        from leapquant.bch import BCHAdapter
        if isinstance(adapter, BCHAdapter):
            components = [w.components() for w in adapter.windows.values()]
            parts = {k: sum(p[k] for p in components) for k in components[0]}
            return dict(**parts, recurrent_actual_bytes=state['recurrent_state_bytes'],
                hypothetical_packed_bytes=state['logical_packed_state_bytes'],
                transient_dequant_workspace_bytes=state['dequant_workspace_bytes'],
                weights_bytes=weights, convolution_bytes=conv, full_attention_kv_bytes=kv,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if self.device.type=='cuda' else None)
        for window in adapter.windows.values():
            c=window.boundary
            parts['int8_containers']+=tensor_bytes(c.codes);parts['scales']+=tensor_bytes(c.scale)
            parts['smoothing']+=tensor_bytes(c.smoothing);parts['compensators']+=tensor_bytes(c.left)+tensor_bytes(c.right)
            parts['fp32_update_buffers']+=sum(tensor_bytes(t) for t in window.buffer)
        return dict(**parts,recurrent_actual_bytes=state['recurrent_state_bytes'],hypothetical_packed_bytes=state['logical_packed_state_bytes'],
            weights_bytes=weights,convolution_bytes=conv,full_attention_kv_bytes=kv,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if self.device.type=='cuda' else None)

    @torch.inference_mode()
    def capture(self,stream,path,*,steps,chunk=64,cutoff=float('inf')):
        import shutil
        if len(stream['tokens'])<32+steps:raise ValueError('Recurrence stream has insufficient tokens')
        needed=scratch_bytes(self.signature,steps)
        Path(path).mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(path).free < needed*1.2:raise ValueError(f'Trace scratch needs at least{needed*1.2:.0f} bytes')
        identity={k:v for k,v in stream.items() if k!='tokens'};tokens=stream['tokens'][:32+steps]
        marker=Path(path)/'manifest.json'
        if marker.exists():
            manifest=read(marker)
            if manifest.get('identity')!=identity or manifest.get('signature')!=self.signature or manifest.get('tokens')!=tokens:
                raise ValueError('Capture source/geometry changed on resume')
            if manifest.get('complete'):
                if manifest.get('traces_deleted'):raise ValueError('Completed capture was already released after summary')
                return dict(path=str(path),scratch_estimate_bytes=needed,steps=steps,source=stream['id'])
            reset_incomplete_capture(path,identity,self.signature,tokens)
        capture=Capture(path,self.signature,identity,tokens,chunk)
        ids=torch.tensor(stream['tokens'][:32+steps],device=self.device)[None]
        # Frozen-input diagnostics deliberately retain the prior FP32 mathematics.
        with StateAdapter(self.model,'fp32',capture=capture) as adapter:
            cache=adapter.make_cache()
            self.model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True,logits_to_keep=1)
            for t in range(steps):
                if time.time()>=cutoff:raise TimeoutError('Capture token-boundary cutoff')
                self.model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True,logits_to_keep=1)
        sync(self.device)
        capture.finish(steps)
        return dict(path=str(path),scratch_estimate_bytes=needed,steps=steps,source=stream['id'])

    @torch.inference_mode()
    def fixed_work(self,source,policy,cell,*,instrument=False,cutoff=float('inf')):
        batch,prompt,decode=cell['batch'],cell['prompt'],cell['decode']
        source_id=source.get('id') if isinstance(source,dict) else None
        if isinstance(source,dict):source=source['tokens']
        if len(source)<prompt+decode:raise ValueError('Fixed-work source is too short')
        ids=torch.tensor(source[:prompt+decode],device=self.device)[None].expand(batch,-1)
        if self.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.device)
        hooks=[];events=[];active={};window_originals={};phase=['prefill']
        if instrument:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet,Qwen3_5Attention
            def before(label):
                def hook(m,args):sync(self.device);active[id(m)]=time.perf_counter()
                return hook
            def after(label):
                def hook(m,args,out):
                    sync(self.device);events.append((label,time.perf_counter()-active.pop(id(m))))
                return hook
            for m in self.model.modules():
                label='linear_attention' if isinstance(m,Qwen3_5GatedDeltaNet) else 'full_attention' if isinstance(m,Qwen3_5Attention) else None
                if label:hooks.extend((m.register_forward_pre_hook(before(label)),m.register_forward_hook(after(label))))
            # Separate diagnostic only: synchronized nested scopes are reported as
            # inclusive scopes, with a clearly labeled exclusive update estimate.
            for method,label in (('materialize','state_reconstruction'),('start','compression')):
                original=getattr(_Window,method);window_originals[method]=original
                def timed(window,*args,original=original,label=label,**kwargs):
                    sync(self.device);start=time.perf_counter()
                    result=original(window,*args,**kwargs)
                    sync(self.device);events.append((label+'_'+phase[0],time.perf_counter()-start))
                    return result
                setattr(_Window,method,timed)
        try:
            with self.adapter(policy) as adapter:
                if instrument:
                    for module,_ in adapter.originals:
                        original=module.recurrent_gated_delta_rule
                        def timed_kernel(*args,original=original,**kwargs):
                            sync(self.device);start=time.perf_counter();result=original(*args,**kwargs)
                            sync(self.device);events.append(('cached_state_kernel',time.perf_counter()-start))
                            return result
                        module.recurrent_gated_delta_rule=timed_kernel
                cache=adapter.make_cache();sync(self.device);start=time.perf_counter()
                self.model(input_ids=ids[:,:prompt],past_key_values=cache,use_cache=True,logits_to_keep=1)
                sync(self.device);prefill=time.perf_counter()-start;phase[0]='decode';start=time.perf_counter()
                for t in range(decode):
                    if time.time()>=cutoff:raise TimeoutError('Fixed-work token-boundary cutoff')
                    self.model(input_ids=ids[:,prompt+t:prompt+t+1],past_key_values=cache,use_cache=True,logits_to_keep=1)
                sync(self.device);elapsed=time.perf_counter()-start
                result=dict(cell,measured_cached_forwards=decode,prefill_seconds=prefill,decode_seconds=elapsed,
                            state=adapter.stats(),memory=self.memory(cache,adapter),instrumented=instrument,
                            source_id=source_id,source_token_offsets=[0,prompt+decode])
        finally:
            for hook in hooks:hook.remove()
            for method,original in window_originals.items():setattr(_Window,method,original)
        if instrument:
            names=('linear_attention','full_attention','cached_state_kernel','state_reconstruction_decode','compression_prefill','compression_decode')
            scopes={name:sum(s for n,s in events if n==name) for name in names}
            result['synchronized_scope_seconds']=scopes
            result['state_update_diagnostic_seconds']=max(0,scopes['cached_state_kernel']-scopes['state_reconstruction_decode']-scopes['compression_decode'])
            result['other_work_seconds']=max(0,prefill+elapsed-scopes['linear_attention']-scopes['full_attention'])
            result['scope']='Separate synchronized diagnostic pass; synchronization/hook overhead included. Inclusive parent/child scopes overlap. Exclusive update is a diagnostic estimate, not an exact decomposition of primary timings.'
        return result

    def close(self):
        errors=[]
        try:sync(self.device)
        except RuntimeError as error:errors.append(str(error)[:256])
        self.model=None;gc.collect()
        if self.device.type=='cuda':
            try:torch.cuda.empty_cache()
            except RuntimeError as error:errors.append(str(error)[:256])
        return errors
