"""CPU random-model interface acceptance. No checkpoint, network or generated code."""
import copy
import torch
import pytest
from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import StateAdapter,_Window
from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import compress,FORMAT
from leapquant.study.smoke import tiny_model,TinyTokenizer
from leapquant.study.runtime import Runtime,sample_row,eos_and_pad


@pytest.mark.parametrize('layers,grouped,batch',[(4,True,1),(4,False,4),(24,True,4),(32,True,1),(32,True,4)])
@torch.inference_mode()
def test_native_fp32_heterogeneous_cache_and_restore(layers,grouped,batch):
    torch.set_num_threads(1);model=tiny_model(layers,grouped)
    ids=(torch.arange(batch*82).reshape(batch,82)*7)%94+1
    from transformers.cache_utils import DynamicCache
    cache=DynamicCache(config=model.config.get_text_config())
    native=[model(input_ids=ids[:,:12],past_key_values=cache,use_cache=True).logits]
    for t in range(12,82):native.append(model(input_ids=ids[:,t:t+1],past_key_values=cache,use_cache=True).logits)
    captured={};originals={m.layer_idx:m.recurrent_gated_delta_rule for m in model.modules() if hasattr(m,'recurrent_gated_delta_rule')}
    with StateAdapter(model,'fp32') as adapter:
        assert len(adapter.originals)==layers//4*3
        adapter_cache=adapter.make_cache()
        actual=[model(input_ids=ids[:,:12],past_key_values=adapter_cache,use_cache=True).logits]
        for t in range(12,82):actual.append(model(input_ids=ids[:,t:t+1],past_key_values=adapter_cache,use_cache=True).logits)
        torch.testing.assert_close(torch.cat(actual,1),torch.cat(native,1),atol=3e-7,rtol=1e-5)
        for i,kind in enumerate(model.config.layer_types):
            if kind=='full_attention':
                torch.testing.assert_close(cache.layers[i].keys,adapter_cache.layers[i].keys,atol=1e-6,rtol=1e-5)
                torch.testing.assert_close(cache.layers[i].values,adapter_cache.layers[i].values,atol=1e-6,rtol=1e-5)
        assert adapter.stats()['decode_steps']==70
    indices=list(originals);policy={str(i):dict(bits=(4,6,8)[j%3],window=(8,16,32)[j%3]) for j,i in enumerate(indices)}
    def capture(idx,event,value):
        if event=='initial':captured[idx]=value.clone()
    with StateAdapter(model,'leap6',policies=policy,rank=6,capture=capture) as adapter:
        qcache=adapter.make_cache()
        model(input_ids=ids[:,:12],past_key_values=qcache,use_cache=True)
        assert all(w.rank==6 for w in adapter.windows.values())
        assert any(float((w.boundary.restore()-captured[i]).square().sum())>0 for i,w in adapter.windows.items())
        for t in range(12,82):
            output=model(input_ids=ids[:,t:t+1],past_key_values=qcache,use_cache=True)
            assert torch.isfinite(output.logits).all()
        stats=adapter.stats()
        assert stats['format']==FORMAT and stats['compensators']==6
        assert stats['code_bits'] is None and stats['window'] is None and stats['state_quantized']
        assert stats['quantization_boundaries']>=len(indices)*3
        assert all(qcache.layers[i].recurrent_states is None for i in indices)
        for i,kind in enumerate(model.config.layer_types):
            if kind=='full_attention':
                assert qcache.layers[i].keys.shape==cache.layers[i].keys.shape
                assert qcache.layers[i].keys.dtype==cache.layers[i].keys.dtype
        assert stats['recurrent_state_bytes']>=stats['logical_packed_state_bytes']
    for m in model.modules():
        if hasattr(m,'recurrent_gated_delta_rule'):assert m.recurrent_gated_delta_rule==originals[m.layer_idx]
    with pytest.raises(RuntimeError,match='injected'):
        with StateAdapter(model,'fp32'):
            raise RuntimeError('injected')
    for m in model.modules():
        if hasattr(m,'recurrent_gated_delta_rule'):assert m.recurrent_gated_delta_rule==originals[m.layer_idx]
    with pytest.raises(ValueError,match='exactly'):
        with StateAdapter(model,'leap6',policies={}):pass


def fixture(length=70):
    rng=torch.Generator().manual_seed(23)
    initial=torch.randn(1,2,9,10,generator=rng,dtype=torch.float64)
    rows=[]
    for t in range(length):
        k=torch.nn.functional.normalize(torch.randn(1,2,9,generator=rng,dtype=torch.float64),dim=-1)
        q=torch.randn(1,2,9,generator=rng,dtype=torch.float64)/3
        v=torch.randn(1,2,10,generator=rng,dtype=torch.float64)
        g=torch.tensor([[-.005-.001*(t%7),-.02-.002*(t%5)]],dtype=torch.float64)
        beta=torch.tensor([[.6,.8]],dtype=torch.float64)
        rows.append((q,k,v,g,beta))
    return initial,rows


@pytest.mark.parametrize('bits',[4,6,8])
@pytest.mark.parametrize('window',[1,8,16,32])
@torch.inference_mode()
def test_independent_fp64_dense_gdn_oracle_nonzero_initial(bits,window):
    class ObservedWindow(_Window):
        def start(self,state):
            self.compressor_input=state.clone()
            super().start(state)
    initial,rows=fixture();engine=ObservedWindow(bits,window,6);engine.start(initial.float())
    exact=initial.clone();approx=engine.boundary.restore().double();error=approx-exact
    assert float(error.square().sum())>0
    eye=torch.eye(9,dtype=torch.float64)[None,None]
    decay_only_failed=False;actual_bytes,logical_bytes,buffers=engine.bytes()
    assert actual_bytes>=logical_bytes and actual_bytes==engine.boundary.actual_bytes+buffers
    for t,(q,k,v,g,beta) in enumerate(rows,1):
        # Independent dense FP64 transition, explicitly matrix-valued.
        A=g.exp()[...,None,None]*(eye-beta[...,None,None]*k[...,None]*k[...,None,:])
        before=A@error
        naive=g.exp()[...,None,None]*error
        decay_only_failed|=float((naive-before).abs().max())>1e-8
        forcing=k[...,None]*(beta[...,None]*v)[...,None,:]
        exact=A@exact+forcing
        pre=A@approx+forcing
        output=engine.step(*(x.float() for x in (q,k,v,g,beta)))
        torch.testing.assert_close(output.double(),(q[...,None,:]@pre).squeeze(-2),atol=7e-6,rtol=1e-4)
        if t%window==0:
            # Quantization is discontinuous: verify the FP64 transition against the
            # ACTUAL FP32 boundary input, then exact callable identity on that tensor.
            torch.testing.assert_close(engine.compressor_input.double(),pre,atol=1e-6,rtol=1e-5)
            expected=compress(engine.compressor_input,bits,6).restore()
            torch.testing.assert_close(engine.materialize(),expected,atol=0,rtol=0)
        else:
            torch.testing.assert_close(engine.materialize().double(),pre,atol=1e-6,rtol=1e-5)
        after=engine.materialize().double()-exact
        eta=engine.materialize().double()-pre
        torch.testing.assert_close(after,before+eta,atol=2e-14,rtol=1e-7)
        if t%window==0:
            # Runtime outputs precede boundary compression, which affects saved state.
            assert float((eta).square().sum())>0
        error=after;approx=engine.materialize().double()
    assert decay_only_failed


@torch.inference_mode()
def test_per_row_rng_batch_padding_finished_eos_and_resume():
    runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu')
    items=[dict(id=str(i),seed=i,prompt_ids=list(range(1,5+i))) for i in range(4)]
    batch=runtime.generate(items,None,max_tokens=12)
    again=runtime.generate(items,None,max_tokens=12)
    assert [r['output_ids'] for r in batch['rows']]==[r['output_ids'] for r in again['rows']]
    for item,row in zip(items,batch['rows']):
        assert runtime.generate([item],None,max_tokens=12)['rows'][0]['output_ids']==row['output_ids']
    # Identical seeded per-row draws remain independent of other rows' RNG use.
    logits=torch.arange(97,dtype=torch.float32)/97
    for row in items:
        g=torch.Generator().manual_seed(row['seed']);h=torch.Generator().manual_seed(row['seed'])
        left=[sample_row(logits,set(),g) for _ in range(10)]
        for _ in range(50):torch.rand(3)
        assert left==[sample_row(logits,set(),h) for _ in range(10)]
    runtime.model.generation_config.eos_token_id=[1,2,3]
    assert eos_and_pad(runtime.model,runtime.tokenizer)==([1,2,3],0)
    # Force first-row early termination and prove no extra IDs/RNG for finished rows.
    import leapquant.study.runtime as module
    original=module.sample_row;calls=[]
    def forced(logits,seen,generator):
        calls.append(generator.initial_seed())
        return 95 if generator.initial_seed()==0 else 4
    forwarded=[];original_forward=runtime._forward
    def observe_forward(ids,mask,cache,position):
        if ids.shape[1]==1:forwarded.append((ids[:,0].tolist(),mask[:,-1].tolist()))
        return original_forward(ids,mask,cache,position)
    runtime._forward=observe_forward;module.sample_row=forced
    try:
        result=runtime.generate(items,None,max_tokens=5)
    finally:module.sample_row=original;runtime._forward=original_forward
    assert result['rows'][0]['output_ids']==[95]
    assert result['rows'][0]['finish_reason']=='eos' and calls.count(0)==1
    assert len(result['rows'][1]['output_ids'])==5
    assert all(ids[0]==0 and mask[0]==0 for ids,mask in forwarded)
    assert result['padded_decode_token_work']==16 and len(result['rows'])==4
    stopped=runtime.generate(items[:1],None,max_tokens=5,cutoff=0)
    assert stopped['aborted'] and stopped['rows'][0]['generation_status']=='budget'


@torch.inference_mode()
def test_diagnostic_scopes_and_fp32_prefill_shared_with_bf16_weights():
    model=tiny_model().to(torch.bfloat16)
    runtime=Runtime(model,TinyTokenizer(),'cpu')
    ids=torch.tensor([[1,2,3,4],[2,3,4,5]])
    policy={i:dict(bits=(4,6,8)[j],window=(8,16,32)[j]) for j,i in enumerate(runtime.signature['linear_layers'])}
    with StateAdapter(model,'fp32') as adapter:
        cache=adapter.make_cache();reference=model(input_ids=ids,past_key_values=cache,use_cache=True).logits
        kv={i:cache.layers[i].keys.clone() for i,k in enumerate(model.config.layer_types) if k=='full_attention'}
    with StateAdapter(model,'leap6',policies=policy,rank=6) as adapter:
        cache=adapter.make_cache();actual=model(input_ids=ids,past_key_values=cache,use_cache=True).logits
        torch.testing.assert_close(actual,reference,atol=0,rtol=0)
        for i,key in kv.items():torch.testing.assert_close(cache.layers[i].keys,key,atol=0,rtol=0)
        assert all(w.boundary.scale.dtype==torch.float32 for w in adapter.windows.values())
    original=_Window.materialize
    result=runtime.fixed_work(list(range(1,40)),policy,dict(batch=1,prompt=4,decode=34),instrument=True)
    assert _Window.materialize is original and result['measured_cached_forwards']==34
    scopes=result['synchronized_scope_seconds']
    assert scopes['state_reconstruction_decode']>0 and scopes['compression_decode']>0
    assert scopes['linear_attention']>0 and scopes['full_attention']>0
    assert result['state_update_diagnostic_seconds']>0
    parts=result['memory']
    assert sum(parts[k] for k in ('int8_containers','scales','smoothing','compensators','fp32_update_buffers'))==parts['recurrent_actual_bytes']


@pytest.mark.parametrize('bits',[4,6,8])
@torch.inference_mode()
def test_compressor_batching_and_exact_container_accounting(bits):
    generator=torch.Generator().manual_seed(318)
    state=torch.randn(4,3,9,10,generator=generator)
    compressed=compress(state,bits,6)
    separate=torch.cat([compress(row[None],bits,6).restore() for row in state])
    torch.testing.assert_close(compressed.restore(),separate,atol=2e-6,rtol=1e-5)
    elements=state.numel()
    metadata=4*4*3*(9+10+6*(9+10))
    assert compressed.actual_bytes==elements+metadata
    assert compressed.logical_bytes==(elements*bits+7)//8+metadata
    assert float((compressed.restore()-state).square().sum())>1e-8


@torch.inference_mode()
def test_exception_during_native_prefill_and_instrumentation_restores_every_hook():
    model=tiny_model();runtime=Runtime(model,TinyTokenizer(),'cpu')
    modules=[m for m in model.modules() if hasattr(m,'recurrent_gated_delta_rule')]
    originals=[m.recurrent_gated_delta_rule for m in modules]
    def fail(*args):raise RuntimeError('injected capture failure')
    with pytest.raises(RuntimeError,match='capture failure'):
        with StateAdapter(model,'fp32',capture=fail) as adapter:
            model(input_ids=torch.tensor([[1,2,3,4]]),past_key_values=adapter.make_cache(),use_cache=True)
    assert [m.recurrent_gated_delta_rule for m in modules]==originals
    before=(_Window.start,_Window.materialize)
    with pytest.raises(TimeoutError):
        runtime.fixed_work(list(range(1,30)),{i:dict(bits=6,window=8) for i in runtime.signature['linear_layers']},
                           dict(batch=1,prompt=4,decode=20),instrument=True,cutoff=0)
    assert (_Window.start,_Window.materialize)==before
    assert [m.recurrent_gated_delta_rule for m in modules]==originals
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize('wrapper',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('batch',[1,4])
@torch.inference_mode()
def test_runtime_f_exact_native_32_prefill_40_decode(wrapper,dtype,batch):
    from transformers.cache_utils import DynamicCache
    from test_study_corrections import tiny_wrapper
    from leapquant.study.runtime import NativeObservation
    torch.set_num_threads(1)
    model=(tiny_wrapper() if wrapper else tiny_model()).to(dtype)
    runtime=Runtime(model,TinyTokenizer(),'cpu')
    ids=(torch.arange(batch*72).reshape(batch,72)*7)%94+1
    modules=[m for m in model.modules() if hasattr(m,'recurrent_gated_delta_rule')]
    originals=[m.recurrent_gated_delta_rule for m in modules]
    def run(cache):
        result=[model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True).logits.clone()]
        for t in range(32,72):
            result.append(model(input_ids=ids[:,t:t+1],past_key_values=cache,use_cache=True).logits.clone())
        return torch.cat(result,1)
    native_cache=DynamicCache(config=model.config.get_text_config())
    expected=run(native_cache)
    with runtime.adapter() as adapter:
        assert isinstance(adapter,NativeObservation) and adapter.windows=={}
        cache=adapter.make_cache()
        methods=[layer.update_recurrent_state.__func__ for layer in cache.layers if hasattr(layer,'update_recurrent_state')]
        assert len(model._forward_pre_hooks)==1
        actual=run(cache)
        assert [m.recurrent_gated_delta_rule for m in modules]==originals
        assert methods==[layer.update_recurrent_state.__func__ for layer in cache.layers if hasattr(layer,'update_recurrent_state')]
        assert all('update_recurrent_state' not in layer.__dict__ for layer in cache.layers)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        for raw,observed in zip(native_cache.layers,cache.layers):
            for name in ('recurrent_states','conv_states','keys','values'):
                if hasattr(raw,name):
                    left,right=getattr(raw,name),getattr(observed,name)
                    assert left.dtype==right.dtype
                    torch.testing.assert_close(left,right,atol=0,rtol=0)
        stats=adapter.stats()
        assert stats['decode_steps']==40 and stats['mode']=='native'
        assert stats['recurrent_state_dtype']==str(dtype).split('.')[-1]
        expected_bytes=sum(layer.recurrent_states.numel()*layer.recurrent_states.element_size()
                           for layer in native_cache.layers if hasattr(layer,'recurrent_states'))
        assert stats['recurrent_state_bytes']==expected_bytes
        assert runtime.memory(cache,adapter)['recurrent_actual_bytes']==expected_bytes
    assert [m.recurrent_gated_delta_rule for m in modules]==originals
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize('batch',[1,4])
@torch.inference_mode()
def test_f_integrated_generate_fixed_work_and_cleanup(batch,monkeypatch):
    from transformers.cache_utils import DynamicCache
    from leapquant.study.runtime import NativeObservation
    model=tiny_model().to(torch.bfloat16);runtime=Runtime(model,TinyTokenizer(),'cpu')
    original_adapter=runtime.adapter;seen=[];expected_logits=[];actual_logits=[]
    # A direct-native context gives generate identical sampling, masks and positions.
    from contextlib import contextmanager
    @contextmanager
    def direct(policy=None):
        assert policy is None
        class Raw:
            windows={}
            def make_cache(self):
                self.cache=DynamicCache(config=model.config.get_text_config());return self.cache
            def stats(self):return {}
        yield Raw()
    items=[dict(id=str(i),seed=i,prompt_ids=[1,2,3,4+i]) for i in range(batch)]
    original_memory=runtime.memory
    monkeypatch.setattr(runtime,'adapter',direct)
    monkeypatch.setattr(runtime,'memory',lambda *args:{})
    expected=runtime.generate(items,None,max_tokens=12)
    monkeypatch.setattr(runtime,'adapter',original_adapter)
    monkeypatch.setattr(runtime,'memory',original_memory)
    original_make=NativeObservation.make_cache
    def observe(self):
        seen.append(self);return original_make(self)
    monkeypatch.setattr(NativeObservation,'make_cache',observe)
    actual=runtime.generate(items,None,max_tokens=12)
    assert [row['output_ids'] for row in actual['rows']]==[row['output_ids'] for row in expected['rows']]
    assert actual['state']['decode_steps']==actual['actual_cached_decode_forwards']
    assert actual['state']['recurrent_state_dtype']=='bfloat16'
    cell=dict(batch=batch,prompt=32,decode=40);source=[i%94+1 for i in range(72)]
    ids=torch.tensor(source)[None].expand(batch,-1)
    raw=DynamicCache(config=model.config.get_text_config())
    expected_logits.append(model(input_ids=ids[:,:32],past_key_values=raw,use_cache=True,logits_to_keep=1).logits.clone())
    for t in range(32,72):expected_logits.append(model(input_ids=ids[:,t:t+1],past_key_values=raw,use_cache=True,logits_to_keep=1).logits.clone())
    def collect(m,args,kwargs,out):actual_logits.append(out.logits.clone())
    hook=model.register_forward_hook(collect,with_kwargs=True)
    try:result=runtime.fixed_work(source,None,cell)
    finally:hook.remove()
    torch.testing.assert_close(torch.cat(actual_logits,1),torch.cat(expected_logits,1),atol=0,rtol=0)
    assert result['state']['decode_steps']==40
    assert result['memory']['recurrent_actual_bytes']==batch*3*2*8*8*2
    modules=[m for m in model.modules() if hasattr(m,'recurrent_gated_delta_rule')]
    originals=[m.recurrent_gated_delta_rule for m in modules]
    timed=runtime.fixed_work(source,None,cell,instrument=True)
    assert timed['synchronized_scope_seconds']['cached_state_kernel']>0
    for instrument in (False,True):
        with pytest.raises(TimeoutError):runtime.fixed_work(source,None,cell,instrument=instrument,cutoff=0)
    original_forward=runtime.model.forward
    def fail(*args,**kwargs):raise RuntimeError('native forward failure')
    monkeypatch.setattr(model,'forward',fail)
    with pytest.raises(RuntimeError,match='native forward failure'):
        runtime.fixed_work(source,None,cell,instrument=True)
    monkeypatch.setattr(model,'forward',original_forward)
    assert [m.recurrent_gated_delta_rule for m in modules]==originals
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert all(a.hook is None and a.cache is None and not a.originals for a in seen)


@torch.inference_mode()
def test_capture_explicit_fp32_reference_unchanged(tmp_path):
    from leapquant.study.replay import Trace,advance
    runtime=Runtime(tiny_model().to(torch.bfloat16),TinyTokenizer(),'cpu')
    with pytest.raises(ValueError,match='explicit internal FP32'):
        with runtime.adapter(capture=lambda *a:None):pass
    stream=dict(id='golden-fp32-reference',tokens=[i%94+1 for i in range(72)])
    expected={}
    def capture(idx,event,value):
        expected.setdefault(str(idx),[]).append((event,tuple(v.clone() for v in value) if event=='step' else value.clone()))
    with StateAdapter(runtime.model,'fp32',capture=capture) as adapter:
        ids=torch.tensor(stream['tokens'])[None];cache=adapter.make_cache()
        runtime.model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True,logits_to_keep=1)
        for t in range(32,72):runtime.model(input_ids=ids[:,t:t+1],past_key_values=cache,use_cache=True,logits_to_keep=1)
        final={str(idx):layer.recurrent_states.clone() for idx,layer in adapter.layers.items()}
    runtime.capture(stream,tmp_path/'reference',steps=40,chunk=13)
    for idx,events in expected.items():
        trace=Trace(tmp_path/'reference',idx);state=trace.initial()
        assert state.dtype==torch.float32
        torch.testing.assert_close(state,events[0][1],atol=0,rtol=0)
        for row,(_,golden) in zip(trace,events[1:]):
            for value,reference in zip(row,golden):torch.testing.assert_close(value,reference,atol=0,rtol=0)
            _,k,v,g,beta=row;state=advance(state,k,v,g,beta)
        torch.testing.assert_close(state,final[idx],atol=0,rtol=0)
