"""Real random native Qwen mechanics; never downloads or executes code answers."""
import torch
from .store import Store
from .runtime import Runtime
from .replay import calibrate,Trace,replay
from .report import export


def tiny_model(layers=4,grouped=True):
    from transformers import Qwen3_5TextConfig,Qwen3_5ForCausalLM
    config=Qwen3_5TextConfig(vocab_size=97,hidden_size=32,intermediate_size=48,
        num_hidden_layers=layers,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
        layer_types=['full_attention' if (i+1)%4==0 else 'linear_attention' for i in range(layers)],
        linear_num_key_heads=1 if grouped else 2,linear_num_value_heads=2,
        linear_key_head_dim=8,linear_value_head_dim=8,linear_conv_kernel_dim=4,
        max_position_embeddings=16384,rope_parameters={'rope_type':'default','rope_theta':10000,'partial_rotary_factor':.5},
        eos_token_id=[95,96],pad_token_id=0)
    config._attn_implementation='eager'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261201)
        return Qwen3_5ForCausalLM(config).eval()


class TinyTokenizer:
    pad_token_id=0
    def decode(self,ids,**kwargs):return ' '.join(map(str,ids))


def smoke(output):
    from .config import Config,WINDOWS,candidate_pairs
    config=Config(run_dir=str(output),device='cpu')
    store=Store(output)
    with store.writer():
        label='Synthetic numerical mechanics with a random tiny Qwen; NOT benchmark results'
        saved=store.state()
        steps=max(80,2*max(WINDOWS)+32)
        expected=config.scientific()
        expected['protocol']['theory_grid'].update(steps=steps,books=2)
        if saved.get('label')==label:
            if saved.get('scientific')!=expected:raise ValueError('Synthetic scientific configuration changed on resume')
            state=saved
        else:
            state=store.configure(config)
            state['scientific']=expected
        state['label']=label
        if store.has('smoke/summary'):
            export(store)
            return dict(store.get('smoke/summary'),exports=str(store.root/'exports'))
        torch.set_num_threads(1)
        with store.attempt('smoke/model',config,seconds=60,reserve=False,admit=False):
            runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu')
        def once(key,fn):
            if store.has(key):return store.get(key)
            with store.attempt(key,config,seconds=300,reserve=False,admit=False):
                result=fn();store.put(key,result)
            return result
        once('smoke/startup',runtime.startup_check)
        state['scientific']['protocol']['theory_grid'].update(steps=steps,books=2)
        state['resolved'].update(policies={},inputs=dict(test={'9B':[f'synthetic-stream-{i}' for i in range(2)]}))
        store.save(state)
        paths=[]
        for i in range(2):
            path=store.root/'traces'/f'smoke-{i}'
            stream=dict(id=f'synthetic-stream-{i}',tokens=[(j*7+i*13)%94+1 for j in range(steps+32)])
            once(f'smoke/capture-{i}',lambda:runtime.capture(stream,path,steps=steps,chunk=13))
            paths.append(path)
        calibrated=once('smoke/calibration',lambda:calibrate(paths,runtime.signature))
        store.put('geometry/9B',runtime.facts())
        store.put('calibration/9B/summary',calibrated)
        state['resolved']['policies']['9B']=calibrated['policies'];store.save(state)
        from .replay import run_panel
        for book,path in enumerate(paths):
            run_panel(store,state,path,'9B',book,calibrated,lambda key,fn:once(key,lambda:fn(None)))
        policy=calibrated['policies']['J']
        # This native runtime consumes the actual constrained allocation (all layer IDs).
        with torch.inference_mode():
            items=[dict(id=f'synthetic-{i}',seed=i,prompt_ids=[2,3,4+i,5]) for i in range(4)]
            batch=once('smoke/generation',lambda:runtime.generate(items,policy,max_tokens=140))
        numerical=once('smoke/replay',lambda:replay(Trace(paths[0],next(iter(runtime.signature['linear_layers']))),6,16,
            curve_path=store.root/'curves'/'smoke.jsonl',theory=next(iter(calibrated['layers'].values()))['theory'],selected=True))
        result=dict(label=state['label'],captured_streams=2,candidates_per_layer=len(candidate_pairs()),layers=len(policy),
                    recursion_residual=numerical['recursion_residual'],initial_quantization_error=numerical['initial_state_error'],
                    actual_state_bytes=batch['state']['recurrent_state_bytes'],logical_packed_bytes=batch['state']['logical_packed_state_bytes'])
        store.put('smoke/summary',result)
        state['status']='synthetic-mechanics-complete';store.save(state);export(store)
        return dict(result,exports=str(store.root/'exports'))
