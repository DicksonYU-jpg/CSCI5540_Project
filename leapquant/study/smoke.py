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
    from .config import Config
    config=Config(run_dir=str(output),device='cpu')
    store=Store(output)
    with store.writer():
        state=store.configure(config)
        state['label']='Synthetic numerical mechanics with a random tiny Qwen; NOT benchmark results'
        if store.has('smoke/summary'):
            state['status']='synthetic-mechanics-complete';store.save(state)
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
        paths=[]
        for i in range(2):
            path=store.root/'traces'/f'smoke-{i}'
            stream=dict(id=f'synthetic-stream-{i}',tokens=[(j*7+i*13)%94+1 for j in range(112)])
            once(f'smoke/capture-{i}',lambda:runtime.capture(stream,path,steps=80,chunk=13))
            paths.append(path)
        calibrated=once('smoke/calibration',lambda:calibrate(paths,runtime.signature))
        policy=calibrated['policies']['J']
        # This native runtime consumes the actual constrained allocation (all layer IDs).
        with torch.inference_mode():
            items=[dict(id=f'synthetic-{i}',seed=i,prompt_ids=[2,3,4+i,5]) for i in range(4)]
            batch=once('smoke/generation',lambda:runtime.generate(items,policy,max_tokens=40))
        numerical=once('smoke/replay',lambda:replay(Trace(paths[0],next(iter(runtime.signature['linear_layers']))),6,16,
            curve_path=store.root/'curves'/'smoke.jsonl',theory=next(iter(calibrated['layers'].values()))['theory'],selected=True))
        result=dict(label=state['label'],captured_streams=2,candidates_per_layer=9,layers=len(policy),
                    recursion_residual=numerical['recursion_residual'],initial_quantization_error=numerical['initial_state_error'],
                    actual_state_bytes=batch['state']['recurrent_state_bytes'],logical_packed_bytes=batch['state']['logical_packed_state_bytes'])
        store.put('smoke/summary',result)
        state['status']='synthetic-mechanics-complete';store.save(state);export(store)
        return dict(result,exports=str(store.root/'exports'))
