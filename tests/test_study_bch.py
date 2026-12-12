import copy
from dataclasses import asdict
import json
import pytest
import torch
from transformers import Qwen3_5ForCausalLM
from leapquant.bch import ARMS, SPEC, Boundary, Window, BCHAdapter, signs
from leapquant.study.bch_calibration import Statistics, fit, validate_artifact, input_identity, vectors_for
from leapquant.study.runtime import Runtime
from leapquant.study.smoke import tiny_model, TinyTokenizer
from leapquant.study import native_baseline as nb
from test_study_benchmark_panel import panel


def model32(grouped=True):
    config=copy.deepcopy(tiny_model(layers=4,grouped=grouped).config)
    config.linear_value_head_dim=32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        return Qwen3_5ForCausalLM(config).eval()


def vectors(model):
    from leapquant.study.runtime import signature
    return {idx:dict(wk=torch.linspace(.7,1.4,g['key_dim']).repeat(g['num_value_heads'],1),
                     wv=torch.linspace(.8,1.2,g['value_dim']).repeat(g['num_value_heads'],1),
                     **dict(zip(('sk','sv'),signs(idx,g['num_value_heads'],g['key_dim'],g['value_dim']))))
            for idx,g in signature(model)['linear_layers'].items()}


class DenseOracle(Window):
    def start(self, state):
        super().start(state)
        self.state=self.boundary.restore()

    def step(self,q,k,v,g,b):
        a=self.state*g.exp()[...,None,None]
        delta=(v-torch.einsum('bhkv,bhk->bhv',a,k))*b[...,None]
        self.state=a+k[...,None]*delta[...,None,:]
        out=torch.einsum('bhkv,bhk->bhv',self.state,q)
        self.pending+=1
        if self.pending==self.size: self.start(self.state)
        return out


@pytest.mark.parametrize('arm',ARMS)
@pytest.mark.parametrize('batch',[2,4])
@torch.inference_mode()
def test_actual_tiny_grouped_prefill_decode_oracle(arm,batch):
    model=model32(); vec=vectors(model)
    ids=(torch.arange(67)%97).expand(batch,-1)
    outputs=[]
    for oracle in (False,True):
        with BCHAdapter(model,arm,vec) as adapter:
            if oracle:
                factory=adapter.window_factory
                def make(idx,entry):
                    w=factory(idx,entry)
                    return DenseOracle(w.transform,w.size,w.group)
                adapter.window_factory=make
            cache=adapter.make_cache()
            # No state/buffer exists before native prefill.
            assert all(w.boundary is None and w.buffer is None for w in adapter.windows.values())
            for w in adapter.windows.values():
                empty = w.components()
                assert empty['packed_codes'] == empty['group_scales'] == empty['fp32_update_buffers'] == 0
                assert empty['transform_vectors'] > 0 and w.bytes()[0] == empty['transform_vectors']
            rows=[model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True).logits[:,-1].float()]
            for t in range(35):
                rows.append(model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True).logits[:,-1].float())
            outputs.append(torch.stack(rows))
            state=adapter.stats()
            assert state['decode_steps']==35 and state['quantization_boundaries']==9
            assert all(w.pending==3 for w in adapter.windows.values())
            assert all(l.recurrent_states is None for l in adapter.layers.values())
            if not oracle:
                r=Runtime(model,TinyTokenizer(),'cpu'); mem=r.memory(cache,adapter)
                assert mem['recurrent_actual_bytes']==sum(mem[k] for k in ('packed_codes','group_scales','transform_vectors','fp32_update_buffers'))
                assert mem['packed_codes']==batch*3*2*8*32//2
                assert mem['transform_vectors']==3*2*(8+32)*3*4
    torch.testing.assert_close(outputs[0],outputs[1],atol=3e-6,rtol=3e-5)
    assert bool(outputs[0].isfinite().all())


@torch.inference_mode()
def test_actual_tiny_statistics_exact_oracle():
    from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import StateAdapter
    model=model32(); stats=Statistics(model); history={}; states={}; initial={}
    def capture(idx,event,value):
        stats(idx,event,value); idx=str(idx)
        if event=='initial': initial[idx]=value.clone();history[idx]=[]
        else: history[idx].append(tuple(t.clone() for t in value))
    ids=(torch.arange(64)%97)[None]
    with StateAdapter(model,'fp32',capture=capture) as adapter:
        cache=adapter.make_cache();model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True)
        for t in range(32): model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True)
    stats.end_stream(32);actual=stats.finish()
    for idx,rows in history.items():
        s=initial[idx]; boundary=[]
        for t,(q,k,v,g,b) in enumerate(rows,1):
            a=s*g.exp()[...,None,None]
            # Separate einsum transition (not dense_update).
            s=a+k[...,None]*(b[...,None]*(v-torch.einsum('bhkv,bhk->bhv',a,k)))[...,None,:]
            if t%16==0: boundary.append(s.double().square().mean(0))
        expectedE=torch.stack(boundary).mean(0)
        expectedQ=torch.stack([r[0].double().square().mean(0) for r in rows]).mean(0)
        expectedR=torch.stack([(r[3].double().exp()[...,None]*(1-r[4].double()[...,None]*r[1].double().square())).mean(0) for r in rows]).mean(0).clamp(0,1-1e-6)
        torch.testing.assert_close(actual[idx]['E'],expectedE,atol=1e-9,rtol=2e-5)
        torch.testing.assert_close(actual[idx]['Q'],expectedQ)
        torch.testing.assert_close(actual[idx]['rho'],expectedR)
        mod=next(m for m in model.modules() if getattr(m,'layer_idx',None)==int(idx) and hasattr(m,'out_proj'))
        expectedM=(mod.out_proj.weight.double().reshape(32,2,32)*mod.norm.weight.double()).square().sum(0)
        torch.testing.assert_close(actual[idx]['M'],expectedM)


def test_config_registry_identity_and_artifact(panel):
    c,data,out=panel
    c.models['9B'].revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    data['sources']['tokenizers']['9B']['revision']=c.models['9B'].revision
    c.arms=list(ARMS); c.bch=dict(artifact=str(out/'calibration.pt'),spec=SPEC)
    c.validate()
    p=nb.make_plan(c,data,2)
    assert p['planned_per_arm']=={arm:dict(math=250,code=378) for arm in ARMS}
    # Canonical batch sharding already balances the two partial workload batches.
    assert [sum(len(b['tasks']) for b in p['batches'] if b['shard']==i and b['arm']==ARMS[0]) for i in (0,1)]==[314,314]
    for arm in ARMS:
        batch=next(b for b in p['batches'] if b['arm']==arm)
        runtime=type('R',(),dict(tokens=lambda self,text:[1],signature={'linear_layers':{'0':{}}}))()
        req=nb.request(runtime,batch,data,c)
        assert req['policy']==dict(bch_arm=arm,**c.bch) and req['reference']['label']==arm
    identity=input_identity(c,data,Runtime(model32(),TinyTokenizer(),'cpu').signature)
    gen=torch.Generator().manual_seed(81)
    raw={idx:dict(E=torch.rand(2,8,32,generator=gen,dtype=torch.float64),
                  Q=torch.rand(2,8,generator=gen,dtype=torch.float64),rho=torch.rand(2,8,generator=gen,dtype=torch.float64),
                  M=torch.rand(2,32,generator=gen,dtype=torch.float64),count=16384,boundaries=1024)
         for idx in identity['geometry']['linear_layers']}
    a=fit(raw);a['identity']=identity
    validate_artifact(a,identity)
    v=vectors_for(a,ARMS[0]);n=vectors_for(a,ARMS[1]);h=vectors_for(a,ARMS[2])
    assert any(not torch.allclose(v[i]['wk'],n[i]['wk']) for i in v)
    assert all(bool((h[i]['wk']==1).all()) for i in h)
    bad=copy.deepcopy(identity);bad['steps']=32
    with pytest.raises(ValueError): validate_artifact(a,bad)
    bad=copy.deepcopy(a);bad['layers']['0']['sk'][0,0]*=-1
    with pytest.raises(ValueError): validate_artifact(bad,identity)
    bad=copy.deepcopy(a);bad['layers']['0']['full']['wk'][0,0]*=1.01
    with pytest.raises(ValueError): validate_artifact(bad,identity)
    c.arms=['F'];c.bch=None
    assert 'bch' not in c.serialized()
    assert 'bch' not in c.scientific()['config']


@torch.inference_mode()
def test_canary_smoke_and_no_uncalibrated_generation():
    from leapquant.study.bch_calibration import bch_smoke
    r=Runtime(model32(),TinyTokenizer(),'cpu')
    settings=dict(artifact='/test-only/calibration.pt',spec=SPEC)
    policy=dict(bch_arm=ARMS[0],**settings)
    with pytest.raises(ValueError,match='validated calibration'):
        with r.adapter(policy): pass
    r.bch_settings=settings;r.bch_vectors={a:vectors(r.model) for a in ARMS}
    r.tokens=lambda text:list(range(1,45))
    smoke=bch_smoke(r,dict(dev=[dict(workload='math',problem='Development arithmetic only')]))
    assert smoke['status']=='passed' and set(smoke['arms'])==set(ARMS)
    assert all(s['state']['quantization_boundaries']==9 and s['state']['batch_size']==4 for s in smoke['arms'].values())


def test_artifact_freeze_resume_direct_bytes(panel):
    c,data,out=panel;c.models['9B'].revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    data['sources']['tokenizers']['9B']['revision']=c.models['9B'].revision
    c.arms=[ARMS[0]];artifact=out.parent/'test-artifact.pt';artifact.write_bytes(b'opaque snapshot fixture; not a ready calibration')
    c.bch=dict(artifact=str(artifact),spec=SPEC)
    from pathlib import Path
    Path(c.inputs).write_text(json.dumps(data))
    p,_=nb.plan(c,out,2)
    assert (out/'calibration.frozen.pt').read_bytes()==artifact.read_bytes()
    assert nb.plan(c,out,2)[0]==p
    artifact.write_bytes(b'replaced')
    with pytest.raises(ValueError,match='artifact bytes changed'):nb.plan(c,out,2)
