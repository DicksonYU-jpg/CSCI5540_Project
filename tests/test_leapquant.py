import pytest
import torch
from leapquant.core import LeapConfig, WindowState, compress
from leapquant.experiment import tiny_model, run
from leapquant.qwen import LeapQuantAdapter


def trace(length=20, heads=2, dim=8):
    torch.manual_seed(14)
    entries=[]
    for _ in range(length):
        k=torch.nn.functional.normalize(torch.randn(1,heads,dim),dim=-1)
        entries.append((k/dim**.5,k,torch.randn(1,heads,dim),
                        torch.full((1,heads),-.02),torch.full((1,heads),.4)))
    return entries


@pytest.mark.parametrize('window',[1,4,8])
def test_unquantized_window_matches_direct_delta_recurrence(window):
    engine=WindowState(LeapConfig(quantize=False,window=window,min_window=1))
    direct=torch.zeros(1,2,8,8)
    for q,k,v,g,beta in trace():
        direct=direct*g.exp()[...,None,None]
        delta=(v-(direct*k.unsqueeze(-1)).sum(-2))*beta.unsqueeze(-1)
        direct=direct+k.unsqueeze(-1)*delta.unsqueeze(-2)
        observed=engine.step(q,k,v,g,beta)
        torch.testing.assert_close(engine.materialize(),direct,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(observed,(direct*q.unsqueeze(-1)).sum(-2))


def test_one_shot_error_is_not_replaced_by_exact_shadow():
    engine=WindowState(LeapConfig(bits=4,window=1,min_window=1,compensators=0))
    q,k,v,g,beta=trace(1)[0]
    engine.step(q,k,v,g,beta)
    reconstructed=engine.materialize().clone()
    assert engine.boundary is not None and engine.unquantized_boundary is None
    # beta=0: next state can only be the *quantized* previous state times decay.
    engine.window=64
    engine.step(q,k,torch.zeros_like(v),g,torch.zeros_like(beta))
    torch.testing.assert_close(engine.materialize(),reconstructed*g.exp()[...,None,None])


def test_compression_and_real_vs_logical_storage():
    torch.manual_seed(3)
    state=torch.randn(1,2,8,8)
    low=compress(state,4,1)
    high=compress(state,8,1)
    assert (high.restore()-state).square().mean() < (low.restore()-state).square().mean()
    assert low.logical_bytes < low.actual_bytes
    assert high.logical_bytes == high.actual_bytes


@pytest.mark.parametrize('dynamic',[False,True])
@pytest.mark.parametrize('mixed',[False,True])
def test_independent_switches_and_boundary_policy(dynamic,mixed):
    cfg=LeapConfig(bits=4,window=4,min_window=2,max_window=8,dynamic_window=dynamic,
                   mixed_precision=mixed,compensators=0,target_relative_mse=1e-8,
                   min_signal_to_noise=1e20)
    engine=WindowState(cfg)
    for args in trace(20):
        engine.step(*args)
    assert len(engine.events)>0
    assert all(e['bits']==(8 if mixed else 4) for e in engine.events)
    assert engine.events[0]['next_window']==(8 if dynamic else 4)
    assert engine.events[0]['target_met'] is False


@torch.inference_mode()
def test_tiny_hybrid_matches_native_without_quantization_and_restores_forward():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    model=tiny_model()
    ids=torch.randint(0,97,(1,12))
    baseline,*_=run(model,ids)
    original=model.model.layers[0].linear_attn.forward
    exact,info,_,_=run(model,ids,LeapConfig(quantize=False,window=4))
    torch.testing.assert_close(exact,baseline,atol=1e-6,rtol=1e-5)
    assert len(info['0']['events'])==3
    assert model.model.layers[0].linear_attn.forward==original
    for dynamic in (False,True):
        for mixed in (False,True):
            actual,info,_,_=run(model,ids,LeapConfig(window=4,compensators=0,
                                dynamic_window=dynamic,mixed_precision=mixed))
            assert torch.isfinite(actual).all()
            assert info['0']['events']


def test_exception_restores_adapter_and_rejects_prefill():
    model=tiny_model()
    original=model.model.layers[0].linear_attn.forward
    with pytest.raises(ValueError,match='one token'):
        with LeapQuantAdapter(model,LeapConfig()):
            with torch.inference_mode():
                model(input_ids=torch.ones(1,2,dtype=torch.long),use_cache=True)
    assert model.model.layers[0].linear_attn.forward==original


def test_diagnostic_one_shot_and_frozen_grid_controls():
    from scripts.diagnose_leapquant import replay, frozen_grid_delta
    cfg=LeapConfig(bits=4,window=4,min_window=1,quantize=False,compensators=0)
    entries=trace(12)
    _,ref,ref_outputs=replay(entries,cfg)
    _,injected,observed=replay(entries,cfg,injection=3)
    assert (injected[3]-ref[3]).abs().max()>0
    torch.testing.assert_close(observed[3],ref_outputs[3])
    assert (observed[4]-ref_outputs[4]).abs().max()>0
    baseline=torch.ones(1,1,2,2)
    measured=frozen_grid_delta(baseline,baseline+1e-5,4,0)
    assert measured['unchanged_fraction']==1.
    assert measured['relative_delta_error']==pytest.approx(1.)
    zeros=frozen_grid_delta(baseline,baseline,4,0)
    assert zeros['relative_delta_error']==0.


def test_one_shot_then_exact_recurrence_across_later_boundaries():
    from scripts.diagnose_leapquant import replay
    entries=trace(16)
    cfg=LeapConfig(bits=4,window=4,min_window=1,quantize=False,compensators=0)
    _,observed,_=replay(entries,cfg,injection=3)
    direct=observed[3].clone()
    for t in range(4,len(entries)):
        q,k,v,g,beta=entries[t]
        direct=direct*g.exp()[...,None,None]
        delta=(v-(direct*k.unsqueeze(-1)).sum(-2))*beta.unsqueeze(-1)
        direct=direct+k.unsqueeze(-1)*delta.unsqueeze(-2)
        torch.testing.assert_close(observed[t],direct,rtol=1e-5,atol=1e-6)
