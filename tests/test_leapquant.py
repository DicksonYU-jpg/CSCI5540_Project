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
    cfg=LeapConfig(bits=4,window=4,min_window=2,max_window=8,online_window=dynamic,
                   online_precision=mixed,compensators=0,target_relative_mse=1e-8,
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
                                online_window=dynamic,online_precision=mixed))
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


def fixed_profile(model):
    from leapquant.policy import model_signature
    return dict(schema_version=1,model=dict(identifier='tiny',revision='test'),
                model_signature=model_signature(model),
                representation=dict(compensators=0,format='symmetric-row-smoothed-svd-fp32-v1'),
                calibration=dict(token_ids_sha256='0'*64),
                layers={'0':dict(bits=4,window=2),'1':dict(bits=8,window=4)})


@pytest.mark.parametrize('windows',[False,True])
@pytest.mark.parametrize('bits',[False,True])
@torch.inference_mode()
def test_static_heterogeneous_policy_is_fixed_and_switches_independent(windows,bits):
    from leapquant.policy import resolve_policy
    model=tiny_model()
    profile=fixed_profile(model)
    base=LeapConfig(bits=6,window=8,compensators=0)
    configs=resolve_policy(base,[0,1],profile,windows,bits)
    ids=torch.randint(0,97,(1,24))
    _,info,_,_=run(model,ids,configs)
    for idx in ('0','1'):
        expected_p=profile['layers'][idx]['window'] if windows else 8
        expected_b=profile['layers'][idx]['bits'] if bits else 6
        assert info[idx]['events']
        assert all(e['completed_window']==e['next_window']==expected_p and e['bits']==expected_b for e in info[idx]['events'])


def test_profile_roundtrip_model_shape_revision_and_layer_validation(tmp_path):
    import copy,json
    from leapquant.policy import validate_profile,read_profile,resolve_policy
    model=tiny_model()
    profile=fixed_profile(model)
    identity=profile['model'];signature=profile['model_signature']
    path=tmp_path/'policy.json';path.write_text(json.dumps(profile))
    assert read_profile(path,identity,signature)==profile
    mutations=[lambda p:p.update(schema_version=True),lambda p:p['model'].update(revision='other'),
               lambda p:p['model_signature'].update(hidden_size=999),lambda p:p['layers'].pop('1'),
               lambda p:p['layers'].update({'2':dict(bits=4,window=4)}),
               lambda p:p['layers']['0'].update(bits=5),lambda p:p['layers']['0'].update(window=0)]
    for mutate in mutations:
        bad=copy.deepcopy(profile);mutate(bad)
        with pytest.raises(ValueError):validate_profile(bad,identity,signature)
    with pytest.raises(ValueError,match='calibrate'):
        resolve_policy(LeapConfig(),[0,1],dynamic_window=True)
    with pytest.raises(ValueError,match='online'):
        resolve_policy(LeapConfig(online_window=True),[0,1],profile)


def test_calibration_coverage_common_suffix_and_memory_selection():
    from leapquant.calibration import calibrate_layer,modeled_bytes
    cfg=LeapConfig(compensators=0,window=4,min_window=1)
    result=calibrate_layer(trace(17),cfg,[4,8],[2,4,16],1e9,layer_idx=7)
    valid=[c for c in result['candidates'] if c['eligible']]
    assert {c['score_start_token_zero_based'] for c in valid}=={4}
    assert result['target_met']
    assert result['selection']['modeled_steady_window_packed_bytes']==min(c['modeled_steady_window_packed_bytes'] for c in valid)
    rejected=[c for c in result['candidates'] if not c['eligible']]
    assert all(c['output_relative_mse'] is None and c['rejection_reason'] for c in rejected)
    assert modeled_bytes((1,2,8,8),4,2,0)<modeled_bytes((1,2,8,8),8,4,0)
    with pytest.raises(ValueError,match='too short'):
        calibrate_layer(trace(8),cfg,[4],[4],1e-3,0)
    fallback=calibrate_layer(trace(17),cfg,[4,8],[2,4],1e-30,0)
    assert fallback['target_met'] is False
    assert fallback['selection']['output_relative_mse']==min(c['output_relative_mse'] for c in fallback['candidates'])


def test_heldout_provenance_and_representation_validation(tmp_path):
    import argparse,json
    from leapquant.policy import prepare_policy,model_identity,token_hash
    model=tiny_model();profile=fixed_profile(model)
    args=argparse.Namespace(tiny=True,seed=0,dynamic_window=True,mixed_precision=True,
        online_window=False,online_precision=False,layer_policy=str(tmp_path/'p.json'))
    profile['model']=model_identity(args,model)
    ids=torch.arange(12).reshape(1,-1)
    profile['calibration']['token_ids_sha256']=token_hash(ids)
    Path=__import__('pathlib').Path
    Path(args.layer_policy).write_text(json.dumps(profile))
    _,report,_=prepare_policy(args,model,ids,LeapConfig(compensators=0))
    assert report['calibration_input_reused']
    _,report,_=prepare_policy(args,model,ids+1,LeapConfig(compensators=0))
    assert not report['calibration_input_reused']
    with pytest.raises(ValueError,match='compensator'):
        prepare_policy(args,model,ids,LeapConfig(compensators=1))


def test_direct_adapter_rejects_partial_mapping_before_patching():
    model=tiny_model(); originals=[m.forward for m in model.model.layers[:2]]
    first=model.model.layers[0].linear_attn.forward
    with pytest.raises(ValueError,match='exactly all'):
        with LeapQuantAdapter(model,{0:LeapConfig()}):
            pass
    assert model.model.layers[0].linear_attn.forward==first


def test_cli_requires_profile_and_diagnostic_omits_unavailable_variants(tmp_path):
    import json,subprocess,sys
    failed=subprocess.run([sys.executable,'scripts/run_leapquant.py','--tiny','--dynamic-window'],
                          capture_output=True,text=True)
    assert failed.returncode!=0 and 'run scripts/calibrate_leapquant.py first' in failed.stderr
    output=tmp_path/'diagnostic.json'
    subprocess.run([sys.executable,'scripts/diagnose_leapquant.py','--tiny','--max-tokens','12',
        '--window','4','--windows','2','4','--inject-after','2','--compensators','0',
        '--output',str(output)],check=True,capture_output=True,text=True)
    result=json.loads(output.read_text())
    assert result['omitted_variants']
    assert list(result['variants'])==['layer_windows=False,layer_bits=False']
