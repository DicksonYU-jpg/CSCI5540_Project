from pathlib import Path
import json
import torch
import pytest
from leapquant.study.replay import Capture,Trace,replay,calibrate,release_trace,scratch_bytes
from leapquant.study.store import Store,read
from leapquant.study.smoke import smoke,tiny_model,TinyTokenizer
from leapquant.study.runtime import Runtime
from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import compress,FORMAT
from leapquant.budget import costs


def capture_fixture(path,length=160,chunk=7):
    rng=torch.Generator().manual_seed(72)
    signature=dict(linear_layers={str(i):dict(num_value_heads=2,num_key_heads=1,key_dim=8,value_dim=8) for i in range(3)})
    capture=Capture(path,signature,dict(id='synthetic-numerical'),list(range(length+32)),chunk)
    for i in range(3):
        scale=10.**i
        capture(i,'initial',torch.randn(1,2,8,8,generator=rng)*scale)
        for t in range(length):
            k=torch.nn.functional.normalize(torch.randn(1,2,8,generator=rng),dim=-1)
            capture(i,'step',(torch.randn(1,2,8,generator=rng)/8**.5,k,
                torch.randn(1,2,8,generator=rng)*scale,torch.full((1,2),-.01-.04*i),torch.full((1,2),.7)))
    capture.finish(length)
    return signature


def test_chunk_bounds_initial_reset_exact_compressor_identity_allocation_and_native_adapter(tmp_path):
    path=tmp_path/'trace';signature=capture_fixture(path)
    manifest=read(path/'manifest.json')
    assert manifest['steps']==160 and manifest['chunk_size']==7
    for names in manifest['files'].values():
        for name in names:
            chunk=torch.load(path/name,weights_only=True)
            assert max(x.shape[0] for x in chunk)<=7
    trace=Trace(path,'0')
    assert len(list(trace))==160 and torch.count_nonzero(trace.initial())>0
    a=replay(trace,6,16,selected=True,curve_path=tmp_path/'curve.jsonl')
    b=replay(trace,6,16,selected=True)
    assert a['output_squared_error']==b['output_squared_error']>0
    assert a['initial_state_error']>0 and a['recursion_residual']<2e-6
    initial=trace.initial()
    assert a['initial_state_error']==pytest.approx(float((compress(initial,6,6).restore()-initial).double().square().sum()))
    calibrated=calibrate([path],signature)
    for i,layer in calibrated['layers'].items():
        assert len(layer['candidates'])==12
        assert layer['theory']['quantizer']['format']==FORMAT
        for candidate in layer['candidates']:
            assert candidate['modeled_steady_window_packed_bytes']==costs(signature['linear_layers'][i],candidate['bits'],candidate['window'],6)['state']
    per_step=replay(trace,6,1,theory=calibrated['layers']['0']['theory'])
    assert per_step['proxy_window_outside_calibration_grid'] and per_step['proxy_exceedances'] is not None
    # These independently measured layer energies produce an actual heterogeneous optimum.
    policy=calibrated['policies']['J']
    assert len({tuple(c.values()) for c in policy.values()})>1
    runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu')
    generation=runtime.generate([dict(id='synthetic',seed=0,prompt_ids=[1,2,3,4])],policy,max_tokens=40)
    assert generation['state']['effective_layers']==policy
    assert generation['state']['compensators']==6
    for arm in ('J','P','W','E'):
        allocation=calibrated['allocations'][arm]
        assert allocation['used_bytes']<=calibrated['budget']['limit_bytes']
        assert allocation['precision']['weighted_average_bits']<=6
    # Deliberately make only U infeasible; no fixed theoretical optimization is required.
    from leapquant.study.replay import allocate
    import copy
    altered=copy.deepcopy(calibrated['layers'])
    for layer in altered.values():
        layer['theory']['window_signal_energy']['16']=[[0.]*8 for _ in range(2)]
        from leapquant.theory import candidate_metrics
        for c in layer['candidates']:c['theoretical']=candidate_metrics(layer['theory'],c['bits'],c['window'],10.)
    # P requires p16, so this must stop rather than relax the screen.
    with pytest.raises(ValueError,match='eligible|Infeasible'):allocate(altered,signature)
    with pytest.raises(ValueError):release_trace(path,tmp_path/'uncommitted.json')
    (tmp_path/'summary.json').write_text(json.dumps(a))
    release_trace(path,tmp_path/'summary.json')
    assert (path/'initial-0.pt').is_file() and not any(path.glob('layer-*.pt'))
    assert read(path/'manifest.json')['tokens']==list(range(192))
    assert scratch_bytes(signature,96)>0


def test_capture_incomplete_short_chunk_and_smoke_resume_exports(tmp_path):
    path=tmp_path/'incomplete'
    sig=dict(linear_layers={'0':dict(num_value_heads=2,key_dim=8,value_dim=8)})
    capture=Capture(path,sig,dict(id='synthetic'),[],4)
    capture(0,'initial',torch.ones(1,2,8,8))
    with pytest.raises(ValueError):capture.finish(1)
    assert not read(path/'manifest.json')['complete']
    result=smoke(tmp_path/'smoke')
    assert 'NOT benchmark' in result['label'] and result['initial_quantization_error']>0
    assert result['recursion_residual']<1e-6
    saved=(tmp_path/'smoke'/'records'/'smoke'/'generation.json').read_bytes()
    again=smoke(tmp_path/'smoke')
    assert result==again
    assert saved==(tmp_path/'smoke'/'records'/'smoke'/'generation.json').read_bytes()
    assert (tmp_path/'smoke'/'exports'/'report.json').exists()
    report=read(tmp_path/'smoke'/'exports'/'report.json')
    assert 'synthetic-tiny' in report['allocations'] and len(report['calibration_candidates'])==36
    assert not report['complete'] and 'NOT benchmark' in report['label']


def test_mandatory_U_is_not_an_unused_theoretical_fixed_prerequisite(tmp_path):
    path=tmp_path/'trace';sig=capture_fixture(path)
    calibrated=calibrate([path],sig)
    layers=calibrated['layers']
    first=layers['0']['theory']
    first['window_signal_energy']['16']=[[0.]*8 for _ in range(2)]
    first['noise_by_bits']['8']=[[0.]*8 for _ in range(2)]
    from leapquant.theory import candidate_metrics
    from leapquant.study.replay import allocate
    for layer in layers.values():
        for c in layer['candidates']:c['theoretical']=candidate_metrics(layer['theory'],c['bits'],c['window'],10.)
    result=allocate(layers,sig)
    assert not result['U_diagnostics']['0']['feasible']
    assert result['policies']['U']['0']==dict(bits=6,window=16)
    assert all(result['allocations'][a]['precision']['weighted_average_bits']<=6 for a in ('J','P','W'))
    # Secondary only requires J, so an unused P infeasibility cannot gate it.
    for layer in layers.values():
        layer['theory']['window_signal_energy']['16']=[[0.]*8 for _ in range(2)]
        for c in layer['candidates']:c['theoretical']=candidate_metrics(layer['theory'],c['bits'],c['window'],10.)
    secondary=allocate(layers,sig,arms=('F','U','J'))
    assert set(secondary['policies'])=={'F','U','J'}


def test_theory_cannot_silently_relabel_svd_measurements():
    from leapquant.theory import estimate_layer
    with pytest.raises(ValueError,match='identity'):
        estimate_layer([], (4,6,8),(8,16,32),6,quantizer_format=FORMAT)
    with pytest.raises(ValueError,match='identity'):
        estimate_layer([], (4,6,8),(8,16,32),6,compressor=compress)


def test_interrupted_capture_cleanup_only_owns_recognized_chunks_and_norm_envelope(tmp_path):
    from leapquant.study.replay import reset_incomplete_capture
    sig=dict(linear_layers={'0':dict(num_value_heads=2,key_dim=8,value_dim=8)})
    identity=dict(id='synthetic-owned');tokens=[1]*100
    path=tmp_path/'owned';capture=Capture(path,sig,identity,tokens,4)
    capture(0,'initial',torch.ones(1,2,8,8))
    extra=path/'unrelated.txt';extra.write_text('preserve')
    with pytest.raises(ValueError,match='unknown'):reset_incomplete_capture(path,identity,sig,tokens)
    assert extra.read_text()=='preserve' and (path/'initial-0.pt').exists()
    extra.unlink();reset_incomplete_capture(path,identity,sig,tokens)
    assert not path.exists()
    path=tmp_path/'complete';capture_fixture(path)
    with pytest.raises(ValueError):reset_incomplete_capture(path,dict(id='synthetic-numerical'),read(path/'manifest.json')['signature'],list(range(192)))
    result=replay(Trace(path,'0'),4,8,curve_path=tmp_path/'norm.jsonl',selected=True,evidence_path=tmp_path/'evidence.pt')
    assert result['evidence'] and Path(result['evidence']).is_file()
    for line in (tmp_path/'norm.jsonl').read_text().splitlines():
        row=json.loads(line)
        assert row['state_error'] <= row['ex_post_norm_bound']**2*(1+1e-10)
    evidence=torch.load(tmp_path/'evidence.pt',weights_only=True)
    assert evidence['mean_innovation_first_two_heads'].shape==(1,2,8,8)


@torch.inference_mode()
def test_bf16_native_capture_calibration_preserves_rounded_keys(tmp_path):
    model=tiny_model().to(torch.bfloat16)
    # Force native BF16 normalization roundoff above1 on a random-model fixture.
    # This exposes a real dtype edge case without changing the runtime normalizer.
    for m in model.modules():
        if hasattr(m,'recurrent_gated_delta_rule'):m.in_proj_qkv.weight.mul_(10)
    runtime=Runtime(model,TinyTokenizer(),'cpu')
    path=tmp_path/'bf16'
    runtime.capture(dict(id='synthetic-bf16-rounded',tokens=[(i*7)%94+1 for i in range(192)]),path,steps=160,chunk=11)
    calibrated=calibrate([path],runtime.signature)
    assert max(l['theory']['observed_key_norm_max'] for l in calibrated['layers'].values())>1.0001
    assert all('beta*||k||^2<=2' in l['theory']['input_validation'] for l in calibrated['layers'].values())
    for idx in runtime.signature['linear_layers']:
        result=replay(Trace(path,idx),6,16,theory=calibrated['layers'][idx]['theory'])
        assert result['recursion_residual']<2e-6 and result['output_squared_error']>0
