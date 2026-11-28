import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from leapquant.theory import estimate_layer,candidate_metrics,attach_theory,validate_estimates
from leapquant.core import LeapConfig,WindowState,compress
from leapquant.calibration import calibrate_layer_sequences
from leapquant.budget import allocate_budget,validate_budget,selected_budget
from leapquant.policy import model_signature,model_identity,validate_profile,resolve_policy
from leapquant.experiment import tiny_model,run


def scalar_trace(length=9,alpha=.9,beta=.3,value=1.):
    return [(torch.ones(1,1,1),torch.ones(1,1,1),torch.full((1,1,1),value),
             torch.full((1,1),math.log(alpha)),torch.full((1,1),beta)) for _ in range(length)]


def trace(length=17,heads=2,dk=3,dv=2):
    torch.manual_seed(42)
    output=[]
    for _ in range(length):
        key=torch.nn.functional.normalize(torch.randn(1,heads,dk),dim=-1)
        output.append((key/dk**.5,key,torch.randn(1,heads,dv),
                       torch.tensor([[-.1,-.001]])[:,:heads],torch.full((1,heads),.4)))
    return output


def estimates():
    return estimate_layer([('scalar',scalar_trace())],[4,6,8],[2,4],0)


def test_analytic_scalar_full_transition_window_signal_not_decay_only():
    result=estimates()
    # A=alpha*(1-beta)=.63, B=beta*v=.3. Two-step forced contribution=.3*(1+.63).
    expected=(.3*(1+.9*(1-.3)))**2
    assert result['window_signal_energy']['2'][0][0]==pytest.approx(expected,rel=2e-6)
    assert result['rho_eff'][0][0]==pytest.approx(.9,rel=1e-6)
    metrics=candidate_metrics(result,4,2,10)
    assert metrics['score']==0 and metrics['feasible'] and metrics['zero_noise_channels']==1
    json.dumps(metrics,allow_nan=False)


def test_controlled_channelwise_eq22_score_and_anti_swamping_failure():
    result=estimates()
    result['noise_by_bits']['4']=[[.01]]
    result['window_signal_energy']['2']=[[.2]]
    expected=.01/(-math.expm1(4*result['mean_log_alpha'][0][0]))
    metrics=candidate_metrics(result,4,2,10)
    assert metrics['score']==pytest.approx(expected) and metrics['feasible']
    result['window_signal_energy']['2']=[[.01]]
    failed=candidate_metrics(result,4,2,10)
    assert not failed['feasible'] and failed['observed_min_snr']==1.
    assert failed['anti_swamping_fail_channels']==1
    result['mean_log_alpha']=[[0.]];result['rho_eff']=[[1.]]
    noncontracting=candidate_metrics(result,4,2,10)
    assert noncontracting['score'] is None and not noncontracting['feasible']
    assert noncontracting['rejection_reason']=='noncontracting gate estimate'


def test_slow_tail_channels_are_not_replaced_by_mean_gate_and_near_one_stable():
    result=estimate_layer([('two-heads',trace(17,2,3,2))],[4],[2,4],0)
    result['mean_log_alpha']=[[math.log(.5)]*3,[math.log(.999)]*3]
    result['rho_eff']=[[.5]*3,[.999]*3]
    result['noise_by_bits']['4']=[[1.]*3,[1.]*3]
    result['window_signal_energy']['2']=[[100.]*3,[100.]*3]
    score=candidate_metrics(result,4,2,10)['score']
    averaged=6/(1-((.5+.999)/2)**4)
    assert score>10*averaged
    result['mean_log_alpha']=[[-1e-20]*3,[-1e-20]*3]
    result['rho_eff']=[[math.exp(-1e-20)]*3,[math.exp(-1e-20)]*3]
    assert result['rho_eff'][0][0]==1.0  # exp rounds to one; stable denominator still comes from log.
    assert math.isfinite(candidate_metrics(result,4,2,10)['score'])


@torch.inference_mode()
def test_noise_matches_actual_quantizer_on_identical_exact_boundary_states():
    entries=trace(17)
    result=estimate_layer([('example',entries)],[4,6],[2,4],0)
    engine=WindowState(LeapConfig(quantize=False,window=4,min_window=1,compensators=0))
    total=torch.zeros(2,3,dtype=torch.float64);count=0
    for t,data in enumerate(entries,1):
        engine.step(*data)
        if t%2==0:
            state=engine.materialize();eta=compress(state,4,0).restore()-state
            total+=eta[0].double().square().sum(-1);count+=1
    torch.testing.assert_close(torch.tensor(result['noise_by_bits']['4']),total.float()/count,rtol=1e-5,atol=1e-10)
    assert result['noise_samples']==8 and result['window_samples']=={'2':8,'4':4}
    assert result['observed_key_norm_max']<=1.0001


def test_zero_noise_and_overflow_snr_are_strict_json_safe():
    result=estimates();result['noise_by_bits']['4']=[[1e-320]];result['window_signal_energy']['2']=[[1e300]]
    metrics=candidate_metrics(result,4,2,10)
    assert metrics['snr_overflow_channels']==1 and metrics['observed_min_snr'] is None
    assert metrics['feasible']
    json.dumps(metrics,allow_nan=False)
    for value in (0,-1,float('nan'),float('inf')):
        with pytest.raises(ValueError):candidate_metrics(result,4,2,value)


def test_estimator_rejects_invalid_trace_norm_beta_gates_and_coverage():
    entries=scalar_trace()
    for index,bad in ((1,torch.full((1,1,1),2.)),(3,torch.full((1,1),.1)),(4,torch.full((1,1),2.))):
        invalid=list(entries);row=list(invalid[0]);row[index]=bad;invalid[0]=tuple(row)
        with pytest.raises(ValueError):estimate_layer([('bad',invalid)],[4],[2],0)
    with pytest.raises(ValueError,match=r'2\*p'):estimate_layer([('short',scalar_trace(4))],[4],[2],0)
    result=estimates();result['noise_samples']=0
    with pytest.raises(ValueError):validate_estimates(result)


def fixture_layers():
    entries=trace(17)
    base=LeapConfig(compensators=0,window=4,min_window=1)
    layer=calibrate_layer_sequences([('fixture',entries)],base,[4,6],[2,4],1.,0,'error')
    layers={'0':layer};empirical=copy.deepcopy(layer['candidates'])
    attach_theory(layers,{0:[('fixture',entries)]},0,1e-8)
    assert [dict((k,v) for k,v in c.items() if k!='theoretical') for c in layer['candidates']]==empirical
    signature=dict(linear_layers={'0':dict(num_value_heads=2,num_key_heads=2,key_dim=3,value_dim=2)})
    return layers,signature


def test_budget_theory_selects_explicit_objective_and_rejects_runtime_tampering():
    layers,sig=fixture_layers()
    budget=allocate_budget(layers,sig,0,bits=6,window=4,precision_bits=6,error_model='theoretical',theory_min_snr=1e-8)
    for idx,choice in budget['allocations']['joint']['layers'].items():layers[idx].update(choice)
    profile=dict(schema_version=1,model=dict(identifier='fixture',revision='one'),model_signature=sig,
        representation=dict(compensators=0,format='symmetric-row-smoothed-svd-fp32-v1'),
        calibration=dict(token_ids_sha256='0'*64),selection=dict(objective='budget',error_model='theoretical',theory_min_snr=1e-8),
        budget=budget,layers=layers)
    assert validate_budget(profile,sig)
    report=selected_budget(profile,LeapConfig(bits=6,window=4,min_window=1,compensators=0),True,True)
    assert report['objective']['error_model']=='theoretical' and 'absolute' in report['error_proxy']
    mutations=[lambda p:p['selection'].update(error_model='empirical'),
        lambda p:p['selection'].update(theory_min_snr=10.),
        lambda p:p['layers']['0']['candidates'][0]['theoretical'].update(score=0.),
        lambda p:p['layers']['0']['theory']['noise_by_bits']['4'][0].__setitem__(0,-1.),
        lambda p:p['layers']['0']['theory']['quantizer'].update(compensators=1),
        lambda p:p['layers']['0']['theory'].update(noise_positions=[]),
        lambda p:p['budget']['allocations']['joint'].update(error_proxy='relative empirical layer MSE')]
    for mutate in mutations:
        bad=copy.deepcopy(profile);mutate(bad)
        with pytest.raises(ValueError):validate_budget(bad,sig)
    with pytest.raises(ValueError,match='fixed baseline.*observed_min_snr=.*threshold='):
        # The candidate mask is recalculated at a deliberately infeasible threshold.
        refreshed=copy.deepcopy(layers)
        for c in refreshed['0']['candidates']:
            c['theoretical']=candidate_metrics(refreshed['0']['theory'],c['bits'],c['window'],1e30)
        allocate_budget(refreshed,sig,0,bits=6,window=4,precision_bits=6,error_model='theoretical',theory_min_snr=1e30)


def test_cli_tiny_theory_profile_and_empirical_default_regression(tmp_path):
    output=tmp_path/'theory.json'
    command=[sys.executable,'scripts/calibrate_leapquant.py','--tiny','--max-tokens','40','--candidate-bits','6',
        '--candidate-windows','8','16','--compensators','0','--precision-budget-bits','6',
        '--error-model','theoretical','--theory-min-snr','0.00000001','--output',str(output)]
    subprocess.run(command,check=True,capture_output=True,text=True)
    profile=json.loads(output.read_text());assert profile['selection']['error_model']=='theoretical'
    assert profile['budget']['objective']['error_model']=='theoretical'
    assert validate_profile(profile,profile['model'],profile['model_signature'])
    for layer in profile['layers'].values():
        assert layer['theory']['assumptions'] and layer['candidates'][0]['output_relative_mse'] is not None
    failed=subprocess.run(command+['--selection-objective','error'],capture_output=True,text=True)
    assert failed.returncode!=0 and 'requires --selection-objective budget' in failed.stderr
    failed=subprocess.run(command+['--theory-min-snr','nan'],capture_output=True,text=True)
    assert failed.returncode!=0 and 'positive and finite' in failed.stderr


def test_eq20_aggregate_snr_allows_weak_channel_as_diagnostic_only():
    result=estimate_layer([('two-heads',trace(17,2,3,2))],[4],[2,4],0)
    result['noise_by_bits']['4']=[[1.]*3,[1.]*3]
    result['window_signal_energy']['2']=[[0.]*3,[100.]*3]
    metrics=candidate_metrics(result,4,2,10.)
    assert metrics['layer_snr']==50. and metrics['observed_min_snr']==0.
    assert metrics['anti_swamping_fail_channels']==3
    assert metrics['anti_swamping_pass'] and metrics['feasible']
    assert 'per-channel SNR does not constrain' in metrics['checked_condition']
    from leapquant.theory import refresh_theory_candidates
    layers={'0':dict(theory=result,candidates=[dict(bits=4,window=2,eligible=True)])}
    refresh_theory_candidates(layers,10.)
    assert layers['0']['candidates'][0]['theoretical']==metrics
