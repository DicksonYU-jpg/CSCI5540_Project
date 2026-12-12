import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import math
from fractions import Fraction
import pytest
import torch
from leapquant.budget import costs,reference_budget,solve_mckp,allocate_budget,validate_budget,selected_budget,candidate_options
from leapquant.policy import validate_profile,resolve_policy,model_signature
from leapquant.core import LeapConfig
from leapquant.experiment import tiny_model,run


def signature(heads=(1,1,1)):
    return dict(linear_layers={str(i):dict(num_value_heads=h,num_key_heads=h,key_dim=4,value_dim=4) for i,h in enumerate(heads)})


def measured(sig,bits=(4,6),windows=(4,8,16,32)):
    return {idx:dict(bits=4,window=16,candidates=[dict(bits=b,window=p,eligible=True,
        output_relative_mse=float((8-b)/(p+int(idx)+1))) for b,p in itertools.product(bits,windows)])
        for idx in sig['linear_layers']}


def profile_for(sig,layers,scope='state'):
    budget=allocate_budget(layers,sig,0,4,16,scope)
    for idx,choice in budget['allocations']['joint']['layers'].items():layers[idx].update(choice)
    return dict(schema_version=1,model=dict(identifier='fixture',revision='one'),model_signature=sig,
        representation=dict(compensators=0,format='symmetric-row-smoothed-svd-fp32-v1'),
        calibration=dict(token_ids_sha256='0'*64),selection=dict(objective='budget'),layers=layers,budget=budget)


def test_exact_sparse_dp_matches_exhaustive_oracle_and_deterministic_ties():
    rng=random.Random(17)
    for _ in range(20):
        options={str(i):[dict(bits=4,window=j+1,error=rng.randint(0,10)/10,costs=dict(state=rng.randint(1,15))) for j in range(4)] for i in range(4)}
        limit=35
        feasible=[]
        for choices in itertools.product(*(options[i] for i in sorted(options,key=int))):
            cost=sum(c['costs']['state'] for c in choices)
            if cost<=limit:feasible.append((sum((Fraction.from_float(c['error']) for c in choices),Fraction(0)),cost,tuple((c['bits'],c['window']) for c in choices)))
        if not feasible:
            with pytest.raises(ValueError,match='Infeasible'):solve_mckp(options,'state',limit)
        else:
            allocation,cost,error=solve_mckp(options,'state',limit)
            oracle=min(feasible)
            assert (error,cost,tuple((a['bits'],a['window']) for a in allocation.values()))==(float(oracle[0]),oracle[1],oracle[2])
    with pytest.raises(ValueError,match='Infeasible'):
        solve_mckp({'0':[dict(bits=4,window=16,error=0.,costs=dict(state=10))]},'state',1)


def test_greedy_counterexample():
    # Best benefit/byte first uses layer0, but allocating to layer1 gives lower total error.
    options={'0':[dict(bits=4,window=1,error=10.,costs=dict(state=1)),dict(bits=4,window=2,error=4.,costs=dict(state=4))],
             '1':[dict(bits=4,window=1,error=10.,costs=dict(state=1)),dict(bits=4,window=2,error=1.,costs=dict(state=6))]}
    allocation,cost,error=solve_mckp(options,'state',7)
    assert allocation=={'0':dict(bits=4,window=1),'1':dict(bits=4,window=2)} and error==11. and cost==7


def test_global_budget_allows_32_with_redistribution_and_heterogeneous_weighting():
    sig=signature((1,4));layers=measured(sig,bits=(4,),windows=(4,16,32))
    for idx,layer in layers.items():
        for c in layer['candidates']:
            c['output_relative_mse']=0. if c['window']==(32 if idx=='0' else 4) else 1.
    for scope in ('buffer','state'):
        budget=allocate_budget(layers,sig,0,4,16,scope)
        result=budget['allocations']['window']
        assert result['layers']=={'0':dict(bits=4,window=32),'1':dict(bits=4,window=4)}
        assert result['used_bytes']<=budget['limit_bytes']
        assert (32+4)/2>16  # Average p alone is wrong for heterogeneous heads.


def test_four_modes_are_separately_solved_and_reference_state_leaves_no_precision_headroom():
    sig=signature();layers=measured(sig)
    state=allocate_budget(layers,sig,0,4,16,'state')
    assert all(c==dict(bits=4,window=16) for c in state['allocations']['precision']['layers'].values())
    assert any(c['bits']==6 for c in state['allocations']['joint']['layers'].values())
    buffer=allocate_budget(layers,sig,0,4,16,'buffer')
    assert all(c==dict(bits=6,window=16) for c in buffer['allocations']['precision']['layers'].values())
    assert all(r['used_bytes']<=state['limit_bytes'] for r in state['allocations'].values())
    assert all(r['costs']['buffer']<=state['reference_totals']['buffer'] for r in state['allocations'].values())


def test_budget_validation_rejects_tampering_modes_reference_and_costs():
    sig=signature();p=profile_for(sig,measured(sig))
    assert validate_budget(p,sig)
    mutations=[lambda x:x['budget'].update(limit_bytes=10**12),
               lambda x:x['budget']['allocations']['fixed']['layers']['0'].update(window=32),
               lambda x:x['budget']['allocations']['joint'].update(used_bytes=0),
               lambda x:x['budget']['allocations']['joint'].update(error_proxy_sum=-1.),
               lambda x:x['budget']['allocations'].pop('precision'),
               lambda x:x['layers']['0'].update(window=99),
               lambda x:x['layers']['0']['candidates'][0].update(output_relative_mse=float('nan')),
               lambda x:x['layers']['0']['candidates'][0].update(modeled_steady_window_packed_bytes=-1)]
    for mutate in mutations:
        bad=copy.deepcopy(p);mutate(bad)
        with pytest.raises(ValueError):validate_budget(bad,sig)
    with pytest.raises(ValueError,match='reference'):
        selected_budget(p,LeapConfig(window=8),True,True)
    missing=copy.deepcopy(p);missing.pop('budget')
    with pytest.raises(ValueError,match='missing its budget'):
        validate_profile(missing,p['model'],sig)
    legacy=copy.deepcopy(p);legacy.pop('budget');legacy['selection']['objective']='error'
    assert not selected_budget(legacy,LeapConfig(),True,True)['constrained']


@pytest.mark.parametrize('value',[0,-1,True,1.5,float('nan')])
def test_invalid_budget_window_parameters(value):
    with pytest.raises(ValueError):reference_budget(signature(),0,4,value,'state')


@pytest.mark.parametrize('scope',['buffer','state'])
@torch.inference_mode()
def test_tiny_hybrid_budget_all_four_static_events_and_resolved_costs(scope):
    torch.set_num_threads(2);model=tiny_model();sig=model_signature(model)
    layers=measured(sig,bits=(4,6),windows=(4,8,16,32));profile=profile_for(sig,layers,scope=scope)
    base=LeapConfig(bits=4,window=16,compensators=0)
    ids=torch.arange(40).reshape(1,-1)
    for windows,bits in itertools.product((False,True),repeat=2):
        config=resolve_policy(base,sig['linear_layers'],profile,windows,bits)
        _,info,_,_=run(model,ids,config)
        report=selected_budget(profile,base,windows,bits)
        assert report['used_bytes']<=report['limit_bytes']
        recomputed=sum(costs(sig['linear_layers'][str(i)],c.bits,c.window,0)[scope] for i,c in config.items())
        assert recomputed==report['used_bytes']
        for idx,entry in info.items():
            cfg=config[int(idx)]
            assert all(e['bits']==cfg.bits and e['completed_window']==e['next_window']==cfg.window for e in entry['events'])


def test_calibration_budget_requires_reference_coverage_and_rejects_unused_flags(tmp_path):
    command=[sys.executable,'scripts/calibrate_leapquant.py','--tiny','--max-tokens','24','--candidate-windows','4','8','--output',str(tmp_path/'p.json')]
    failed=subprocess.run(command,capture_output=True,text=True)
    assert failed.returncode!=0 and 'EVERY calibration example' in failed.stderr
    failed=subprocess.run(command+['--selection-objective','error','--budget-window','16'],capture_output=True,text=True)
    assert failed.returncode!=0 and 'explicitly unconstrained' in failed.stderr


def test_budget_roundtrip_sorted_json_numeric_layer_ids_and_error_sum():
    sig=signature((1,1,1));sig['linear_layers']['10']=sig['linear_layers'].pop('2')
    layers=measured(sig)
    p=profile_for(sig,layers,scope='buffer')
    reordered=json.loads(json.dumps(p,sort_keys=True))
    assert validate_budget(reordered,sig)
    assert selected_budget(reordered,LeapConfig(window=16,compensators=0),True,True)['used_bytes']<=p['budget']['limit_bytes']


def test_primary_buffer_scope_and_precision_cost_semantics():
    sig=signature();layers=measured(sig,bits=(4,8),windows=(8,16))
    budget=allocate_budget(layers,sig,0)
    assert budget['scope']=='buffer'
    assert all(c==dict(bits=8,window=16) for c in budget['allocations']['precision']['layers'].values())
    assert budget['allocations']['precision']['costs']['state']>budget['reference_totals']['state']
    assert budget['allocations']['precision']['costs']['buffer']==budget['reference_totals']['buffer']


def test_invalid_bits_rank_errors_and_reference_candidate_not_invented():
    sig=signature()
    for b in (True,5,float('nan')):
        with pytest.raises(ValueError):reference_budget(sig,0,b,16)
    for rank in (-1,True,1.5):
        with pytest.raises(ValueError):reference_budget(sig,rank,4,16)
    layers=measured(sig,windows=(4,8))
    with pytest.raises(ValueError,match='reference pair'):
        allocate_budget(layers,sig,0,4,16)
    options={'0':[dict(bits=4,window=1,error=float('nan'),costs=dict(buffer=1))]}
    with pytest.raises(ValueError,match='finite'):solve_mckp(options,'buffer',10)


def test_calibration_auto_measures_reference_pair_and_defaults_to_buffer(tmp_path):
    output=tmp_path/'profile.json'
    subprocess.run([sys.executable,'scripts/calibrate_leapquant.py','--tiny','--max-tokens','40',
        '--candidate-bits','4','--candidate-windows','8','--compensators','0','--output',str(output)],
        check=True,capture_output=True,text=True)
    profile=json.loads(output.read_text())
    assert profile['selection']['reference_auto_added']
    assert profile['budget']['scope']=='buffer' and profile['budget']['reference_window']==16
    for layer in profile['layers'].values():
        assert any(c['bits']==4 and c['window']==16 and c['eligible'] for c in layer['candidates'])
    assert validate_budget(profile,profile['model_signature'])


@torch.inference_mode()
def test_three_linear_hf_layers_reallocate_32_8_8_under_uniform_16_buffer():
    # This is a mechanics fixture with measured-error proxies, not real calibration evidence.
    from transformers import Qwen3_5ForCausalLM
    torch.set_num_threads(2)
    config=copy.deepcopy(tiny_model().config)
    config.num_hidden_layers=4
    config.layer_types=['linear_attention','linear_attention','linear_attention','full_attention']
    model=Qwen3_5ForCausalLM(config).eval()
    sig=model_signature(model)
    layers=measured(sig,bits=(4,),windows=(8,16,32))
    for idx,entry in layers.items():
        desired=32 if idx=='0' else 8
        for candidate in entry['candidates']:
            candidate['output_relative_mse']=0. if candidate['window']==desired else 1.
    profile=profile_for(sig,layers,scope='buffer')
    base=LeapConfig(bits=4,window=16,compensators=0)
    ids=(torch.arange(72)%model.config.vocab_size).reshape(1,-1)
    for windows,bits in ((True,False),(True,True)):
        resolved=resolve_policy(base,sig['linear_layers'],profile,windows,bits)
        assert [resolved[i].window for i in (0,1,2)]==[32,8,8]
        report=selected_budget(profile,base,windows,bits)
        assert report['used_bytes']==report['limit_bytes']
        logits,info,_,_=run(model,ids,resolved)
        assert torch.isfinite(logits).all()
        for idx,entry in info.items():
            expected=32 if idx=='0' else 8
            assert len(entry['events'])==72//expected
            assert entry['pending_updates']==72%expected
            assert all(event['completed_window']==event['next_window']==expected
                       and event['bits']==4 for event in entry['events'])
