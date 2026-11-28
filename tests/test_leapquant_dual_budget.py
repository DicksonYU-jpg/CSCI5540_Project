import copy
from fractions import Fraction
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import pytest
import torch
from leapquant.budget import allocate_budget,solve_mckp_two,validate_budget,selected_budget,reference_budget,costs
from leapquant.policy import model_signature,model_identity,resolve_policy,read_profile,validate_profile
from leapquant.experiment import tiny_model,run


def signature(heads=(1,1,1),dk=4,dv=4):
    return dict(linear_layers={str(i):dict(num_value_heads=h,num_key_heads=1,key_dim=dk,value_dim=dv) for i,h in enumerate(heads)})


def measured(sig,bits=(4,6,8),windows=(8,16,32)):
    layers={}
    for i in sig['linear_layers']:
        candidates=[dict(bits=b,window=p,eligible=True,output_relative_mse=float((10-b)/(p+1))) for b,p in itertools.product(bits,windows)]
        layers[i]=dict(bits=6,window=16,candidates=candidates)
    return layers


def profile_for(sig,layers,cap=6):
    budget=allocate_budget(layers,sig,0,bits=cap,window=16,precision_bits=cap)
    for i,choice in budget['allocations']['joint']['layers'].items():layers[i].update(choice)
    return dict(schema_version=1,model=dict(identifier='fixture',revision='one'),model_signature=sig,
        representation=dict(compensators=0,format='symmetric-row-smoothed-svd-fp32-v1'),
        calibration=dict(token_ids_sha256='0'*64),selection=dict(objective='budget'),layers=layers,budget=budget)


def test_exact_two_resource_dp_matches_exhaustive_oracle():
    rng=random.Random(41)
    for _ in range(35):
        options={str(i):[dict(bits=4+2*j,window=j+1,error=rng.randint(0,9)/10,
             costs=dict(buffer=rng.randint(1,12),precision_bit_units=rng.randint(1,10))) for j in range(3)] for i in range(4)}
        limits=(25,22);feasible=[]
        for choices in itertools.product(*(options[i] for i in sorted(options,key=int))):
            buffer=sum(c['costs']['buffer'] for c in choices);precision=sum(c['costs']['precision_bit_units'] for c in choices)
            if buffer<=limits[0] and precision<=limits[1]:
                feasible.append((sum((Fraction.from_float(c['error']) for c in choices),Fraction(0)),(buffer,precision),
                                 tuple((c['bits'],c['window']) for c in choices)))
        if not feasible:
            with pytest.raises(ValueError,match='Infeasible'):solve_mckp_two(options,*limits)
        else:
            allocation,resources,error=solve_mckp_two(options,*limits)
            oracle=min(feasible)
            assert (error,resources,tuple((c['bits'],c['window']) for c in allocation.values()))==(float(oracle[0]),oracle[1],oracle[2])


def test_independent_caps_cannot_subsidize_each_other_and_no_padding_loophole():
    options={'0':[dict(bits=8,window=1,error=0.,costs=dict(buffer=1,precision_bit_units=8)),
                  dict(bits=4,window=2,error=0.,costs=dict(buffer=10,precision_bit_units=4))]}
    with pytest.raises(ValueError,match='Infeasible'):solve_mckp_two(options,5,6)
    # Rounded storage is one byte per element at either 6 or 8 bits, yet all-8 violates avg6.
    sig=signature((1,1),dk=1,dv=1);layers=measured(sig,windows=(16,))
    budget=allocate_budget(layers,sig,0,bits=6,precision_bits=6)
    precision=budget['allocations']['precision']['precision']
    assert precision['used_bit_units']<=12 and precision['weighted_average_bits']<=6
    assert precision['logical_code_bytes_estimate']==2
    assert budget['precision']['reference_logical_code_bytes']==2
    assert precision['limit_unpadded_code_bytes']==1.5


def test_weighted_precision_guard_for_heterogeneous_heads():
    sig=signature((4,1));layers=measured(sig,windows=(16,))
    for idx,entry in layers.items():
        for c in entry['candidates']:
            c['output_relative_mse']=0. if c['bits']==(8 if idx=='0' else 4) else 1.
    budget=allocate_budget(layers,sig,0,bits=6,precision_bits=6)
    result=budget['allocations']['precision']
    assert result['layers']!={'0':dict(bits=8,window=16),'1':dict(bits=4,window=16)}
    assert result['precision']['weighted_average_bits']<=6
    # Simple arithmetic average of 8 and 4 is 6; true weighted average would be 7.2.
    assert (4*8+1*4)/5>6


@pytest.mark.parametrize('cap',[4,6,8])
def test_each_cap_has_matched_baseline_and_all_four_modes_with_both_constraints(cap):
    sig=signature();layers=measured(sig)
    budget=allocate_budget(layers,sig,0,bits=cap,precision_bits=cap)
    for mode,allocation in budget['allocations'].items():
        assert allocation['used_bytes']<=budget['limit_bytes']
        assert allocation['precision']['used_bit_units']<=budget['precision']['limit_bit_units']
        assert allocation['precision']['weighted_average_bits']<=cap
        if mode=='fixed':assert all(c==dict(bits=cap,window=16) for c in allocation['layers'].values())
        if cap==4:assert all(c['bits']==4 for c in allocation['layers'].values())
    if cap==8:
        assert all(c['bits']==8 for c in budget['allocations']['precision']['layers'].values())


def test_dual_budget_tamper_rejected_and_json_sort_roundtrip():
    sig=signature();sig['linear_layers']['10']=sig['linear_layers'].pop('2')
    profile=profile_for(sig,measured(sig))
    reordered=json.loads(json.dumps(profile,sort_keys=True))
    assert validate_budget(reordered,sig)
    mutations=[lambda p:p['budget']['precision'].update(limit_bit_units=10**9),
               lambda p:p['budget']['precision'].update(cap_average_bits=None),
               lambda p:p['budget']['allocations']['joint']['precision'].update(weighted_average_bits=0),
               lambda p:p['budget']['allocations']['joint']['layers']['0'].update(bits=8,window=16),
               lambda p:p['budget']['allocations']['window']['layers']['0'].update(window=32),
               lambda p:p['layers']['0']['candidates'][0].update(output_relative_mse=float('nan'))]
    for mutate in mutations:
        bad=copy.deepcopy(profile);mutate(bad)
        with pytest.raises(ValueError):validate_budget(bad,sig)
    with pytest.raises(ValueError,match='reference'):
        selected_budget(profile,__import__('leapquant').LeapConfig(bits=4),True,True)
    for value in (True,5,0,float('nan')):
        with pytest.raises(ValueError):reference_budget(sig,0,bits=6,precision_bits=value)
    with pytest.raises(ValueError,match='buffer'):reference_budget(sig,0,bits=6,scope='state',precision_bits=6)


def test_existing_saved_schema1_profile_still_loads_precision_free():
    path=Path('leapquant/evidence/qwen35-08b-buffer-budget-policy-smoke.json')
    profile=json.loads(path.read_text())
    result=validate_profile(profile,profile['model'],profile['model_signature'])
    from leapquant.core import LeapConfig
    report=selected_budget(result,LeapConfig(bits=4,window=16,compensators=2),True,True)
    assert report['constrained'] and not report['precision_constrained']
    assert not report['precision']['constrained'] and report['precision']['cap_average_bits'] is None


@torch.inference_mode()
def test_actual_three_linear_hf_layers_fixed_8_6_4_average6_and_buffer_caps():
    from transformers import Qwen3_5ForCausalLM
    from leapquant.core import LeapConfig
    torch.set_num_threads(2)
    config=copy.deepcopy(tiny_model().config);config.num_hidden_layers=4
    config.layer_types=['linear_attention']*3+['full_attention']
    model=Qwen3_5ForCausalLM(config).eval();sig=model_signature(model);layers=measured(sig,windows=(8,16,32))
    for idx,entry in layers.items():
        desired=(8,6,4)[int(idx)];window=(32,8,8)[int(idx)]
        for c in entry['candidates']:
            c['output_relative_mse']=float((c['bits']!=desired)+(c['window']!=window))
    profile=profile_for(sig,layers,6)
    assert [profile['layers'][str(i)]['bits'] for i in range(3)]==[8,6,4]
    assert [profile['layers'][str(i)]['window'] for i in range(3)]==[32,8,8]
    base=LeapConfig(bits=6,window=16,compensators=0);ids=(torch.arange(72)%97).reshape(1,-1)
    for windows,bits in itertools.product((False,True),repeat=2):
        resolved=resolve_policy(base,sig['linear_layers'],profile,windows,bits)
        report=selected_budget(profile,base,windows,bits)
        assert report['used_bytes']<=report['limit_bytes'] and report['precision']['weighted_average_bits']<=6
        logits,info,_,_=run(model,ids,resolved);assert torch.isfinite(logits).all()
        for idx,entry in info.items():
            c=resolved[int(idx)]
            assert all(e['bits']==c.bits and e['completed_window']==e['next_window']==c.window for e in entry['events'])


def test_cli_three_budget_sweep_captures_model_once_and_emits_distinct_profiles(tmp_path,monkeypatch):
    import scripts.calibrate_leapquant as cli
    torch.set_num_threads(2);model=tiny_model();count=[]
    hook=model.register_forward_pre_hook(lambda *args:count.append(1))
    def load(args,role):
        args.resolved_revision=f'seed:{args.seed}';args.corpus=None;args.cases=None
        return model,torch.arange(40).reshape(1,-1)
    monkeypatch.setattr(cli,'load',load)
    output=tmp_path/'sweep.json'
    monkeypatch.setattr(sys,'argv',['calibrate','--tiny','--max-tokens','40','--candidate-bits','4',
        '--candidate-windows','8','--compensators','0','--precision-budget-bits','4','6','8','--output',str(output)])
    cli.main();hook.remove()
    assert len(count)==80  # Native + unquantized trace capture, not repeated per precision cap.
    index=json.loads(output.read_text())
    assert index['kind']=='leapquant-precision-budget-sweep' and index['measurement_passes']==1
    profiles=[json.loads(Path(entry['path']).read_text()) for entry in index['profiles']]
    assert [p['budget']['precision']['cap_average_bits'] for p in profiles]==[4,6,8]
    assert [e['evaluation_bits'] for e in index['profiles']]==[4,6,8]
    for idx in profiles[0]['layers']:
        assert all(p['layers'][idx]['candidates']==profiles[0]['layers'][idx]['candidates'] for p in profiles)
        assert len(profiles[0]['layers'][idx]['candidates'])==6  # All refs measured in union3bits x2windows.
    for profile in profiles:assert validate_budget(profile,profile['model_signature'])
    with pytest.raises(ValueError,match='sweep index'):
        read_profile(output,profiles[0]['model'],profiles[0]['model_signature'])


def test_dual_cli_conflicting_legacy_flags_rejected(tmp_path):
    base=[sys.executable,'scripts/calibrate_leapquant.py','--tiny','--max-tokens','40','--output',str(tmp_path/'p.json')]
    for extra,message in ((['--budget-bits','4'],'legacy buffer-only'),
        (['--budget-scope','state'],'independent'),
        (['--no-precision-budget','--precision-budget-bits','4'],'cannot be combined')):
        result=subprocess.run(base+extra,capture_output=True,text=True)
        assert result.returncode!=0 and message.casefold() in result.stderr.casefold()
