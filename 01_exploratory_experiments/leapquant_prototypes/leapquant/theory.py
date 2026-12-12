"""PDF Eq.22-inspired calibrated proxy, not a certified error bound.

HF stores [batch,head,key,value], the transpose of the PDF convention. Gates in
Qwen3.5 GDN are head-wise and broadcast to key channels. Mixing by the delta rule
means this channel-wise gate proxy is heuristic even with exact noise estimates.
"""
import math
import torch
from .core import compress

ASSUMPTIONS=[
 'Quantization-noise independence and zero mean are unverified; deterministic quantization may violate them.',
 'Geometric mean gates are empirical effective rates, not certified uniform contraction bounds.',
 'GDN delta updates mix key channels; gate-only per-channel denominators are a heuristic.',
 'Observed scaled-query norms do not certify the query-norm condition on future inputs.',
 'Anti-swamping uses the measured layer Frobenius signal/noise ratio of Eq20, not a fitted c/gamma law or a proof of incoherence; per-channel SNR is diagnostic only.',
 'Score is absolute channel state-error energy proxy, not empirical relative output MSE or benchmark accuracy.'
]


def _matrix(value,shape,name,nonnegative=False):
    if not isinstance(value,list) or len(value)!=shape[0]:raise ValueError(f'Invalid theoretical {name} shape')
    result=[]
    for row in value:
        if not isinstance(row,list) or len(row)!=shape[1]:raise ValueError(f'Invalid theoretical {name} shape')
        for x in row:
            if type(x) not in (int,float) or not math.isfinite(x) or (nonnegative and x<0):
                raise ValueError(f'Theoretical {name} must be finite'+(' and nonnegative' if nonnegative else ''))
        result.append(row)
    return result


def validate_estimates(estimates,shape=None):
    if not isinstance(estimates,dict) or type(estimates.get('schema_version')) is not int or estimates.get('schema_version')!=1:raise ValueError('Missing/unsupported theoretical estimates')
    actual=estimates.get('channel_shape')
    if not isinstance(actual,list) or len(actual)!=2 or any(type(x) is not int or x<1 for x in actual):raise ValueError('Invalid theoretical channel shape')
    if shape is not None and actual!=list(shape):raise ValueError('Theoretical channel shape differs from model')
    gates=_matrix(estimates.get('mean_log_alpha'),actual,'mean_log_alpha')
    if any(x>0 for row in gates for x in row):raise ValueError('Theoretical gates must be non-amplifying')
    rho=_matrix(estimates.get('rho_eff'),actual,'rho_eff',True)
    if rho!=[[math.exp(x) for x in row] for row in gates]:raise ValueError('Theoretical rho_eff differs from saved mean log gates')
    for name in ('noise_by_bits','window_signal_energy'):
        if not isinstance(estimates.get(name),dict) or not estimates[name]:raise ValueError(f'Missing theoretical {name}')
        for key,value in estimates[name].items():
            if not isinstance(key,str) or not key.isdigit() or int(key)<1 or (name=='noise_by_bits' and key not in ('4','6','8')):
                raise ValueError(f'Invalid theoretical {name} key')
            _matrix(value,actual,name,True)
    if type(estimates.get('noise_samples')) is not int or estimates['noise_samples']<1:raise ValueError('Missing theoretical exact-state noise samples')
    sequences=estimates.get('sequence_lengths')
    if not isinstance(sequences,list) or not sequences:raise ValueError('Missing theoretical independent-sequence coverage')
    if any(not isinstance(s,dict) or not isinstance(s.get('id'),str) or type(s.get('tokens')) is not int or s['tokens']<1 for s in sequences):
        raise ValueError('Invalid theoretical sequence coverage')
    windows=[int(p) for p in estimates['window_signal_energy']]
    expected_counts={str(p):sum(s['tokens']//p for s in sequences) for p in windows}
    if any(s['tokens']<=2*p for s in sequences for p in windows):raise ValueError('Theoretical window coverage requires >2*p per sequence')
    if estimates.get('window_samples')!=expected_counts or any(x<1 for x in expected_counts.values()):
        raise ValueError('Theoretical window sample counts do not match sequence coverage')
    expected_positions=[dict(id=s['id'],token=t) for s in sequences for t in range(1,s['tokens']+1) if any(t%p==0 for p in windows)]
    if estimates.get('noise_positions')!=expected_positions or estimates['noise_samples']!=len(expected_positions):
        raise ValueError('Theoretical noise sample positions/counts do not match common boundary union')
    if estimates.get('tokens')!=sum(s['tokens'] for s in sequences):raise ValueError('Theoretical token count differs from sequence coverage')
    return estimates


def candidate_metrics(estimates,bits,window,min_snr):
    if type(min_snr) not in (float,int) or not math.isfinite(min_snr) or min_snr<=0:raise ValueError('theory-min-snr must be positive and finite')
    validate_estimates(estimates)
    if str(bits) not in estimates['noise_by_bits'] or str(window) not in estimates['window_signal_energy']:
        raise ValueError('Theoretical candidate lacks exact-state noise or window-signal measurements')
    terms=[];ratios=[];flags=[];contracting=True;overflow=0;zero_noise=0
    for gates,noise,signal in zip(estimates['mean_log_alpha'],estimates['noise_by_bits'][str(bits)],estimates['window_signal_energy'][str(window)]):
        row=[];ratio_row=[];feasible_row=[]
        for log_alpha,sigma,energy in zip(gates,noise,signal):
            denominator=-math.expm1(2*window*log_alpha)
            if denominator<=0:
                contracting=False;row.append(None)
            else:row.append(sigma/denominator)
            ratio=energy/sigma if sigma else None
            if ratio is not None and not math.isfinite(ratio):ratio=None;overflow+=1
            if not sigma:zero_noise+=1
            ratio_row.append(ratio)
            feasible_row.append(energy>=min_snr*sigma)
        terms.extend(row);ratios.append(ratio_row);flags.append(feasible_row)
    total_signal=math.fsum(x for row in estimates['window_signal_energy'][str(window)] for x in row)
    total_noise=math.fsum(x for row in estimates['noise_by_bits'][str(bits)] for x in row)
    snr_ok=total_signal>=min_snr*total_noise
    layer_snr=total_signal/total_noise if total_noise else None
    layer_overflow=layer_snr is not None and not math.isfinite(layer_snr)
    if layer_overflow:layer_snr=None
    score=math.fsum(terms) if contracting else None
    if score is not None and not math.isfinite(score):raise ValueError('Nonfinite theoretical score')
    finite=[x for row in ratios for x in row if x is not None]
    return dict(score=score,score_units='absolute channel state-error energy proxy',feasible=contracting and snr_ok,
        contracting_gate_estimate=contracting,anti_swamping_pass=snr_ok,min_snr_threshold=float(min_snr),
        layer_snr=layer_snr,layer_snr_overflow=layer_overflow,layer_signal_energy=total_signal,layer_noise_energy=total_noise,
        checked_condition='Eq20 layer Frobenius signal/noise: sum channel signal >= threshold * sum channel noise; per-channel SNR does not constrain feasibility',
        observed_min_snr=min(finite) if finite else None,
        channel_count=sum(len(row) for row in flags),anti_swamping_fail_channels=sum(not x for row in flags for x in row),
        zero_noise_channels=zero_noise,snr_overflow_channels=overflow,
        zero_noise_convention='zero measured noise passes SNR; its ratio is null, not infinity; applies to aggregate and channel diagnostics',
        rejection_reason=None if contracting and snr_ok else 'noncontracting gate estimate' if not contracting else 'measured layer Frobenius anti-swamping SNR below threshold')


@torch.inference_mode()
def estimate_layer(sequences,bits,windows,rank,*,compressor=compress,
                   quantizer_format='symmetric-row-smoothed-svd-fp32-v1',initial_states=None):
    """One exact trajectory per example. Noise sampled on a common boundary union.

    Signal = exact final state minus full homogeneous GDN propagation from window
    start. That homogeneous path includes BOTH gate decay and delta-rule erasure.
    """
    from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import compress as native_compress, FORMAT
    if (compressor, quantizer_format) not in ((compress,'symmetric-row-smoothed-svd-fp32-v1'),(native_compress,FORMAT)):
        raise ValueError('Compressor callable and quantizer identity must match exactly')
    if not sequences:raise ValueError('Theoretical calibration needs independent input sequences')
    eligible=[p for p in windows if all(len(trace)>2*p for _,trace in sequences)]
    if not eligible:raise ValueError('Theoretical calibration needs >2*p tokens per example')
    first=sequences[0][1][0]
    shape=first[1].shape
    if len(shape)!=3 or shape[0]!=1:raise ValueError('Theoretical calibration supports batch=1')
    heads,dk=shape[1:];dv=first[2].shape[-1]
    gate_sum=torch.zeros((heads,dk),dtype=torch.float64)
    noise={b:torch.zeros((heads,dk),dtype=torch.float64) for b in bits}
    signal={p:torch.zeros((heads,dk),dtype=torch.float64) for p in eligible}
    counts={p:0 for p in eligible};noise_positions=[];steps=0;noise_samples=0
    min_key=math.inf;max_key=0.;max_query=0.
    for identity,trace in sequences:
        state=(initial_states[identity].detach().cpu().float().clone() if initial_states is not None
               else torch.zeros((1,heads,dk,dv),dtype=torch.float32))
        if state.shape != (1,heads,dk,dv):raise ValueError('Invalid initial theoretical state')
        homogeneous={p:state.clone() for p in eligible}
        for t,(q,k,v,g,beta) in enumerate(trace):
            if (q.shape!=shape or k.shape!=shape or v.shape!=(1,heads,dv) or g.shape!=(1,heads) or beta.shape!=(1,heads)):
                raise ValueError('Theoretical trace shape mismatch')
            if not all(bool(torch.isfinite(x).all()) for x in (q,k,v,g,beta)):raise ValueError('Theoretical traces must be finite')
            key_norm=k.double().square().sum(-1).sqrt()
            if compressor is native_compress:
                # Native BF16 normalization can round above unit norm. Preserve
                # those exact runtime inputs and check the actual erasure spectrum:
                # ||I-beta kk^T||_2 <=1 iff 0 <= beta*||k||^2 <=2.
                if bool((beta.double()*key_norm.square()>2).any()):
                    raise ValueError('Native theoretical trace has expansive delta erasure: beta*||k||^2 >2')
            elif bool((key_norm>1.0001).any()):raise ValueError('Theoretical calibration requires epsilon-L2-normalized keys (norm <=1)')
            if bool((beta<0).any()) or bool((beta>=2).any()):raise ValueError('Theoretical beta must be in [0,2)')
            if bool((g>0).any()):raise ValueError('Theoretical log gates must be <=0')
            min_key=min(min_key,float(key_norm.min()));max_key=max(max_key,float(key_norm.max()))
            max_query=max(max_query,float(q.double().square().sum(-1).sqrt().max()))
            gate_sum+=g[0].double()[:,None].expand(heads,dk);steps+=1
            decay=g.exp()[...,None,None]
            def propagate(s):
                decayed=s*decay
                return decayed-k.unsqueeze(-1)*(beta.unsqueeze(-1)*(decayed*k.unsqueeze(-1)).sum(-2)).unsqueeze(-2)
            decayed=state*decay
            delta=(v-(decayed*k.unsqueeze(-1)).sum(-2))*beta.unsqueeze(-1)
            if compressor is native_compress:
                from benchmark_artifacts.qwen35_leapquant_tinybench.state_adapter import dense_update
                state=dense_update(state,k,v,g,beta)
            else:
                state=decayed+k.unsqueeze(-1)*delta.unsqueeze(-2)
            for p in eligible:
                homogeneous[p]=propagate(homogeneous[p])
                if (t+1)%p==0:
                    signal[p]+=(state-homogeneous[p])[0].double().square().sum(-1)
                    counts[p]+=1;homogeneous[p]=state.clone()
            if any((t+1)%p==0 for p in eligible):
                noise_samples+=1;noise_positions.append(dict(id=identity,token=t+1))
                for b in bits:
                    eta=compressor(state,b,rank).restore()-state
                    noise[b]+=eta[0].double().square().sum(-1)
    mean=(gate_sum/steps).tolist()
    estimates=dict(schema_version=1,channel_shape=[heads,dk],mean_log_alpha=mean,
        rho_eff=[[math.exp(x) for x in row] for row in mean],
        noise_by_bits={str(b):(value/noise_samples).tolist() for b,value in noise.items()},
        window_signal_energy={str(p):(value/counts[p]).tolist() for p,value in signal.items()},
        tokens=steps,noise_samples=noise_samples,noise_positions=noise_positions,
        sequence_lengths=[dict(id=identity,tokens=len(trace)) for identity,trace in sequences],
        window_samples={str(p):counts[p] for p in eligible},
        observed_key_norm_min=min_key,observed_key_norm_max=max_key,observed_scaled_query_norm_max=max_query,
        quantizer=dict(format=quantizer_format,compensators=rank,
            error='compress(exact_state,b,rank).restore()-exact_state; sum over value channels, mean over common samples'),
        sampling='union of complete eligible-window boundaries, common exact-state samples for all bits/windows; reset per example',
        signal='S_end - homogeneous FULL GDN propagation(S_start): includes gate and delta erasure; mean complete-window channel energy',
        gate_estimate='exp(mean log alpha), head-wise GDN gate broadcast to key channels',assumptions=ASSUMPTIONS)
    if compressor is native_compress:
        estimates['input_validation']='Actual native normalized inputs, including BF16 roundoff; beta*||k||^2<=2 validates nonexpansive delta erasure. Legacy unit-norm tolerance is unchanged.'
    return validate_estimates(estimates)


def attach_theory(layers,layer_sequences,rank,min_snr=10.0):
    """Attach estimates/candidate metrics IN PLACE; preserve all empirical metrics.

    layer_sequences maps actual layer IDs (int or string) to [(example_id, trace)].
    An existing saved empirical candidate table can be reused with freshly captured
    exact frozen traces; no measured empirical errors or resource costs change.
    """
    for idx,layer in layers.items():
        sequences=layer_sequences.get(idx,layer_sequences.get(int(idx)))
        if sequences is None:raise ValueError(f'Missing exact traces for theoretical layer {idx}')
        eligible=[c for c in layer['candidates'] if c.get('eligible')]
        bits=sorted({c['bits'] for c in eligible});windows=sorted({c['window'] for c in eligible})
        estimates=estimate_layer(sequences,bits,windows,rank)
        layer['theory']=estimates
        for candidate in layer['candidates']:
            candidate['theoretical']=candidate_metrics(estimates,candidate['bits'],candidate['window'],min_snr) if candidate.get('eligible') else None
    return layers


def refresh_theory_candidates(layers,min_snr=10.0):
    """Recompute theory scores/feasibility from saved estimates, without SVD/replay."""
    for layer in layers.values():
        estimates=validate_estimates(layer.get('theory'))
        # Shared-estimate measurements remain intact; update only explanatory assumptions.
        estimates['assumptions']=ASSUMPTIONS
        for candidate in layer['candidates']:
            candidate['theoretical']=candidate_metrics(estimates,candidate['bits'],candidate['window'],min_snr) if candidate.get('eligible') else None
    return layers
