"""CPU/offline synthetic mechanics, never benchmark or theorem evidence."""
import copy
import csv
import json
import shutil
from pathlib import Path

import pytest
import torch

from leapquant.study.config import Config,candidate_pairs,protocol,required_records
from leapquant.study.inventory import error_book_missing,missing_inventory
from leapquant.study.replay import Trace,replay,run_panel,measured_cost,release_trace
from leapquant.study.report import export,export_grid,spearman
from leapquant.study.smoke import smoke,tiny_model,TinyTokenizer
from leapquant.study.runtime import Runtime
from leapquant.study.store import Store,atomic,read
from leapquant.study.suite import Suite,plan


@pytest.fixture(scope='module')
def native_grid(tmp_path_factory):
    torch.set_num_threads(1)
    root=tmp_path_factory.mktemp('synthetic-native-grid')
    result=smoke(root)
    assert 'NOT benchmark' in result['label']
    return root


@pytest.fixture
def grid(native_grid,tmp_path):
    shutil.copytree(native_grid,tmp_path/'run')
    store=Store(tmp_path/'run');state=store.state()
    # Smoke capture paths are retained relative in panel cells; only old smoke records use absolute paths.
    return store,state


def test_grid_config_and_actual_p64_calibration(native_grid):
    store=Store(native_grid);state=store.state();saved=protocol()
    assert candidate_pairs()==[(b,p) for b in (4,6,8) for p in (8,16,32,64)]
    assert saved['theory_grid']==dict(model='9B',books=2,prefill=32,steps=2048,pilot_steps=256)
    assert plan(Config())['counts']==dict(full=3834,half=1917)
    calibration=store.get('calibration/9B/summary')
    for layer in calibration['layers'].values():
        assert {(c['bits'],c['window']) for c in layer['candidates']}==set(candidate_pairs())
        assert all(s['tokens']>128 for s in layer['theory']['sequence_lengths'])
        assert layer['theory']['window_samples']['64']==4
    assert calibration['policies']['U']=={idx:dict(bits=6,window=16) for idx in calibration['layers']}
    for arm in ('J','P','W','E'):
        allocation=calibration['allocations'][arm]
        assert allocation['used_bytes']<=calibration['budget']['limit_bytes']
        assert allocation['precision']['weighted_average_bits']<=6
    assert len(store.get('theory-grid/9B/book-0/summary')['layers'])==36
    assert not state['freeze']  # synthetic endpoint does not claim production completion


@torch.inference_mode()
def test_real_native_p64_crosses_two_flush_boundaries():
    torch.set_num_threads(1);runtime=Runtime(tiny_model(),TinyTokenizer(),'cpu')
    policy={idx:dict(bits=6,window=64) for idx in runtime.signature['linear_layers']}
    with runtime.adapter(policy) as adapter:
        cache=adapter.make_cache();ids=(torch.arange(164)%94+1)[None]
        runtime.model(input_ids=ids[:,:32],past_key_values=cache,use_cache=True,logits_to_keep=1)
        for t in range(133):
            stats=adapter.stats()
            assert stats['decode_steps']==t and stats['quantization_boundaries']==len(policy)*(1+t//64)
            for window in adapter.windows.values():
                assert window.pending==t%64 and window.boundaries==1+t//64
                assert window.boundary.codes.dtype==torch.int8
                assert all(part.dtype==torch.float32 for part in window.buffer)
            if t<132:
                output=runtime.model(input_ids=ids[:,32+t:33+t],past_key_values=cache,use_cache=True,logits_to_keep=1)
                assert torch.isfinite(output.logits).all()
        assert all(layer.recurrent_states is None for layer in adapter.layers.values())


def test_real_capture_all12_exact_energy_and_post_boundary(grid):
    store,state=grid
    for book in range(2):
        assert error_book_missing(store,state,'9B',book,panel='theory-grid')==[]
        summary=store.get(f'theory-grid/9B/book-{book}/summary');rows=summary['layers']
        manifest=read(store.root/summary['manifest'])
        assert summary['source_tokens']==manifest['tokens'][:32+160]
        assert summary['prefill']==32 and summary['steps']==160
        identities={}
        for row in rows:
            curve=[json.loads(line) for line in (store.root/row['curves']).read_text().splitlines()]
            assert [r['step'] for r in curve]==list(range(1,161))
            total=sum(r['state_error'] for r in curve)
            boundary_steps=list(range(row['window'],161,row['window']))
            post=[curve[t-1]['state_error'] for t in boundary_steps]
            assert row['state_squared_error']==pytest.approx(total,rel=1e-14,abs=0)
            assert row['state_error_mean']==pytest.approx(total/160,rel=1e-14,abs=0)
            assert row['post_boundary_count']==160//row['window']
            assert row['post_boundary_state_error_sum']==pytest.approx(sum(post),rel=1e-14,abs=0)
            assert row['post_boundary_state_error_mean']==pytest.approx(sum(post)/len(post),rel=1e-14,abs=0)
            identity=row['identity'];assert identity['panel']=='theory-grid'
            assert identity['manifest']==summary['manifest']
            assert identity['initial_state']==f"{summary['trace']}/initial-{row['layer']}.pt"
            assert identity['prefill']==32 and identity['steps']==160
            assert 'source_tokens' not in row and 'source_tokens' not in identity
            assert 'source_tokens' not in curve[0]['identity']
            identities.setdefault(row['layer'],set()).add((identity['initial_state'],identity['manifest']))
        assert all(len(v)==1 for v in identities.values())
    # A repeated exact initial state must never carry approximate state from another pair/book.
    row=rows[-1];again=replay(Trace(store.root/row['trace'],row['layer'],160),row['bits'],row['window'])
    assert again['state_squared_error']==row['state_squared_error']


@pytest.mark.parametrize('tamper',['missing-record','wrongpair','duplicate','truncated','nonfinite','proxy','tensor','source','initial','relative-reference','summary-json','malformed-layers','wrong-rank','wrong-format','raw-sums','diagnostic-nan','source-prefix','manifest-prefix','initial-evidence'])
def test_exact_inventory_rejects_tampering(grid,tamper):
    store,state=grid;key='theory-grid/9B/book-0/summary';summary=store.get(key);row=summary['layers'][0]
    record=f'theory-grid/9B/book-0/{row["bits"]}-{row["window"]}/layer-{row["layer"]}'
    if tamper=='missing-record':store.path(record).unlink()
    elif tamper=='wrongpair':row['arm']='4:64';atomic(store.path(key),summary)
    elif tamper=='duplicate':summary['layers'].append(dict(row));atomic(store.path(key),summary)
    elif tamper=='truncated':
        path=store.root/row['curves'];path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n')
    elif tamper=='nonfinite':
        path=store.root/row['curves'];path.write_text(path.read_text().replace('"state_error":','"state_error": NaN, "unused":',1))
    elif tamper=='proxy':
        path=store.root/row['curves'];lines=path.read_text().splitlines();first=json.loads(lines[0]);first['calibrated_proxy']*=2;lines[0]=json.dumps(first);path.write_text('\n'.join(lines)+'\n')
    elif tamper=='tensor':
        path=store.root/row['evidence'];value=torch.load(path,weights_only=True);value['innovation_step_8']=torch.zeros(1,1,8,8);torch.save(value,path)
    elif tamper=='source-prefix':summary['source_tokens'][0]+=1;atomic(store.path(key),summary)
    elif tamper=='manifest-prefix':
        path=store.root/summary['manifest'];value=read(path);value['tokens'][0]+=1;atomic(path,value)
    elif tamper=='initial-evidence':
        path=store.root/row['evidence'];value=torch.load(path,weights_only=True);value['initial_error_first_two_heads']+=1;torch.save(value,path)
    elif tamper=='source':summary['source']='wrong';atomic(store.path(key),summary)
    elif tamper=='initial':
        path=store.root/row['trace']/f'initial-{row["layer"]}.pt';value=torch.load(path,weights_only=True);torch.save(value+1,path)
    elif tamper=='summary-json':store.path(key).write_text('{broken')
    elif tamper=='malformed-layers':summary['layers']=None;atomic(store.path(key),summary)
    elif tamper=='wrong-rank':row['rank']=8;atomic(store.path(key),summary)
    elif tamper=='wrong-format':row['format']='incorrect';atomic(store.path(key),summary)
    elif tamper=='raw-sums':row['state_squared_error']*=2;atomic(store.path(key),summary)
    elif tamper=='diagnostic-nan':
        row['centered_adjacent_correlation']=float('nan');store.path(key).write_text(json.dumps(summary))
    else:row['curves']=str(store.root/row['curves']);atomic(store.path(key),summary)
    assert error_book_missing(store,state,'9B',0,panel='theory-grid')
    state.update(freeze=True,tier='half',status='complete');state['resolved'].update(batch_size=4,quality_tasks=[]);store.save(state)
    assert any('theory-grid/' in k for k in missing_inventory(store,state))
    assert export(store)['complete'] is False


def test_resume_after_old_summary_preserves_finished_cells_and_releases_both(grid,monkeypatch):
    import leapquant.study.suite as module
    import leapquant.study.replay as kernel
    store,state=grid
    shutil.rmtree(store.root/'records/theory-grid');shutil.rmtree(store.root/'curves/theory-grid')
    spec=state['scientific']['protocol'];spec['error'].update(primary_books=2,secondary_books=0,steps=160)
    paths=[store.root/'traces'/f'smoke-{i}' for i in range(2)]
    data=dict(tokens={'9B':dict(test=[dict(id=f'synthetic-stream-{i}') for i in range(2)])})
    for i,path in enumerate(paths):store.put(f'capture/9B/test-{i}',dict(path=str(path)))
    config=Config(run_dir=str(store.root));suite=Suite(config,store=store)
    monkeypatch.setattr(suite,'model',lambda *a:pytest.fail('recapture/model forward'))
    monkeypatch.setattr(module,'profile_cells',lambda:[])
    calls=[];original=kernel.replay
    def observed(*args,**kwargs):
        calls.append(kwargs.get('curve_identity'));return original(*args,**kwargs)
    monkeypatch.setattr(kernel,'replay',observed)
    def once(key,fn):
        if store.has(key):return store.get(key)
        if key=='theory-grid/9B/book-0/4-8/layer-2':raise InterruptedError('synthetic crash after old summary and two grid cells')
        result=fn(None);store.put(key,result);return result
    suite.once=once
    with pytest.raises(InterruptedError):suite.diagnostics(data,state)
    assert store.has('error/9B/book-0/summary') and not store.has('theory-grid/9B/book-0/summary')
    assert not read(paths[0]/'manifest.json').get('traces_deleted') and list(paths[0].glob('layer-*.pt'))
    with pytest.raises(ValueError,match='Both'):release_trace(paths[0],store.path('error/9B/book-0/summary'),[store.path('theory-grid/9B/book-0/summary')])
    finished={p:p.read_bytes() for folder in ('records/error','records/theory-grid','curves/9B','curves/theory-grid') for p in (store.root/folder).rglob('*') if p.is_file()}
    calls.clear()
    def resume_once(key,fn):
        if store.has(key):return store.get(key)
        result=fn(None);store.put(key,result);return result
    suite.once=resume_once;suite.diagnostics(data,state)
    assert all(path.read_bytes()==value for path,value in finished.items())
    assert len(calls)==(36-2)+24+36  # remaining first grid, second old panel, second grid
    for i,path in enumerate(paths):
        assert read(path/'manifest.json')['traces_deleted'] and not list(path.glob('layer-*.pt'))
        assert list(path.glob('initial-*.pt')) and read(path/'manifest.json')['tokens']
        assert error_book_missing(store,state,'9B',i)==[]
        assert error_book_missing(store,state,'9B',i,panel='theory-grid')==[]
        old=store.get(f'error/9B/book-{i}/6-16/layer-0');new=store.get(f'theory-grid/9B/book-{i}/6-16/layer-0')
        assert old['initial_state_error']==new['initial_state_error'] and old['state_squared_error']==new['state_squared_error']
        assert new['identity']['capture_identity']['id']==data['tokens']['9B']['test'][i]['id']
        assert old['curves']!=new['curves'] and old['evidence']!=new['evidence']
    before=len(calls);suite.diagnostics(data,state);assert len(calls)==before


def test_pilot_exact_cells_measured_cost_and_missing_refusal(grid):
    store,state=grid;spec=state['scientific']['protocol']['theory_grid'];spec['pilot_steps']=160
    calibration=store.get('calibration/9B/summary');durations={}
    def once(key,fn):
        result=fn(None);store.put(key,result)
        if '/layer-' in key:durations[key]=.25
        return result
    path=store.root/'traces/smoke-0';chunks={p:p.read_bytes() for p in path.glob('*.pt')}
    run_panel(store,state,path,'9B',0,calibration,once,pilot=True)
    assert all(p.read_bytes()==v for p,v in chunks.items())
    expected=36*.25*2
    assert measured_cost(store,state,durations)==expected
    key=next(iter(durations));value=durations.pop(key)
    with pytest.raises(ValueError,match='Missing'):measured_cost(store,state,durations)
    durations[key]=value;store.path(key).unlink()
    with pytest.raises(ValueError,match='Missing'):measured_cost(store,state,durations)


def test_frozen_protocol_legacy_and_scientific_change_rejection(grid,tmp_path):
    store,state=grid;state['scientific']['protocol'].pop('theory_grid');state['scientific']['protocol']['windows']=[8,16,32]
    state.update(freeze=True,tier='half');state['resolved'].update(batch_size=4,quality_tasks=[])
    store.save(state)
    assert not any(k.startswith('theory-grid/') for k in required_records(state))
    assert not any(k.startswith('theory-grid/') for k in missing_inventory(store,state))
    result=export(store);assert result['theory_grid']==dict(rows=[],ranking=[])
    with pytest.raises(ValueError,match='config|protocol|scientific|Configuration'):store.configure(Config(run_dir=str(store.root)))


def test_exports_ties_zeros_coverage_and_plot_numeric_cells(grid):
    store,state=grid;dest=store.root/'exports';result=export_grid(store,state,dest,state['label'])
    assert len(result['rows'])==72 and len(result['ranking'])==6
    assert all(r['covered']==12 and r['expected']==12 for r in result['ranking'])
    assert spearman([1,1,2,3],[2,2,4,6])==(1.,None)
    assert spearman([1,1],[2,3])==(None,'constant')
    assert spearman([1,float('nan')],[2,3])==(None,'nonfinite')
    import xml.etree.ElementTree as ET
    root=ET.parse(dest/'theory-grid.svg').getroot();cells=[n for n in root if 'data-value' in n.attrib]
    assert len(cells)==48
    for cell in cells:
        a=cell.attrib;rows=[r for r in result['rows'] if r['book']==int(a['data-book']) and r['bits']==int(a['data-bits']) and r['window']==int(a['data-window'])]
        field='calibrated_score' if a['data-quantity']=='predicted' else 'post_boundary_state_error_mean'
        assert float(a['data-value'])==sum(r[field] for r in rows)
    first=store.get('theory-grid/9B/book-0/summary')['layers'][0]
    (store.root/first['curves']).unlink()
    partial=export_grid(store,state,dest,state['label'])
    assert next(r for r in partial['ranking'] if r['book']==0 and r['layer']=='0')['reason']=='partial'
    assert 'data-value="None"' in (dest/'theory-grid.svg').read_text()
    assert len(list(csv.DictReader((dest/'theory-grid.csv').open())))==71


def test_zero_proxy_is_null_with_reason(tmp_path):
    from test_study_replay import capture_fixture
    from leapquant.study.replay import calibrate_measurements
    store=Store(tmp_path);state=store.configure(Config(run_dir=str(tmp_path)))
    state['label']='Synthetic zero-proxy mechanics; NOT benchmark results'
    state['scientific']['protocol']['theory_grid'].update(books=1,steps=160)
    state['resolved'].update(policies={'9B':{}},inputs=dict(test={'9B':['synthetic-numerical']}))
    path=tmp_path/'trace';geometry=capture_fixture(path,length=160)
    layers=calibrate_measurements([path],geometry)
    for layer in layers.values():
        for bits in ('4','6','8'):layer['theory']['noise_by_bits'][bits]=[[0.]*8 for _ in range(2)]
    calibration=dict(layers=layers)
    store.put('geometry/9B',dict(signature=geometry));store.put('calibration/9B/summary',calibration)
    def once(key,fn):
        result=fn(None);store.put(key,result);return result
    run_panel(store,state,path,'9B',0,calibration,once)
    assert not error_book_missing(store,state,'9B',0,panel='theory-grid')
    dest=tmp_path/'exports';dest.mkdir()
    result=export_grid(store,state,dest,state['label'])
    assert len(result['rows'])==36
    for row in result['rows']:
        assert row['calibrated_score']==0 and row['proxy_ratio_mean'] is None and row['proxy_ratio_reason']=='zero proxy'
        assert row['post_energy_to_proxy'] is None and row['ratio_reason']=='zero proxy'
    assert all(r['spearman'] is None and r['reason']=='constant' for r in result['ranking'])
    assert 'data-quantity="predicted" data-value="0.0"' in (dest/'theory-grid.svg').read_text()


def test_completed_smoke_resume_model_free_and_byte_preserving(grid,monkeypatch):
    import leapquant.study.smoke as module
    store,state=grid
    # The copied fixture retains its original configured run directory.
    state['scientific']['config']['run_dir']=str(store.root);store.save(state)
    before={p:p.read_bytes() for p in store.root.rglob('*') if p.is_file()}
    monkeypatch.setattr(module,'tiny_model',lambda:pytest.fail('cached smoke rebuilt model'))
    smoke(store.root)
    assert all(p.read_bytes()==value for p,value in before.items())


@pytest.mark.parametrize('field',['windows','steps'])
def test_completed_smoke_rejects_scientific_change(grid,monkeypatch,field):
    import leapquant.study.smoke as module
    store,state=grid;state['scientific']['config']['run_dir']=str(store.root)
    if field=='windows':state['scientific']['protocol']['windows']=[8,16,32]
    else:state['scientific']['protocol']['theory_grid']['steps']=80
    store.save(state)
    monkeypatch.setattr(module,'tiny_model',lambda:pytest.fail('invalid smoke rebuilt model'))
    with pytest.raises(ValueError,match='scientific configuration'):smoke(store.root)


def test_inventory_memoizes_initial_compressor_per_layer_bits(grid,monkeypatch):
    import benchmark_artifacts.qwen35_leapquant_tinybench.compress_state as module
    store,state=grid;original=module.compress;calls=[]
    def observed(initial,bits,rank):
        calls.append(bits);return original(initial,bits,rank)
    monkeypatch.setattr(module,'compress',observed)
    assert error_book_missing(store,state,'9B',0,panel='theory-grid')==[]
    assert sorted(calls)==[4]*3+[6]*3+[8]*3
