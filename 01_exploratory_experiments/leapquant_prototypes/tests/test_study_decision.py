"""Synthetic scheduler-mechanics fakes only; no model/evaluator or benchmark evidence."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json

import pytest

from test_study_protocol import inputs
from leapquant.study.config import Config, ARMS, MODELS
from leapquant.study.store import Store, atomic
from leapquant.study.suite import Suite
from leapquant.study.__main__ import main


class MainInterrupted(RuntimeError):
    pass


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Fake only external/preparation work; retain real lifecycle, validation and reports."""
    import leapquant.study.suite as module
    import leapquant.study.source as source
    from benchmark_artifacts.qwen35_leapquant_tinybench.compress_state import FORMAT
    now = [1_000_000.]
    config = Config(run_dir=str(tmp_path/'run'), inputs=str(tmp_path/'inputs.json'),
                    device='cpu', available_hours=1, reserve_hours=0,
                    deadline=datetime.fromtimestamp(now[0]+10000, timezone.utc).isoformat())
    data = inputs()
    data['sources']['tokenizers'] = {m:dict(identifier=config.models[m].identifier,
        revision=config.models[m].revision) for m in MODELS}
    atomic(config.inputs, data)
    store = Store(config.run_dir, clock=lambda:now[0])
    calls = []
    costs = dict(full=200., half=100.)
    delay = [0.]

    class MechanicsEvaluator:
        def __init__(self, *args, **kwargs):calls.append('evaluator')
        def reconcile(self):calls.append('reconcile')
        def preflight(self, *args):
            calls.append('preflight');now[0] += delay[0]
            return dict(label='scheduler-mechanics fake isolation')

    def initial(self, data, state):
        calls.append('initial')
        state['resolved'].update(batch_size=4, policies={})
        for model in MODELS:
            policies = {arm:None for arm in ARMS[model]}
            self.store.put(f'calibration/{model}/summary', dict(format=FORMAT, rank=6,
                policies=policies, allocations={}, budget={}, U_diagnostics={},
                label='scheduler-mechanics fake calibration; no scientific evidence'))
            state['resolved']['policies'][model] = policies
        self.store.save(state)

    def estimate(self, *args):
        calls.append('estimate')
        return dict(seconds=dict(costs), components={},
                    assumptions=['Deterministic scheduler-mechanics fake timing; NOT benchmark evidence'])

    def stop_main(self, data, state):
        calls.append('quality')
        # Read the persisted replacement, not just the in-memory candidate.
        saved = self.store.state()
        assert saved == state and saved['freeze']
        assert saved['operator_selection']['tier'] == saved['tier']
        assert saved['resolved']['quality_tasks']
        raise MainInterrupted('deliberate main interruption')

    monkeypatch.setattr(module, 'Evaluator', MechanicsEvaluator)
    monkeypatch.setattr(source, 'execution_identity', lambda *args:calls.append('source'))
    monkeypatch.setattr(Suite, 'initial_stages', initial)
    monkeypatch.setattr(Suite, 'grader_probes', lambda *args:calls.append('probes'))
    monkeypatch.setattr(Suite, 'grading_forecast', lambda *args:calls.append('grading-forecast'))
    monkeypatch.setattr(Suite, 'estimate', estimate)
    monkeypatch.setattr(Suite, 'quality', stop_main)
    monkeypatch.setattr(Suite, 'diagnostics', lambda *args:pytest.fail('diagnostics started'))
    monkeypatch.setattr(Suite, 'model', lambda *args:pytest.fail('real model entered'))
    # CLI uses the same durable store and deterministic clock, through its public parser.
    import leapquant.study.__main__ as cli
    monkeypatch.setattr(cli, 'Store', lambda *args:store)
    monkeypatch.setattr(module, 'Store', lambda *args:store)
    path = tmp_path/'config.json'
    atomic(path, asdict(config))
    class Rig:
        def suite(self, cfg=None):return Suite(cfg or config, store=store)
        def cli(self, command, *extra):return main([command, '--config', str(path), *extra])
    r = Rig()
    r.config, r.store, r.calls, r.now = config, store, calls, now
    r.costs, r.delay, r.path = costs, delay, path
    return r


def raw_record(r):
    # Incomplete inventory is intentional; no manufactured scientific completion.
    key = 'quality/9B/F/math/batch-0000'
    r.store.put(key, dict(rows=[], generated_tokens=0, generation_seconds=0,
                         label='scheduler-mechanics fake raw record'))
    return r.store.path(key), r.store.path(key).read_bytes()


@pytest.mark.parametrize('prepare_only', [True, False])
def test_fresh_preparation_and_pending_restart(rig, prepare_only):
    r = rig
    result = r.suite().run(prepare_only=prepare_only)
    state = r.store.state()
    assert result['status'] == 'awaiting-decision' and not result['complete']
    assert state['tier'] is None and not state['freeze'] and state['decision_pending']
    assert 'operator_selection' not in state and 'quality_tasks' not in state['resolved']
    assert state['admission']['generation_counts'] == dict(full=3834, half=1917)
    assert state['admission']['recommendation'] == 'full'
    assert r.calls.count('initial') == r.calls.count('estimate') == r.calls.count('probes') == 1
    assert 'quality' not in r.calls
    path, before = raw_record(r)
    r.calls.clear()
    assert r.suite().run()['status'] == 'awaiting-decision'
    assert r.suite().run(prepare_only=True)['status'] == 'awaiting-decision'
    assert not r.calls and path.read_bytes() == before


@pytest.mark.parametrize('command', ['prepare', 'run'])
def test_public_cli_preparation_and_pending(rig, capsys, command):
    r = rig
    for attempt in range(2):
        assert r.cli(command) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['complete'] is False and result['recommendation'] == 'full'
        assert result['tier'] is None and result['decision_pending']
        if attempt == 0:
            assert r.calls.count('initial') == 1
            path, before = raw_record(r);r.calls.clear()
    assert not r.calls and path.read_bytes() == before


@pytest.mark.parametrize('tier', ['full', 'half'])
def test_premature_approval(rig, tier):
    with pytest.raises(ValueError, match='Advance approval'):
        rig.suite().run(tier=tier)
    assert not rig.calls and not rig.store.state()['freeze']


@pytest.mark.parametrize('tier,count', [('full', 3834), ('half', 1917)])
def test_atomic_approval_resume_and_tier_conflicts(rig, tier, count):
    r = rig
    r.suite().run()
    assert r.store.admission()['current']['recommendation'] == 'full'
    path, before = raw_record(r)
    with pytest.raises(MainInterrupted):r.suite().run(tier=tier)
    state = r.store.state()
    selection = state['operator_selection']
    assert len(state['resolved']['quality_tasks']) == count
    assert selection['forecast']['current']['fits'][tier]
    for chosen in (None, tier):
        with pytest.raises(MainInterrupted):r.suite().run(tier=chosen)
        assert r.store.state()['operator_selection'] == selection
        assert path.read_bytes() == before
    assert r.calls.count('initial') == r.calls.count('estimate') == r.calls.count('probes') == 1
    opposite = 'half' if tier == 'full' else 'full'
    for status in ('incomplete', 'complete'):
        state = r.store.state();state['status'] = status;r.store.save(state)
        r.calls.clear()
        with pytest.raises(ValueError, match='conflicts'):r.suite().run(tier=opposite)
        assert not r.calls
    assert r.calls.count('initial') == 0


@pytest.mark.parametrize('corruption', ['missing', 'tier', 'forecast', 'invalid_forecast', 'invalid_current'])
def test_invalid_frozen_approval_rejected_before_external_work(rig, corruption):
    r = rig;r.suite().run()
    with pytest.raises(MainInterrupted):r.suite().run(tier='half')
    state = r.store.state()
    if corruption == 'missing':state.pop('operator_selection')
    elif corruption == 'tier':state['operator_selection']['tier'] = 'full'
    elif corruption == 'forecast':state['operator_selection']['forecast'].pop('required_seconds')
    elif corruption == 'invalid_forecast':state['operator_selection']['forecast'] = None
    else:state['operator_selection']['forecast']['current'] = None
    r.store.save(state);r.calls.clear()
    with pytest.raises(ValueError, match='approval'):r.suite().run()
    assert not r.calls


@pytest.mark.parametrize('stage', ['fresh', 'ready', 'frozen'])
def test_prepare_cannot_start_main_or_accept_tier(rig, stage):
    r = rig
    if stage != 'fresh':r.suite().run()
    if stage == 'frozen':
        with pytest.raises(MainInterrupted):r.suite().run(tier='full')
    r.calls.clear()
    with pytest.raises(ValueError, match='[Pp]repar'):r.suite().run(prepare_only=True, tier='full')
    if stage == 'frozen':
        with pytest.raises(ValueError, match='Preparation'):r.suite().run(prepare_only=True)
    assert not r.calls


def test_neither_fits_cli_exit_and_selected_nonfitting_no_substitution(rig, capsys):
    r = rig;r.costs.update(full=4000., half=3500.)
    assert r.cli('run') == 3
    assert json.loads(capsys.readouterr().out)['status'] == 'insufficient-budget'
    assert not r.store.state()['freeze']
    r.calls.clear()
    with pytest.raises(ValueError, match='does not fit'):r.suite().run(tier='half')
    assert not r.calls


def test_selected_full_does_not_substitute_half(rig):
    r = rig;r.costs.update(full=4000., half=100.)
    r.suite().run();r.calls.clear()
    assert r.store.admission()['current']['recommendation'] == 'half'
    with pytest.raises(ValueError, match='does not fit'):r.suite().run(tier='full')
    assert not r.calls and r.store.state()['tier'] is None


def test_pause_deadline_and_explicit_cumulative_extension(rig):
    r = rig;r.suite().run()
    spent = r.store.spending()
    r.now[0] += 10001
    assert r.store.admission()['current']['remaining_seconds'] == 0
    assert r.suite().run()['status'] == 'insufficient-budget'
    assert r.store.spending() == spent
    extended = replace(r.config, available_hours=2,
        deadline=datetime.fromtimestamp(r.now[0]+10000, timezone.utc).isoformat())
    r.calls.clear()
    with pytest.raises(ValueError, match='explicit'):r.suite(extended).run()
    assert r.suite(extended).run(extend=True)['status'] == 'awaiting-decision'
    assert not r.calls and r.store.spending() == spent
    with pytest.raises(MainInterrupted):r.suite(extended).run(tier='half')
    assert 'initial' not in r.calls and 'probes' not in r.calls and 'estimate' not in r.calls


def test_fit_rechecked_after_approval_preflight(rig):
    r = rig;r.suite().run();r.delay[0] = 3400
    with pytest.raises(ValueError, match='no longer fits'):r.suite().run(tier='full')
    state = r.store.state()
    assert not state['freeze'] and state['tier'] is None and 'operator_selection' not in state
    assert 'quality' not in r.calls


@pytest.mark.parametrize('legacy', [False, 'pending', 'frozen'])
def test_provider_free_cli_status_report_including_legacy_admission(rig, capsys, legacy):
    r = rig;r.suite().run()
    if legacy:
        if legacy == 'frozen':
            with pytest.raises(MainInterrupted):r.suite().run(tier='full')
        state = r.store.state()
        state.pop('preparation_completed_at');state.pop('decision_pending')
        state.pop('operator_selection', None)
        state['admission'] = dict(seconds=dict(full=200., half=100.), components={},
                                  remaining_seconds=3600., tier='full')
        r.store.save(state)
    before = (r.store.root/'state.json').read_bytes()
    path, raw = raw_record(r);r.calls.clear()
    for command in ('status', 'report'):
        assert r.cli(command) == 0
        result = json.loads(capsys.readouterr().out)
        assert not result['complete']
        if legacy and command == 'status':
            assert result['admission']['support'] == 'legacy-read-only'
            assert result['operator_selection'] is None
    assert not r.calls and path.read_bytes() == raw
    assert (r.store.root/'state.json').read_bytes() == before
    decision = (r.store.root/'exports/decision.md').read_text()
    if legacy:
        assert 'legacy' in decision.lower()
        with pytest.raises(ValueError, match='Legacy admission' if legacy == 'frozen' else 'Advance approval'):
            r.suite().run(tier='full')
        with pytest.raises(ValueError, match='Legacy admission'):r.suite().run()
        assert not r.calls
    else:assert '| full | 3834 |' in decision
