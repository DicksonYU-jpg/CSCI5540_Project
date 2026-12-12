"""Input transport only: no reference, generated code, or grading harness execution."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

from leapquant.study.config import Config, Model
from leapquant.study.store import atomic, read
from leapquant.study.tasks import (
    MBPP_FLOAT_TAG, MBPP_INPUT_ENCODING, encode_mbpp_problem, prepare,
    validate_code_problem, validate_inputs,
)


_spec = importlib.util.spec_from_file_location(
    'study_input_decoder', Path(__file__).resolve().parents[1] / 'docs/evaluator/evaluator.py')
_evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_evaluator)
decode_problem_inputs = _evaluator.decode_problem_inputs


def problem(identity='Mbpp/404', **changes):
    return dict(task_id=identity, prompt='Input transport fixture',
                canonical_solution='REFERENCE TEXT NEVER EXECUTED', entry_point='f',
                atol=0., base_input=[[1]], plus_input=[[2]], **changes)


def assert_same(actual, expected):
    assert type(actual) is type(expected), (type(actual), type(expected))
    if isinstance(expected, float) and math.isnan(expected):
        assert math.isnan(actual)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):assert_same(a, b)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:assert_same(actual[key], expected[key])
    else:
        assert actual == expected


@pytest.mark.parametrize('identity', ['Mbpp/124', 'Mbpp/580', 'Mbpp/615', 'Mbpp/791'])
def test_official_outer_tuple_roundtrip(identity, tmp_path):
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    raw = [['1.5', '(2+3j)']] if identity == 'Mbpp/124' else [[[1, [2, 3]], 4]]
    original = problem(identity)
    for field in ('base_input', 'plus_input'):
        original[field] = mbpp_deserialize_inputs(identity, copy.deepcopy(raw))
        assert isinstance(original[field][0], tuple)
    encoded = encode_mbpp_problem(original)
    validate_code_problem(identity, encoded)
    assert isinstance(encoded['base_input'][0], list)
    atomic(tmp_path/'tuple.json', encoded)
    restored = decode_problem_inputs(read(tmp_path/'tuple.json'))
    for field in ('base_input', 'plus_input'):assert_same(restored[field], original[field])


def test_nested_nonfinite_strict_json_and_literal_values(tmp_path):
    original = problem()
    original['base_input'] = [[None, True, 7, -0., 'nan', '+inf', '-inf',
                               {'ordinary': [float('nan'), float('inf'), float('-inf'), 3.25],
                                'literal': {'kind': 'nan'}}]]
    before = copy.deepcopy(original)
    encoded = encode_mbpp_problem(original)
    assert encoded['input_encoding'] == MBPP_INPUT_ENCODING
    assert encoded['base_input'][0][7]['ordinary'][:3] == [
        {MBPP_FLOAT_TAG: tag} for tag in ('nan', '+inf', '-inf')]
    json.dumps(encoded, allow_nan=False)
    validate_code_problem(original['task_id'], encoded)
    atomic(tmp_path/'encoded.json', encoded)
    restored = decode_problem_inputs(read(tmp_path/'encoded.json'))
    for field in ('base_input', 'plus_input'):assert_same(restored[field], original[field])
    assert math.copysign(1., restored['base_input'][0][3]) == -1.
    assert_same(original, before)
    for value in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError):atomic(tmp_path/'unrelated.json', {'unrelated': value})


@pytest.mark.parametrize('empty_plus', [[], {}])
def test_finite_legacy_and_empty_plus(empty_plus):
    item = problem()
    item['plus_input'] = empty_plus
    validate_code_problem(item['task_id'], item)
    assert_same(decode_problem_inputs(item), item)
    encoded = encode_mbpp_problem(item)
    assert_same(decode_problem_inputs(encoded)['plus_input'], empty_plus)
    assert item['base_input'] == [[1]]


@pytest.mark.parametrize('field,value', [
    ('base_input', []), ('base_input', None), ('base_input', [1]),
    ('base_input', [(1,)]), ('plus_input', None), ('plus_input', [1]),
    ('plus_input', [(1,)]), ('plus_input', '[]'), ('plus_input', {'invalid': []}),
    ('base_input', {}),
])
def test_invalid_argument_rows(field, value):
    item = problem();item[field] = value
    for operation in (lambda p: validate_code_problem(p['task_id'], p), decode_problem_inputs):
        with pytest.raises(ValueError):operation(item)


@pytest.mark.parametrize('field', ['base_input', 'plus_input'])
def test_missing_argument_fields(field):
    item = problem();del item[field]
    with pytest.raises(ValueError):validate_code_problem(item['task_id'], item)
    with pytest.raises(ValueError):decode_problem_inputs(item)


@pytest.mark.parametrize('tag', ['nan', 'wrong', None, ['nan']])
def test_reserved_tag_collision_rejected_before_encoding(tag):
    item = problem();item['base_input'] = [[{'nested': {MBPP_FLOAT_TAG: tag}}]]
    with pytest.raises(ValueError, match='reserved'):encode_mbpp_problem(item)


@pytest.mark.parametrize('value', [
    {MBPP_FLOAT_TAG: 'wrong'}, {MBPP_FLOAT_TAG: None}, {MBPP_FLOAT_TAG: ['nan']},
    {MBPP_FLOAT_TAG: 'nan', 'extra': 1}, float('inf'), (1,), {1: 'value'}, {1, 2},
])
def test_malformed_encoded_values(value):
    item = problem(input_encoding=MBPP_INPUT_ENCODING);item['base_input'] = [[value]]
    with pytest.raises(ValueError):validate_code_problem(item['task_id'], item)
    with pytest.raises(ValueError):decode_problem_inputs(item)


@pytest.mark.parametrize('version', [None, '', 'mbpp-json-v2', 1, True])
def test_unknown_encoding_version(version):
    item = problem(input_encoding=version)
    with pytest.raises(ValueError, match='encoding'):validate_code_problem(item['task_id'], item)
    with pytest.raises(ValueError, match='encoding'):decode_problem_inputs(item)


def test_tag_without_marker_and_double_encoding_rejected():
    item = problem();item['base_input'] = [[{MBPP_FLOAT_TAG: 'nan'}]]
    with pytest.raises(ValueError):validate_code_problem(item['task_id'], item)
    with pytest.raises(ValueError):decode_problem_inputs(item)
    with pytest.raises(ValueError):encode_mbpp_problem(encode_mbpp_problem(problem()))


def official_bank():
    path = os.environ.get('MBPP_PLUS_FIXTURE')
    if path is None:pytest.skip('Set MBPP_PLUS_FIXTURE for offline canonical acceptance')
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    bank = {row['task_id']: row for row in rows}
    assert len(rows) == len(bank) == 378
    for identity, row in bank.items():
        for field in ('base_input', 'plus_input'):
            row[field] = mbpp_deserialize_inputs(identity, row[field])
    return bank


def assert_bank(actual, original):
    assert len(actual) == 378 and actual.keys() == original.keys()
    for identity, item in actual.items():
        validate_code_problem(identity, item)
        restored = decode_problem_inputs(item)
        for field in ('base_input', 'plus_input'):
            assert len(item[field]) == len(original[identity][field])
            assert_same(restored[field], original[identity][field])
        for field in original[identity].keys() - {'base_input', 'plus_input'}:
            assert_same(item[field], original[identity][field])
    assert_same(actual['Mbpp/793']['plus_input'], {})


def test_real_378_official_codec_strict_atomic_roundtrip(tmp_path):
    bank = official_bank()
    encoded = {identity: encode_mbpp_problem(row) for identity, row in bank.items()}
    atomic(tmp_path/'real-code.json', encoded)
    assert_bank(read(tmp_path/'real-code.json'), bank)
    for identity, item in encoded.items():
        path = tmp_path/'requests'/(identity.split('/')[-1]+'.json')
        atomic(path, dict(problem=item, solution='NEVER EXECUTED'))
        restored = decode_problem_inputs(read(path)['problem'])
        for field in ('base_input', 'plus_input'):assert_same(restored[field], bank[identity][field])


def test_real_378_public_prepare(tmp_path, monkeypatch):
    bank = official_bank()
    import datasets
    import huggingface_hub
    import evalplus.data
    import evalplus.data.mbpp
    import leapquant.study.tasks as tasks
    calls = []
    def cached_path(**kwargs):
        calls.append(kwargs)
        assert kwargs == dict(mini=False, version='v0.2.0', noextreme=False)
        return os.environ['MBPP_PLUS_FIXTURE']
    # Keep the real get_mbpp_plus loader and both official codec functions.
    # Replace only path resolution to prohibit download/cache writes.
    monkeypatch.setattr(evalplus.data.mbpp, '_ready_mbpp_plus_path', cached_path)
    monkeypatch.setattr(evalplus.data.mbpp, 'MBPP_OVERRIDE_PATH', None)
    class API:
        def __init__(self, token):assert token is False
        def dataset_info(self, name, token):
            assert token is False
            return type('Revision', (), {'sha': 'local-deterministic-fixture'})()
    monkeypatch.setattr(huggingface_hub, 'HfApi', API)
    def dataset(name, *args, **kwargs):
        assert kwargs['token'] is False and kwargs['revision'] == 'local-deterministic-fixture'
        if name == 'HuggingFaceH4/MATH-500':
            return [dict(unique_id=str(i), problem='question', answer='2') for i in range(500)]
        if name == 'openai/gsm8k':
            return [dict(question=f'question{i}', answer='answer') for i in range(20)]
        assert name == 'google-research-datasets/mbpp'
        return [dict(task_id=i, text='development fixture', test_list=['assert f(1)==1']) for i in range(10000,10010)]
    monkeypatch.setattr(datasets, 'load_dataset', dataset)
    def keys(split, limit):
        for i in range(8):yield dict(key=f'{split}/{i}.txt', etag='fixture', generation=None)
    monkeypatch.setattr(tasks, '_book_keys', keys)
    monkeypatch.setattr(tasks, '_public_json', lambda url: (b'book.txt', {'x-goog-generation': 'fixture', 'ETag': 'fixture'}))
    class Tokenizer:
        def encode(self, text, **kwargs):return [1] * (8448 if text == 'book.txt' else 1000)
    models = {m: Model('local-fixture', str(tmp_path), 'local-revision') for m in ('9B', '0.8B')}
    config = Config(prepare=True, inputs=str(tmp_path/'prepared.json'), models=models)
    prepared = prepare(config, {m: Tokenizer() for m in models})
    assert len(calls) == 1
    assert validate_inputs(prepared) is prepared
    persisted = read(config.inputs)
    assert validate_inputs(persisted) is persisted
    assert_bank(persisted['code'], bank)
