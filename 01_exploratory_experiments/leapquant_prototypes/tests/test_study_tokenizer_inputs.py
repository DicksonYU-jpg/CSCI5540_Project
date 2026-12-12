"""Tokenizer input compatibility only; no model loading or code execution."""
import copy
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from leapquant.study.runtime import Runtime


def runtime_with(tokenizer):
    runtime = Runtime.__new__(Runtime)
    runtime.tokenizer = tokenizer
    return runtime


def test_tokens_explicit_list_request_preserves_prompt():
    ids = [248045, 42, 248068]
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = ids
    prompt = '  Solve 2 + 2.\n```python\ndef f(): pass\n```\n'
    assert runtime_with(tokenizer).tokens(prompt) is ids
    tokenizer.apply_chat_template.assert_called_once_with(
        [dict(role='user', content=prompt)], tokenize=True,
        add_generation_prompt=True, enable_thinking=True, return_dict=False)


@pytest.mark.parametrize('invalid', [[], {}, {'input_ids': [1]}, (1,), None, '1'])
def test_tokens_rejects_empty_or_nonlist(invalid):
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = invalid
    with pytest.raises(ValueError, match='Thinking chat template must produce token IDs'):
        runtime_with(tokenizer).tokens('prompt')


@pytest.fixture(scope='module', params=['qwen35-9b', 'qwen35-08b'])
def pinned_tokenizer(request):
    root = os.environ.get('TOKENIZER_FIXTURES')
    if root is None:
        pytest.skip('Set TOKENIZER_FIXTURES to locally copied pinned tokenizers')
    localdir = Path(root) / request.param
    assert localdir.is_dir(), f'Missing required local tokenizer: {localdir}'
    from transformers import AutoTokenizer, __version__
    assert __version__ == '5.6.2'
    return AutoTokenizer.from_pretrained(
        localdir, local_files_only=True, trust_remote_code=False)


@pytest.mark.parametrize('prompt', [
    'Solve for x: 3x + 7 = 22. Give the exact answer.',
    'Write a Python function add(a, b) that returns their sum.\n'
    'def add(a, b):\n    """Return a + b."""\n',
], ids=['math', 'code'])
def test_pinned_tokenizer_exact_ids_and_settings(pinned_tokenizer, prompt):
    from transformers import BatchEncoding
    tokenizer = pinned_tokenizer
    settings = copy.deepcopy((tokenizer.special_tokens_map,
                              tokenizer.all_special_ids,
                              tokenizer.eos_token, tokenizer.eos_token_id,
                              tokenizer.pad_token, tokenizer.pad_token_id,
                              tokenizer.init_kwargs, tokenizer.chat_template))
    messages = [dict(role='user', content=prompt)]
    default = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
    assert isinstance(default, BatchEncoding)
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert rendered.endswith('<|im_start|>assistant\n<think>\n')
    rendered_ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
    runtime = runtime_with(tokenizer)
    actual = runtime.tokens(prompt)
    assert isinstance(actual, list) and actual
    assert actual == default['input_ids'] == rendered_ids
    prefix_ids = tokenizer('<|im_start|>assistant\n<think>\n',
                           add_special_tokens=False)['input_ids']
    assert actual[-len(prefix_ids):] == prefix_ids
    assert tokenizer.eos_token == '<|im_end|>'
    assert tokenizer.eos_token_id == tokenizer.convert_tokens_to_ids('<|im_end|>')
    assert settings == (tokenizer.special_tokens_map, tokenizer.all_special_ids,
                        tokenizer.eos_token, tokenizer.eos_token_id,
                        tokenizer.pad_token, tokenizer.pad_token_id,
                        tokenizer.init_kwargs, tokenizer.chat_template)
    assert vars(runtime) == {'tokenizer': tokenizer}
