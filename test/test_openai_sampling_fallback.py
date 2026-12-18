"""OpenAITranslator must retry without temperature/top_p when the model rejects them."""
import types

import httpx
import openai
import pytest

from manga_translator.translators.chatgpt import OpenAITranslator


class _FakeCompletions:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if 'temperature' in kwargs:
            raise openai.BadRequestError(
                "Unsupported value: 'temperature' does not support 0.5 with this model.",
                response=httpx.Response(400, request=httpx.Request('POST', 'http://x')),
                body=None,
            )
        msg = types.SimpleNamespace(content='<|1|>hello')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@pytest.mark.asyncio
async def test_retries_without_sampling_params():
    OpenAITranslator._drop_sampling_params = False
    t = OpenAITranslator(check_openai_key=False)
    fake = _FakeCompletions()
    t.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))

    out = await t._request_translation('English', '<|1|>こんにちは')

    assert 'hello' in out
    assert 'temperature' in fake.calls[0]
    assert 'temperature' not in fake.calls[1]
    assert OpenAITranslator._drop_sampling_params is True
    OpenAITranslator._drop_sampling_params = False


class _RejectsReasoningEffort(_FakeCompletions):
    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if 'reasoning_effort' in kwargs:
            raise openai.BadRequestError(
                "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
                response=httpx.Response(400, request=httpx.Request('POST', 'http://x')),
                body=None,
            )
        msg = types.SimpleNamespace(content='<|1|>hello')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


@pytest.mark.asyncio
async def test_retries_without_reasoning_effort_and_keeps_sampling():
    OpenAITranslator._drop_reasoning_effort = False
    OpenAITranslator._drop_sampling_params = False
    t = OpenAITranslator(check_openai_key=False)
    fake = _RejectsReasoningEffort()
    t.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))

    out = await t._request_translation('English', '<|1|>こんにちは')

    assert 'hello' in out
    assert fake.calls[0]['reasoning_effort'] == 'none'
    assert 'reasoning_effort' not in fake.calls[1]
    assert 'temperature' in fake.calls[1]
    assert OpenAITranslator._drop_reasoning_effort is True
    OpenAITranslator._drop_reasoning_effort = False

