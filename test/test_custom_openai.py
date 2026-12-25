"""custom_openai regressions with the real OpenAI SDK and mocked HTTP responses."""

import json

import httpx
import openai
import pytest

from manga_translator.translators import custom_openai


@pytest.mark.asyncio
@pytest.mark.parametrize('api_base', [
    'http://localhost:8000/v1',
    'http://localhost:8000/v1/',
    'http://localhost:8000/v1/chat/completions',
    'http://localhost:8000/v1/chat/completions/',
])
async def test_api_base_may_be_the_full_chat_completions_url(monkeypatch, api_base):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            'id': 'test-completion', 'object': 'chat.completion', 'created': 0,
            'model': 'local-model',
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': '<|1|>Hello!'}}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 7, 'total_tokens': 12},
        })

    real_client = openai.AsyncOpenAI
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(custom_openai, 'CUSTOM_OPENAI_API_BASE', api_base)
    monkeypatch.setattr(custom_openai, 'CUSTOM_OPENAI_MODEL', 'local-model')
    monkeypatch.setattr(custom_openai.openai, 'AsyncOpenAI',
                        lambda **kwargs: real_client(http_client=http_client, **kwargs))

    translator = custom_openai.CustomOpenAiTranslator()
    try:
        assert await translator._translate('Japanese', 'English', ['こんにちは！']) == ['Hello!']
    finally:
        await http_client.aclose()

    assert [str(request.url) for request in requests] == ['http://localhost:8000/v1/chat/completions']
    assert json.loads(requests[0].content)['model'] == 'local-model'
