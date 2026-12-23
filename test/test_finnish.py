"""Finnish target language regressions without network calls or model downloads."""

from unittest.mock import Mock

import pytest

from manga_translator.config import Translator, TranslatorConfig
from manga_translator.translators import (
    LANGDETECT_MAP,
    TRANSLATORS,
    deepl,
    dispatch,
    translator_cache,
)
from manga_translator.translators.common import ISO_639_1_TO_VALID_LANGUAGES
from manga_translator.utils.textblock import TextBlock


@pytest.mark.asyncio
async def test_finnish_deepl_dispatch(monkeypatch):
    client = Mock()
    client.translate_text.return_value.text = 'Hyvää päivää!\nNähdään!'
    monkeypatch.setattr(deepl, 'DEEPL_AUTH_KEY', 'test-key')
    monkeypatch.setattr(deepl.deepl, 'Translator', lambda key: client)
    monkeypatch.setitem(translator_cache, Translator.deepl, deepl.DeeplTranslator())

    config = TranslatorConfig(translator='deepl', target_lang='FIN')
    results = await dispatch(config.translator_gen, ['Hello!', '', 'See you!'], config)

    client.translate_text.assert_called_once_with('Hello!\nSee you!', target_lang='FI')
    assert results == ['Hyvää päivää!', '', 'Nähdään!']


@pytest.mark.parametrize('provider, code', [
    ('chatgpt', 'Finnish'),
    ('custom_openai', 'Finnish'),
    ('gemini_2stage', 'Finnish'),
    ('groq', 'Finnish'),
    ('qwen2', 'Finnish'),
    ('baidu', 'fin'),
    ('youdao', 'fi'),
    ('m2m100', '__fi__'),
    ('m2m100_hf', 'fi'),
    ('mbart50', 'fi_FI'),
    ('nllb', 'fin_Latn'),
])
def test_finnish_provider_codes(provider, code):
    assert TRANSLATORS[provider]._LANGUAGE_CODE_MAP['FIN'] == code


def test_finnish_detection_and_horizontal_typesetting():
    assert ISO_639_1_TO_VALID_LANGUAGES['fi'] == LANGDETECT_MAP['fi'] == 'FIN'
    region = TextBlock(
        lines=[[(0, 0), (20, 0), (20, 100), (0, 100)]],
        texts=['こんにちは'], target_lang='FIN', translation='Hei!',
    )
    assert region.direction == 'h'
