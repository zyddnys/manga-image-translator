
# -*- coding: utf-8 -*-
import aiohttp

from .common import CommonTranslator, InvalidServerResponse

class PapagoTranslator(CommonTranslator):
    _LANGUAGE_CODE_MAP = {
        'CHS': 'zh-CN',
        'CHT': 'zh-TW',
        'JPN': 'ja',
        'ENG': 'en',
        'KOR': 'ko',
        'VIN': 'vi',
        'FRA': 'fr',
        'DEU': 'de',
        'ITA': 'it',
        'PTB': 'pt',
        'RUS': 'ru',
        'ESP': 'es',
        'THA': 'th',
        'IND': 'id'
    }
    _API_URL = 'https://papago.naver.com/api/text/translation'

    async def _translate(self, from_lang, to_lang, queries):
        data = {}
        data['honorific'] = "false"
        data['source'] = from_lang
        data['target'] = to_lang
        data['text'] = '\n'.join(queries)
        result = await self._do_request(data)
        if "translatedText" not in result:
            raise InvalidServerResponse(f'Papago returned invalid response: {result}\nAre the API keys set correctly?')
        result_list = [str.strip() for str in result["translatedText"].split("\n")]
        return result_list

    async def _do_request(self, data):
        async with aiohttp.ClientSession() as session:
            async with session.post(self._API_URL, data=data) as resp:
                return await resp.json()
