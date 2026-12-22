import pickle
from argparse import Namespace
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException

from manga_translator import Config
from manga_translator.mode.share import MangaShare
from server import main
from server.instance import executor_instances

NONCE = 'secret'


@web.middleware
async def require_nonce(request, handler):
    try:
        MangaShare.check_nonce(SimpleNamespace(nonce=NONCE), request)
    except HTTPException as e:
        return web.Response(status=e.status_code, text=e.detail)
    return await handler(request)


async def translate(request):
    return web.Response(body=pickle.dumps('translated'))


async def translate_stream(request):
    result = b'translated'
    return web.Response(body=b'\x00' + len(result).to_bytes(4, 'big') + result)


@pytest.mark.asyncio
async def test_started_translator_accepts_the_servers_requests(monkeypatch):
    app = web.Application(middlewares=[require_nonce])
    app.router.add_post('/simple_execute/translate', translate)
    app.router.add_post('/execute/translate', translate_stream)
    monkeypatch.setattr(main.subprocess, 'Popen', lambda *args, **kwargs: None)
    monkeypatch.setattr(main.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(executor_instances, 'list', [])

    async with TestServer(app) as translator:
        params = Namespace(use_gpu=False, use_gpu_limited=False, ignore_errors=False, verbose=False, models_ttl=0)
        main.start_translator_client_proc(translator.host, translator.port, NONCE, params)
        instance = executor_instances.list[0]
        streamed = []

        assert await instance.sent(None, Config()) == 'translated'
        await instance.sent_stream(None, Config(), lambda status, data: streamed.append((status, data)))
        assert streamed == [(0, b'translated')]
