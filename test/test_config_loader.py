"""ConfigLoader builds MangaStudio's settings data from the live backend schema."""
import json
import os
import shutil
import sys
import time

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'MangaStudio_Data'))

from app.core.config_loader import ConfigLoader


@pytest.fixture(scope='module')
def loader(tmp_path_factory):
    # A temp base dir keeps the schema cache out of the real MangaStudio_Data/temp.
    base = tmp_path_factory.mktemp('base')
    (base / 'MangaStudio_Data' / 'temp').mkdir(parents=True)
    for f in ('ui_map.json', 'tasks.json'):
        shutil.copy(os.path.join(ROOT, 'MangaStudio_Data', f), base / 'MangaStudio_Data' / f)
    (base / 'manga_translator').mkdir()
    shutil.copy(os.path.join(ROOT, 'manga_translator', 'config.py'), base / 'manga_translator' / 'config.py')
    # A cache older than config.py is stale: the loader must fetch the schema again.
    cache = base / 'MangaStudio_Data' / 'temp' / 'schema_cache.json'
    cache.write_text(json.dumps({'properties': {}, '$defs': {}}), encoding='utf-8')
    old = time.time() - 86400
    os.utime(cache, (old, old))
    cwd = os.getcwd()
    os.chdir(ROOT)  # `python -m manga_translator` resolves from the cwd
    try:
        yield ConfigLoader(str(base))
    finally:
        os.chdir(cwd)


def test_stale_cache_is_replaced(loader):
    assert loader.backend_schema.get('properties')


def test_enum_dropdowns_resolve_bare_refs(loader):
    with_values = {k: v['values'] for k, v in loader.full_config_data.items() if v.get('values')}
    assert len(with_values) >= 15
    assert 'atlascloud' in with_values['translator']
