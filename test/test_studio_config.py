import json
import os
import sys
import types

sys.path.insert(0, 'MangaStudio_Data')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from app.ui.main_window import TranslatorStudioApp  # noqa: E402

ROOT_KEYS = ('filter_text', 'kernel_size', 'mask_dilation_offset', 'pre_dict_path', 'post_dict_path')


def _build(settings):
    with open('MangaStudio_Data/ui_map.json', encoding='utf-8') as f:
        ui_map = json.load(f)
    stand_in = types.SimpleNamespace(
        config_loader=types.SimpleNamespace(
            full_config_data={k: dict(v, key=k) for k, v in ui_map.items() if not k.startswith('__')},
            tasks_config={}),
        font_map={})
    return TranslatorStudioApp._build_final_config_for_job(stand_in, {'job_type': 'T', 'settings': settings})


def test_root_keys_reach_config_root():
    cfg = _build({'filter_text': 'SFX, BGM', 'kernel_size': 5, 'mask_dilation_offset': 12,
                  'pre_dict_path': 'a.txt', 'post_dict_path': 'b.txt'})
    for k in ROOT_KEYS:
        assert k in cfg
        assert k not in cfg.get('render', {}) and k not in cfg.get('translator', {})
    assert cfg['filter_text'] == 'SFX|BGM'
    assert cfg['mask_dilation_offset'] == 12


def test_empty_filter_text_is_skipped():
    assert 'filter_text' not in _build({'filter_text': ' , '})
