import sys
from unittest.mock import Mock

import pytest

from server import main
from server.args import parse_arguments


def _worker_command(monkeypatch, *options):
    monkeypatch.setattr(sys, 'argv', ['server/main.py', *options])
    args = parse_arguments()
    popen = Mock()
    monkeypatch.setattr(main.subprocess, 'Popen', popen)
    monkeypatch.setattr(main.executor_instances, 'register', Mock())
    monkeypatch.setattr(main.signal, 'signal', Mock())
    main.start_translator_client_proc(args.host, args.port + 1, 'test-nonce', args)
    return popen.call_args.args[0]


def test_server_forwards_relative_font_as_one_absolute_path(tmp_path, monkeypatch):
    font = tmp_path / 'Comic Font.ttf'
    font.touch()
    monkeypatch.chdir(tmp_path)

    command = _worker_command(monkeypatch, '--font-path', font.name)

    assert command[command.index('--font-path') + 1] == str(font)


def test_server_preserves_default_font(monkeypatch):
    assert '--font-path' not in _worker_command(monkeypatch)


@pytest.mark.parametrize('name', ['missing.ttf', '.'])
def test_server_rejects_missing_font_or_directory(tmp_path, monkeypatch, name):
    monkeypatch.setattr(sys, 'argv', ['server/main.py', '--font-path', str(tmp_path / name)])
    with pytest.raises(SystemExit) as error:
        parse_arguments()
    assert error.value.code == 2
