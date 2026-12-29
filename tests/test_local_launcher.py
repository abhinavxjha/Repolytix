"""Launcher checks without opening a browser or binding a real port."""

from unittest.mock import MagicMock

import launch


def test_existing_server_is_left_alone(monkeypatch, tmp_path):
    probe = MagicMock()
    probe.return_value.__enter__.return_value.connect_ex.return_value = 0
    spawn = MagicMock()
    monkeypatch.setattr(launch, "LOG", tmp_path / "server.log")
    monkeypatch.setattr(launch.socket, "socket", probe)
    monkeypatch.setattr(launch.subprocess, "run", spawn)

    launch.serve()
    spawn.assert_not_called()


def test_crash_retries_and_clean_exit_stops(monkeypatch, tmp_path):
    probe = MagicMock()
    probe.return_value.__enter__.return_value.connect_ex.return_value = 1
    spawn = MagicMock(side_effect=[MagicMock(returncode=n) for n in (1, 1, 0)])
    waits = []
    monkeypatch.setattr(launch, "LOG", tmp_path / "server.log")
    monkeypatch.setattr(launch.socket, "socket", probe)
    monkeypatch.setattr(launch.subprocess, "run", spawn)
    monkeypatch.setattr(launch.time, "sleep", waits.append)

    launch.serve()
    assert waits == [1, 2]
    assert spawn.call_count == 3
    command = spawn.call_args.args[0]
    assert command[command.index("--host") + 1] == "127.0.0.1"


def test_browser_waits_until_local_app_responds(monkeypatch):
    browser = MagicMock()
    monkeypatch.setattr(launch, "ready", MagicMock(side_effect=[False, True]))
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(launch.webbrowser, "open", browser)
    launch.open_when_ready()
    browser.assert_called_once_with("http://localhost:5173/")
