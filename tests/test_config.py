import pytest

from gesture import config
from gesture.app import main
from gesture.config import DEFAULT_PATH, Binding, ConfigError, load, parse


def test_default_config_loads():
    loaded = load(DEFAULT_PATH)
    assert loaded.bindings["point"] == Binding("move_cursor")
    assert loaded.bindings["thumbs_up"].repeat == 0.3


def test_file_overrides_settings(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[timing]\nhold_seconds = 1\n[gestures.fist]\naction = "run"\nargv = ["ls", "-l"]\n')
    loaded = load(path)
    assert loaded.hold == 1.0
    assert loaded.bindings == {"fist": Binding("run", {"argv": ["ls", "-l"]})}


def test_user_config_is_preferred(tmp_path, monkeypatch):
    path = tmp_path / "c.toml"
    monkeypatch.setattr(config, "USER_PATH", path)
    assert load().bindings
    path.write_text("")
    assert load().bindings == {}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"gestures": {"wave": {"action": "none"}}}, "unknown gesture 'wave'"),
        ({"gestures": {"fist": {}}}, "unknown action None"),
        ({"gestures": {"fist": {"action": []}}}, "unknown action"),
        ({"gestures": {"fist": 3}}, "must be a table"),
        ({"gestures": 3}, "must be a table"),
        ({"gestures": {"fist": {"action": "keys"}}}, "needs keys"),
        ({"gestures": {"fist": {"action": "keys", "keys": "a"}}}, "must be a list"),
        ({"gestures": {"fist": {"action": "keys", "keys": []}}}, "non-empty"),
        ({"gestures": {"fist": {"action": "click", "keys": ["a"]}}}, "does not take keys"),
        ({"gestures": {"fist": {"action": "click", "button": "top"}}}, "left, right or middle"),
        ({"gestures": {"fist": {"action": "scroll", "amount": True}}}, "must be a int"),
        ({"gestures": {"fist": {"action": "none", "repeat_seconds": 0}}}, "between"),
        ({"timing": {"hold_seconds": "1"}}, "must be a number"),
        ({"timing": {"hold_seconds": float("nan")}}, "must be a number"),
        ({"camera": {"index": 1.5}}, "whole number"),
        ({"cursor": {"margin": 0.5}}, "between"),
        ({"timing": {"hold": 1}}, "unknown setting timing.hold"),
        ({"timer": {}}, "unknown section"),
    ],
)
def test_mistakes_are_explained(data, message):
    with pytest.raises(ConfigError, match=message):
        parse(data)


@pytest.mark.parametrize("content", [b"not toml", b"\xff\xfe"])
def test_unreadable_file_is_named(tmp_path, content):
    path = tmp_path / "c.toml"
    path.write_bytes(content)
    with pytest.raises(ConfigError, match="c.toml"):
        load(path)


def test_check_command(tmp_path, capsys):
    assert main(["check", "--config", str(DEFAULT_PATH)]) == 0
    assert "thumbs_up -> keys keys=['volumeup']" in capsys.readouterr().out
    assert main(["check", "--config", str(tmp_path / "missing.toml")]) == 1
    assert "cannot read" in capsys.readouterr().err
