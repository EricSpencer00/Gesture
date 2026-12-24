import sys
import types

import pytest

from gesture.actions import ActionError, Desktop, StopRequested
from gesture.config import Binding, parse
from gesture.voice import respond


class FailSafe(Exception):
    pass


@pytest.fixture
def gui(monkeypatch):
    """Stands in for pyautogui, which needs a display."""
    calls = []
    fake = types.SimpleNamespace(
        FailSafeException=FailSafe,
        calls=calls,
        size=lambda: (1000, 500),
        isValidKey=lambda key: key in ("a", "command"),
        hotkey=lambda *keys: calls.append(keys),
        click=lambda button: calls.append(button),
        scroll=lambda amount: calls.append(amount),
        moveTo=lambda x, y: calls.append((x, y)),
    )
    monkeypatch.setitem(sys.modules, "pyautogui", fake)
    return fake


def test_input_actions(gui):
    desktop = Desktop(parse({}))
    desktop.perform("fist", Binding("keys", {"keys": ["command", "a"]}))
    desktop.perform("fist", Binding("click"))
    desktop.perform("fist", Binding("scroll", {"amount": -3}))
    assert gui.calls == [("command", "a"), "left", -3]


def test_cursor_never_reaches_the_emergency_stop_corner(gui):
    desktop = Desktop(parse({}))
    desktop.move_cursor(0, 0)
    desktop.move_cursor(1, 1)
    assert gui.calls == [(1, 1), (998, 498)]


def test_emergency_stop(gui):
    def stop(*_):
        raise FailSafe

    gui.hotkey = gui.moveTo = stop
    desktop = Desktop(parse({}))
    with pytest.raises(StopRequested):
        desktop.perform("fist", Binding("keys", {"keys": ["a"]}))
    with pytest.raises(StopRequested):
        desktop.move_cursor(0.5, 0.5)


def test_unknown_key_is_found_at_startup(gui):
    with pytest.raises(ActionError, match="no key 'cmd'"):
        Desktop(parse({"gestures": {"fist": {"action": "keys", "keys": ["cmd", "a"]}}}))


def test_missing_program(gui):
    with pytest.raises(ActionError, match="cannot run /no/such"):
        Desktop(parse({})).perform("fist", Binding("run", {"argv": ["/no/such"]}))


def test_voice_commands():
    assert respond("open Safari") == ("Opening Safari", ["open", "-a", "Safari"])
    assert respond("What time is it")[1] is None
    assert respond("open -x; rm")[1] is None
    assert respond("sing")[0] == "Command not recognized"
