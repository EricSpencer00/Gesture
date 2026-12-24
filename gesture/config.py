"""Loads and checks the TOML file that maps gestures to actions."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .gestures import GESTURES

DEFAULT_PATH = Path(__file__).with_name("default_config.toml")
USER_PATH = Path.home() / ".config" / "gesture" / "config.toml"

# action -> its options, as name: (type, required)
ACTIONS: dict[str, dict[str, tuple[type, bool]]] = {
    "none": {},
    "move_cursor": {},
    "keys": {"keys": (list, True)},
    "click": {"button": (str, False)},
    "scroll": {"amount": (int, True)},
    "open_app": {"app": (str, True)},
    "say": {"text": (str, True)},
    "run": {"argv": (list, True)},
}
CONTINUOUS = frozenset({"move_cursor"})


class ConfigError(ValueError):
    """The config file is wrong. The message says where and how."""


@dataclass(frozen=True)
class Binding:
    action: str
    options: dict = field(default_factory=dict)
    repeat: float | None = None


@dataclass(frozen=True)
class Config:
    bindings: dict[str, Binding]
    camera: int = 0
    hold: float = 0.4
    grace: float = 0.15
    cursor_smoothing: float = 0.35
    cursor_margin: float = 0.15
    spell_hold: float = 0.7
    spell_min_confidence: float = 0.6
    spell_space_after: float = 1.2


# (section, key) -> (Config field, type, low, high)
_SETTINGS = {
    ("camera", "index"): ("camera", int, 0, 64),
    ("timing", "hold_seconds"): ("hold", float, 0.0, 10.0),
    ("timing", "grace_seconds"): ("grace", float, 0.0, 2.0),
    ("cursor", "smoothing"): ("cursor_smoothing", float, 0.01, 1.0),
    ("cursor", "margin"): ("cursor_margin", float, 0.0, 0.45),
    ("spelling", "hold_seconds"): ("spell_hold", float, 0.0, 10.0),
    ("spelling", "min_confidence"): ("spell_min_confidence", float, 0.0, 1.0),
    ("spelling", "space_after_seconds"): ("spell_space_after", float, 0.1, 60.0),
}


def _number(where: str, value: object, kind: type, low: float, high: float) -> float:
    allowed = (int,) if kind is int else (int, float)
    if isinstance(value, bool) or not isinstance(value, allowed) or not math.isfinite(value):
        raise ConfigError(f"{where} must be {'a whole number' if kind is int else 'a number'}")
    if not low <= value <= high:
        raise ConfigError(f"{where} must be between {low} and {high}, not {value}")
    return kind(value)


def _binding(gesture: str, table: object) -> Binding:
    where = f"gestures.{gesture}"
    if gesture not in GESTURES:
        raise ConfigError(f"unknown gesture {gesture!r}; choose from: {', '.join(GESTURES)}")
    if not isinstance(table, dict):
        raise ConfigError(f"{where} must be a table")
    table = dict(table)
    action = table.pop("action", None)
    if not isinstance(action, str) or action not in ACTIONS:
        raise ConfigError(f"{where}: unknown action {action!r}; choose from: {', '.join(ACTIONS)}")

    repeat = table.pop("repeat_seconds", None)
    if repeat is not None:
        repeat = _number(f"{where}.repeat_seconds", repeat, float, 0.05, 60.0)

    spec = ACTIONS[action]
    if unknown := table.keys() - spec.keys():
        raise ConfigError(f"{where}: {action} does not take {', '.join(sorted(unknown))}")
    for name, (kind, required) in spec.items():
        if name not in table:
            if required:
                raise ConfigError(f"{where}: {action} needs {name}")
            continue
        value = table[name]
        if not isinstance(value, kind) or isinstance(value, bool):
            raise ConfigError(f"{where}.{name} must be a {kind.__name__}")
        if kind is list and not (value and all(isinstance(v, str) and v for v in value)):
            raise ConfigError(f"{where}.{name} must be a non-empty list of strings")
        if kind is str and not value:
            raise ConfigError(f"{where}.{name} must not be empty")
    if action == "click" and table.get("button", "left") not in ("left", "right", "middle"):
        raise ConfigError(f"{where}.button must be left, right or middle")
    return Binding(action, table, repeat)


def parse(data: dict) -> Config:
    data = dict(data)
    gestures = data.pop("gestures", {})
    if not isinstance(gestures, dict):
        raise ConfigError("gestures must be a table")
    bindings = {name: _binding(name, table) for name, table in gestures.items()}

    values = {}
    for section, table in data.items():
        if section not in {s for s, _ in _SETTINGS}:
            raise ConfigError(f"unknown section [{section}]")
        if not isinstance(table, dict):
            raise ConfigError(f"{section} must be a table")
        for key, value in table.items():
            if (section, key) not in _SETTINGS:
                raise ConfigError(f"unknown setting {section}.{key}")
            name, kind, low, high = _SETTINGS[section, key]
            values[name] = _number(f"{section}.{key}", value, kind, low, high)
    return Config(bindings=bindings, **values)


def load(path: str | Path | None = None) -> Config:
    """Load ``path``, or the user's config if there is one, or the default."""
    if path is None:
        path = USER_PATH if USER_PATH.exists() else DEFAULT_PATH
    try:
        with open(path, "rb") as file:
            return parse(tomllib.load(file))
    except OSError as error:
        raise ConfigError(f"cannot read {path}: {error.strerror}") from error
    except ValueError as error:  # bad TOML, bad encoding, or a ConfigError from parse
        raise ConfigError(f"{path}: {error}") from error
