"""Turns noisy per-frame labels into deliberate events. All times are in seconds."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HoldDetector:
    """Reports a label once it has been held for ``hold`` seconds.

    A label fires once per hold. It fires again only after the hand shows
    something else (or nothing), unless ``update`` is given a ``repeat``.
    Interruptions shorter than ``grace`` are treated as tracking noise.
    """

    hold: float = 0.4
    grace: float = 0.15
    current: str | None = field(default=None, init=False)
    _since: float = field(default=0.0, init=False)
    _seen: float = field(default=0.0, init=False)
    _fired: float | None = field(default=None, init=False)

    def update(self, label: str | None, now: float, repeat: float | None = None) -> str | None:
        if label != self.current:
            if self.current is not None and now - self._seen < self.grace:
                return None
            self.current, self._since, self._fired = label, now, None
        self._seen = now
        if label is None or now - self._since < self.hold:
            return None
        if self._fired is None or (repeat is not None and now - self._fired >= repeat):
            self._fired = now
            return label
        return None
