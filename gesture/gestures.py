"""Rules that name the static hand shapes a user can map to actions."""

from __future__ import annotations

import numpy as np

from . import landmarks as lm
from .landmarks import Hand

GESTURES = (
    "fist",
    "open_palm",
    "point",
    "victory",
    "three",
    "thumbs_up",
    "thumbs_down",
    "pinch",
    "call_me",
)

_FINGERS = {
    "index": (lm.INDEX_MCP, lm.INDEX_PIP, lm.INDEX_DIP, lm.INDEX_TIP),
    "middle": (lm.MIDDLE_MCP, lm.MIDDLE_PIP, lm.MIDDLE_DIP, lm.MIDDLE_TIP),
    "ring": (lm.RING_MCP, lm.RING_PIP, lm.RING_DIP, lm.RING_TIP),
    "pinky": (lm.PINKY_MCP, lm.PINKY_PIP, lm.PINKY_DIP, lm.PINKY_TIP),
}

_BY_FINGERS = {
    frozenset({"index"}): "point",
    frozenset({"index", "middle"}): "victory",
    frozenset({"index", "middle", "ring"}): "three",
    frozenset({"thumb", "pinky"}): "call_me",
    frozenset({"thumb", "index", "middle", "ring", "pinky"}): "open_palm",
    frozenset(): "fist",
}


def _straightness(hand: Hand, joints: tuple[int, ...]) -> float:
    """1.0 for a straight finger, falling as it curls."""
    points = hand.points[list(joints)]
    path = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    return float(np.linalg.norm(points[-1] - points[0]) / max(path, 1e-9))


def extended_fingers(hand: Hand) -> frozenset[str]:
    """Which fingers are held out. Works at any hand rotation."""
    out = set()
    for name, joints in _FINGERS.items():
        reaches = hand.distance(joints[3], lm.WRIST) > hand.distance(joints[1], lm.WRIST) * 1.1
        if reaches and _straightness(hand, joints) > 0.9:
            out.add(name)
    thumb = (lm.THUMB_MCP, lm.THUMB_IP, lm.THUMB_TIP)
    away = hand.distance(lm.THUMB_TIP, lm.INDEX_MCP) > 0.5
    outward = hand.distance(lm.THUMB_TIP, lm.PINKY_MCP) > hand.distance(lm.THUMB_IP, lm.PINKY_MCP)
    free = hand.distance(lm.THUMB_TIP, lm.INDEX_TIP) > 0.45  # an O or F shape is not a thumbs-up
    if away and outward and free and _straightness(hand, thumb) > 0.95:
        out.add("thumb")
    return frozenset(out)


def classify(hand: Hand) -> str | None:
    """Name the gesture, or None when the shape is not one we know."""
    fingers = extended_fingers(hand)

    touching = hand.distance(lm.THUMB_TIP, lm.INDEX_TIP) < 0.3
    if touching and {"middle", "ring", "pinky"} <= fingers:
        return "pinch"

    if fingers == {"thumb"}:
        direction = hand.points[lm.THUMB_TIP] - hand.points[lm.THUMB_MCP]
        if abs(direction[1]) < 1.2 * abs(direction[0]):
            return None  # sideways thumb: neither up nor down
        return "thumbs_up" if direction[1] < 0 else "thumbs_down"

    if not fingers and any(hand.distance(joints[3], joints[0]) > 0.5 for joints in _FINGERS.values()):
        return None  # curved but not closed, like a C or an O

    return _BY_FINGERS.get(fingers)
