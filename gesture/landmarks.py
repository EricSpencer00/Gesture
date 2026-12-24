"""The hand representation shared by the tracker, gesture rules and speller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)  # fmt: skip


@dataclass(frozen=True)
class Hand:
    """One detected hand.

    ``points`` is a (21, 3) array in units of image height, so that a hand keeps
    its shape whatever the camera's aspect ratio. y grows downwards.
    ``handedness`` is the person's real hand, given an image that is *not*
    mirrored.
    """

    points: np.ndarray
    handedness: str = "Right"
    aspect: float = 1.0  # image width / height

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float64)
        if points.shape != (21, 3):
            raise ValueError(f"expected 21 landmarks of x, y, z; got shape {points.shape}")
        if not np.isfinite(points).all():
            raise ValueError("landmarks must be finite")
        if self.handedness not in ("Left", "Right"):
            raise ValueError(f"handedness must be Left or Right, not {self.handedness!r}")
        object.__setattr__(self, "points", points)

    @classmethod
    def from_normalized(cls, points, handedness: str, width: int, height: int) -> Hand:
        """Build from MediaPipe's image-normalized landmarks (x and z are per width)."""
        aspect = width / height
        scaled = np.asarray(points, dtype=np.float64) * (aspect, 1.0, aspect)
        return cls(scaled, handedness, aspect)

    @property
    def scale(self) -> float:
        """A hand size that does not change much as fingers move."""
        p = self.points
        palm = np.linalg.norm(p[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]] - p[WRIST], axis=1)
        return max(float(palm.mean()), 1e-6)

    def distance(self, a: int, b: int) -> float:
        """Distance between two landmarks, in hand sizes."""
        return float(np.linalg.norm(self.points[a] - self.points[b])) / self.scale

    def normalized(self) -> np.ndarray:
        """Wrist at the origin, unit size, and left hands mirrored to look like right ones.

        Rotation is kept on purpose: it is what separates a G from a D.
        """
        points = (self.points - self.points[WRIST]) / self.scale
        if self.handedness == "Left":
            points = points * (-1.0, 1.0, 1.0)
        return points
