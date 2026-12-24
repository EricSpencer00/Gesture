"""Landmarks to the feature vector used by the fingerspelling model."""

from __future__ import annotations

import numpy as np

from .landmarks import Hand

_CHAINS = tuple((0, *range(start, start + 4)) for start in (1, 5, 9, 13, 17))
_TRIPLES = np.array([c[i : i + 3] for c in _CHAINS for i in range(3)])
# Thumb tip against every finger joint (tells A, S, M, N, E apart), then neighbouring tips.
_PAIRS = np.array([(4, j) for j in range(5, 21)] + [(8, 12), (12, 16), (16, 20), (8, 16), (8, 20)])

FEATURE_COUNT = 60 + len(_TRIPLES) + len(_PAIRS) + 1


def features_from_points(points: np.ndarray) -> np.ndarray:
    """(..., 21, 3) normalized points to (..., FEATURE_COUNT) features."""
    points = np.asarray(points, dtype=np.float64)
    a, b, c = (points[..., _TRIPLES[:, i], :] for i in range(3))
    u, v = a - b, c - b
    norms = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    cosines = (u * v).sum(-1) / np.maximum(norms, 1e-9)
    gaps = np.linalg.norm(points[..., _PAIRS[:, 0], :] - points[..., _PAIRS[:, 1], :], axis=-1)
    # Index tip relative to middle tip, along the knuckles: changes sign when they cross (R vs U).
    knuckles = points[..., 5, :] - points[..., 9, :]
    knuckles = knuckles / np.maximum(np.linalg.norm(knuckles, axis=-1, keepdims=True), 1e-9)
    crossing = ((points[..., 8, :] - points[..., 12, :]) * knuckles).sum(-1, keepdims=True)
    coords = points[..., 1:, :].reshape(*points.shape[:-2], 60)
    return np.concatenate([coords, cosines, gaps, crossing], axis=-1)


def extract(hand: Hand) -> np.ndarray:
    return features_from_points(hand.normalized())
