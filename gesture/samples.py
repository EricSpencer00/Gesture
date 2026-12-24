"""Recorded hands on disk: one JSON object per line. Used for fixtures and training data."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .landmarks import Hand


@dataclass(frozen=True)
class Sample:
    label: str
    signer: str
    hand: Hand


def load(path: str | Path) -> Iterator[Sample]:
    with open(path, encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                hand = Hand(row["points"], row["handedness"], row["aspect"])
                yield Sample(row["label"], row["signer"], hand)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: bad sample: {error!r}") from error


def dump(sample: Sample) -> str:
    return json.dumps(
        {
            "label": sample.label,
            "signer": sample.signer,
            "handedness": sample.hand.handedness,
            "aspect": round(sample.hand.aspect, 5),
            "points": sample.hand.points.round(5).tolist(),
        }
    )


def append(path: str | Path, samples: Iterable[Sample]) -> None:
    with open(path, "a", encoding="utf-8") as out:
        out.writelines(dump(sample) + "\n" for sample in samples)
