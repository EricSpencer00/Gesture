"""Train the fingerspelling model and write its accuracy report.

    python -m scripts.train_fingerspelling data/letters.jsonl [data/mine.jsonl ...]

Accuracy is measured on people the model has never seen: each signer in turn is
left out, the regularization is chosen using only the other signers, and the
left-out signer is then scored once. The saved model is trained on everyone.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from gesture import samples
from gesture.features import features_from_points
from gesture.fingerspell import MODEL_PATH, LetterModel

DOCS = Path(__file__).parents[1] / "docs"
STRENGTHS = (0.01, 0.03, 0.1, 0.3, 1.0)  # inverse regularization
COPIES = 4
THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)
# The public dataset's T has the index finger held out. The ASL T is a fist with the
# thumb between index and middle finger, so those images would teach the wrong sign.
WRONG_T = "user_"


def augment(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tilt by about 10 degrees, stretch by about 5% and jitter each landmark."""
    n = len(points)
    angle = np.radians(rng.normal(0, 10, n))
    turn = np.zeros((n, 3, 3))
    turn[:, 0, 0] = turn[:, 1, 1] = np.cos(angle)
    turn[:, 1, 0] = np.sin(angle)
    turn[:, 0, 1] = -turn[:, 1, 0]
    turn[:, 2, 2] = 1
    turned = np.einsum("nij,nkj->nki", turn, points)
    return turned * rng.normal(1, 0.05, (n, 1, 3)) + rng.normal(0, 0.02, points.shape)


def fit(points: np.ndarray, labels: np.ndarray, strength: float) -> LetterModel:
    rng = np.random.default_rng(0)
    x = features_from_points(np.concatenate([points, *(augment(points, rng) for _ in range(COPIES))]))
    y = np.tile(labels, COPIES + 1)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=strength, max_iter=1000).fit(scaler.transform(x), y)
    return LetterModel(model.classes_, scaler.mean_, scaler.scale_, model.coef_, model.intercept_)


def predict(model: LetterModel, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = model.probabilities(features_from_points(points))
    return np.array(model.labels)[p.argmax(1)], p.max(1)


def accuracy_without(points, labels, train, test, strength) -> float:
    return float((predict(fit(points[train], labels[train], strength), points[test])[0] == labels[test]).mean())


def choose_strengths(pool, points, labels, signers) -> dict[str | None, float]:
    """The best strength for each left-out signer, judged without them; None leaves nobody out."""
    names = sorted(set(signers))
    # Leaving out {a, b} serves both a's inner loop and b's, so fit each pair once.
    pairs = {frozenset({a, b}) for a in names for b in names}
    jobs = [(pair, who, c) for pair in pairs for who in pair for c in STRENGTHS]
    scores = pool(
        delayed(accuracy_without)(points, labels, ~np.isin(signers, list(pair)), signers == who, c)
        for pair, who, c in jobs
    )
    table = {(pair, who, c): score for (pair, who, c), score in zip(jobs, scores, strict=True)}
    best = {None: max(STRENGTHS, key=lambda c: sum(table[frozenset({n}), n, c] for n in names))}
    for out in names:
        inner = [n for n in names if n != out]
        best[out] = max(STRENGTHS, key=lambda c: sum(table[frozenset({out, n}), n, c] for n in inner))
    return best


def evaluate(points, labels, signers, other_points) -> tuple[dict, float]:
    names = sorted(set(signers))
    with Parallel(n_jobs=-1) as pool:
        best = choose_strengths(pool, points, labels, signers)
        models = pool(delayed(fit)(points[signers != n], labels[signers != n], best[n]) for n in names)
        folds = StratifiedKFold(5, shuffle=True, random_state=0).split(points, labels)
        mixed = pool(delayed(accuracy_without)(points, labels, a, b, best[None]) for a, b in folds)

    predicted, confidence = np.empty_like(labels), np.zeros(len(labels))
    for name, model in zip(names, models, strict=True):
        mask = signers == name
        predicted[mask], confidence[mask] = predict(model, points[mask])
    right = predicted == labels
    others = np.concatenate([predict(m, other_points)[1] for m in models]) if len(other_points) else None

    letters = {}
    for letter in sorted(set(labels)):
        true, called = labels == letter, predicted == letter
        letters[str(letter)] = {
            "recall": float(right[true].mean()),
            "precision": float(right[called].mean()) if called.any() else None,
            "images": int(true.sum()),
        }
    by_signer = {str(n): float(right[signers == n].mean()) for n in names}
    confusions = Counter(zip(labels[~right].tolist(), predicted[~right].tolist(), strict=True))
    thresholds = []
    for t in THRESHOLDS:
        kept = confidence >= t
        row = {"min_confidence": t, "answered": float(kept.mean()), "accuracy": float(right[kept].mean())}
        if others is not None:
            row["unknown_shape_accepted"] = float((others >= t).mean())
        thresholds.append(row)
    metrics = {
        "samples": len(labels),
        "signers": len(names),
        "letters": len(letters),
        "unseen_signer_accuracy": float(right.mean()),
        "unseen_signer_std": float(np.std(list(by_signer.values()), ddof=1)),
        "same_signers_random_split_accuracy": float(np.mean(mixed)),
        "chosen_strengths": {str(k): v for k, v in best.items() if k},
        "by_signer": by_signer,
        "by_letter": letters,
        "confusions": [[a, b, n] for (a, b), n in confusions.most_common()],
        "thresholds": thresholds,
    }
    return metrics, best[None]


def report(m: dict) -> str:
    def table(head: list[str], rows) -> list[str]:
        lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]

    low = min(m["by_signer"].values())
    high = max(m["by_signer"].values())
    has_unknown = "unknown_shape_accepted" in m["thresholds"][0]
    return "\n".join(
        [
            "# Fingerspelling accuracy",
            "",
            "Written by `scripts/train_fingerspelling.py`; do not edit by hand.",
            "",
            f"**{m['unseen_signer_accuracy']:.1%} on people the model has never seen**, over "
            f"{m['letters']} static letters, {m['signers']} signers and {m['samples']:,} images. "
            f"Individual signers range from {low:.1%} to {high:.1%}.",
            "",
            "Each signer was left out in turn, with the regularization chosen on the remaining signers only. "
            f"Mixing the same people into training and test gives {m['same_signers_random_split_accuracy']:.1%}; "
            "that number is flattering, because each person's ten images of a letter are nearly identical, "
            "and is shown only for comparison with projects that report it.",
            "",
            "## What it cannot do",
            "",
            "- **J and Z** are drawn in the air. A model that sees one frame cannot read them.",
            "- **T** is missing. The public dataset's T has the index finger held out, while the ASL T is a "
            "fist with the thumb between the index and middle fingers. Training on it would teach the wrong sign. "
            "A real T will usually be read as some other letter. The README says how to record your own.",
            "- **It does not know when it is wrong about a new shape.** For a hand shape it was never taught, it still "
            "gives a confident letter most of the time (see the last table), so expect stray letters when you are "
            "not signing.",
            "- The images are single frames, one right hand each, taken in what looks like one room with one "
            "camera. Expect lower accuracy on your webcam. Left hands are mirrored, but were not measured.",
            "- Seven signers is few, so the average could easily be several points off for the wider public.",
            "- The features (one compares crossed fingers, for R and U) were designed after looking at errors "
            "on these same signers, so the result is slightly optimistic.",
            "- This reads letters, not signs. It is not an ASL translator.",
            "",
            "## By signer",
            "",
            *table(["Left-out signer", "Accuracy"], ([n, f"{a:.1%}"] for n, a in m["by_signer"].items())),
            "## By letter",
            "",
            "Recall: how many of the letter's images were read correctly. "
            "Precision: how often the model was right when it said the letter.",
            "",
            *table(
                ["Letter", "Recall", "Precision"],
                (
                    [k, f"{v['recall']:.0%}", "–" if v["precision"] is None else f"{v['precision']:.0%}"]
                    for k, v in m["by_letter"].items()
                ),
            ),
            "## Most common mistakes",
            "",
            *table(["Shown", "Read as", "Images"], ([a, b, str(n)] for a, b, n in m["confusions"][:10])),
            "## Confidence threshold",
            "",
            "Below the threshold the speller shows `?` and adds nothing."
            + (
                " The last column uses the dataset's non-ASL T images as a hand shape the model was never "
                "taught, and shows how often it wrongly gives a letter for them."
                if has_unknown
                else ""
            ),
            "",
            *table(
                ["Threshold", "Images answered", "Accuracy when answered"] + ["Unknown shape accepted"] * has_unknown,
                (
                    [f"{r['min_confidence']:.1f}", f"{r['answered']:.1%}", f"{r['accuracy']:.1%}"]
                    + ([f"{r['unknown_shape_accepted']:.1%}"] if has_unknown else [])
                    for r in m["thresholds"]
                ),
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--docs", type=Path, default=DOCS)
    args = parser.parse_args()

    data = [s for path in args.samples for s in samples.load(path)]
    points = np.array([s.hand.normalized() for s in data])
    labels, signers = np.array([s.label for s in data]), np.array([s.signer for s in data])
    wrong = (labels == "T") & np.char.startswith(signers, WRONG_T)
    if len(set(signers)) < 3:
        raise SystemExit("need samples from at least 3 signers")
    metrics, strength = evaluate(points[~wrong], labels[~wrong], signers[~wrong], points[wrong])

    fit(points[~wrong], labels[~wrong], strength).save(args.model)
    args.docs.mkdir(parents=True, exist_ok=True)
    (args.docs / "fingerspelling-metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    (args.docs / "fingerspelling-accuracy.md").write_text(report(metrics), encoding="utf-8")
    print(f"unseen signers {metrics['unseen_signer_accuracy']:.1%}; model saved to {args.model}")


if __name__ == "__main__":
    main()
