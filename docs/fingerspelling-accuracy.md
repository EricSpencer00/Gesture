# Fingerspelling accuracy

Written by `scripts/train_fingerspelling.py`; do not edit by hand.

**95.6% on people the model has never seen**, over 23 static letters, 7 signers and 1,610 images. Individual signers range from 89.6% to 100.0%.

Each signer was left out in turn, with the regularization chosen on the remaining signers only. Mixing the same people into training and test gives 99.9%; that number is flattering, because each person's ten images of a letter are nearly identical, and is shown only for comparison with projects that report it.

## What it cannot do

- **J and Z** are drawn in the air. A model that sees one frame cannot read them.
- **T** is missing. The public dataset's T has the index finger held out, while the ASL T is a fist with the thumb between the index and middle fingers. Training on it would teach the wrong sign. A real T will usually be read as some other letter. The README says how to record your own.
- **It does not know when it is wrong about a new shape.** For a hand shape it was never taught, it still gives a confident letter most of the time (see the last table), so expect stray letters when you are not signing.
- The images are single frames, one right hand each, taken in what looks like one room with one camera. Expect lower accuracy on your webcam. Left hands are mirrored, but were not measured.
- Seven signers is few, so the average could easily be several points off for the wider public.
- The features (one compares crossed fingers, for R and U) were designed after looking at errors on these same signers, so the result is slightly optimistic.
- This reads letters, not signs. It is not an ASL translator.

## By signer

| Left-out signer | Accuracy |
| --- | --- |
| user_10 | 96.5% |
| user_3 | 99.1% |
| user_4 | 97.0% |
| user_5 | 90.0% |
| user_6 | 100.0% |
| user_7 | 97.0% |
| user_9 | 89.6% |

## By letter

Recall: how many of the letter's images were read correctly. Precision: how often the model was right when it said the letter.

| Letter | Recall | Precision |
| --- | --- | --- |
| A | 97% | 91% |
| B | 100% | 99% |
| C | 84% | 91% |
| D | 97% | 85% |
| E | 99% | 100% |
| F | 100% | 100% |
| G | 86% | 98% |
| H | 94% | 100% |
| I | 100% | 100% |
| K | 91% | 100% |
| L | 100% | 100% |
| M | 99% | 100% |
| N | 97% | 99% |
| O | 93% | 83% |
| P | 100% | 100% |
| Q | 99% | 100% |
| R | 90% | 98% |
| S | 94% | 89% |
| U | 99% | 86% |
| V | 100% | 100% |
| W | 91% | 100% |
| X | 99% | 87% |
| Y | 90% | 100% |

## Most common mistakes

| Shown | Read as | Images |
| --- | --- | --- |
| C | O | 11 |
| G | X | 10 |
| R | U | 6 |
| K | D | 6 |
| O | C | 5 |
| Y | D | 5 |
| W | U | 5 |
| S | A | 4 |
| H | S | 4 |
| A | S | 2 |

## Confidence threshold

Below the threshold the speller shows `?` and adds nothing. The last column uses the dataset's non-ASL T images as a hand shape the model was never taught, and shows how often it wrongly gives a letter for them.

| Threshold | Images answered | Accuracy when answered | Unknown shape accepted |
| --- | --- | --- | --- |
| 0.0 | 100.0% | 95.6% | 100.0% |
| 0.5 | 98.9% | 96.2% | 98.6% |
| 0.6 | 96.6% | 96.7% | 94.5% |
| 0.7 | 94.0% | 97.4% | 92.7% |
| 0.8 | 90.7% | 98.2% | 91.6% |
| 0.9 | 85.0% | 98.6% | 87.1% |
