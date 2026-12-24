# Recorded landmarks

Real MediaPipe output for real photos, one hand per line, written by `scripts/build_fixtures.py`.

- `gestures.jsonl`: from the public test images of
  [MediaPipe](https://github.com/google-ai-edge/mediapipe), plus a few hands from the dataset below.
  The label `none` marks shapes that must not trigger any gesture.
- `letters.jsonl`: one hand for each static ASL letter except T, all from one signer (`user_3`) of
  [this dataset](https://github.com/mon95/Sign-Language-and-Static-gesture-recognition-using-sklearn).
  The shipped model was trained on this signer, so these check that the model loads and runs correctly.
  They do **not** measure accuracy; see `docs/fingerspelling-accuracy.md` for that.

`signer` names the source photo or person. The dataset has no licence, so only these few landmark
coordinates are included, and no images.
