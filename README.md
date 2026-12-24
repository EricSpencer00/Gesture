# Gesture

Control your Mac with hand gestures, and turn ASL fingerspelling into text. Everything runs on your
computer from an ordinary webcam.

## Install

Needs Python 3.11 or later, and a Mac with Apple silicon (MediaPipe has no build for Intel Macs).

```sh
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

macOS will ask to let your terminal use the **camera**. To move the mouse and press keys it also needs
**Accessibility** permission, in System Settings > Privacy & Security. The first run downloads
MediaPipe's hand model (8 MB).

## Control the computer

```sh
python -m gesture run --dry-run   # try it: prints actions and does nothing
python -m gesture run
```

Hold a gesture for 0.4 seconds. By default:

| Gesture | Action |
| --- | --- |
| `point` (index finger) | move the cursor |
| `pinch` (thumb and index touch, other fingers out) | click |
| `open_palm` | space bar |
| `thumbs_up`, `thumbs_down` | volume up, down |
| `victory`, `three` (fingers out) | scroll down, up |
| `call_me` (thumb and little finger) | open Safari |
| `fist` | nothing; map it if you like |

**To stop**, press `q` in the preview window or push the mouse into a corner of the screen.

To change the mapping, copy [`gesture/default_config.toml`](gesture/default_config.toml) to
`~/.config/gesture/config.toml` and edit it; the file lists every action. `python -m gesture check`
finds mistakes in it.

Voice commands ("open Safari", "what time is it") are off by default because they send audio to Google.
To use them: `pip install -r requirements-voice.txt`, then `python -m gesture run --voice`.

## Fingerspelling

```sh
python -m gesture spell
```

Hold each letter for 0.7 seconds. Lower your hand briefly to double a letter, or for over a second to
end the word. Backspace deletes.

The model reads **23 letters, with 95.6% accuracy on people it had never seen**, measured on seven
signers in one room. Expect less on your own camera. It cannot read **J** and **Z**, which are drawn in
the air, or **T**, which the public dataset signs in a non-ASL way. It also tends to give a confident
letter for hand shapes that are not letters. See the
[accuracy report](docs/fingerspelling-accuracy.md).

### Train it, or teach it T

```sh
pip install -r requirements-dev.txt
git clone https://github.com/mon95/Sign-Language-and-Static-gesture-recognition-using-sklearn dataset
python -m scripts.extract_landmarks dataset/Dataset.zip data/letters.jsonl
python -m gesture record T data/mine.jsonl --signer your-name   # space saves a sample
python -m scripts.train_fingerspelling data/letters.jsonl data/mine.jsonl
```

This replaces the model and rewrites the report. If only one person recorded T, the report will show 0%
for it: there is nobody else to learn it from when that person is left out.

## Development

```sh
python -m pytest                 # uses recorded landmarks; no camera needed
GESTURE_E2E=1 python -m pytest   # also runs MediaPipe on real photos (downloads them)
```

`--source video.mp4` replaces the camera in any command.
