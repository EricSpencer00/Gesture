"""Optional voice commands. Audio is sent to Google's speech service."""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time


def respond(command: str) -> tuple[str, list[str] | None]:
    """What to say back to a command, and the program to run for it, if any."""
    if match := re.fullmatch(r"open ([\w .-]+)", command.strip(), re.IGNORECASE):
        app = match[1].strip().title()
        return f"Opening {app}", ["open", "-a", app]
    if "what time" in command.lower():
        return time.strftime("The time is %H:%M"), None
    return "Command not recognized", None


def _listen() -> None:
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Voice control: listening")
        while True:
            try:
                command = recognizer.recognize_google(recognizer.listen(source, timeout=5))
            except (sr.WaitTimeoutError, sr.UnknownValueError):
                continue
            except sr.RequestError as error:
                print(f"voice error: {error}", file=sys.stderr)
                time.sleep(5)
                continue
            print("Heard:", command)
            reply, argv = respond(command)
            if argv:
                subprocess.run(argv, check=False)
            subprocess.run(["say", "--", reply], check=False)


def start() -> None:
    def guarded() -> None:
        try:
            _listen()
        except Exception as error:  # a missing microphone must not stop gesture control
            print(f"voice control stopped: {error!r}", file=sys.stderr)

    threading.Thread(target=guarded, daemon=True, name="voice").start()
