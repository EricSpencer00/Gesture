"""Builds the macOS app: pip install py2app && python setup.py py2app"""

from setuptools import setup

setup(
    name="Gesture",
    app=["app.py"],
    options={
        "py2app": {
            "argv_emulation": False,  # avoids Carbon
            "packages": ["gesture", "cv2", "mediapipe", "pyautogui", "rubicon", "certifi"],
            "plist": {
                # macOS closes an app that opens the camera without this text.
                "NSCameraUsageDescription": "Gesture watches your hand to control the computer.",
            },
        }
    },
)
