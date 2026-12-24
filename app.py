"""Entry point for the macOS app bundle. In a terminal, use `python -m gesture`."""

import sys

if sys.platform == "darwin":
    import stubs  # noqa: F401  lets py2app find rubicon

from gesture.app import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["run"]))
