"""Allow ``python -m void_companion`` to launch the desktop companion."""

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
