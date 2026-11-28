"""Allow running via `python3 -m scripts.r8x_diff`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
