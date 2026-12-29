"""``python -m freezereplay`` is the same as ``freezereplay``."""

from freezereplay.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
