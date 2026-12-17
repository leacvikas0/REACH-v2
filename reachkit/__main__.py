"""Allow `python -m reachkit` CLI execution."""
from reachkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
