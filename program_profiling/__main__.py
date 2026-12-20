"""Allow ``python -m program_profiling``."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
