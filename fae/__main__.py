"""Package entry point so `python -m fae` works without installation."""

from .cli import main

raise SystemExit(main())
