"""Module entrypoint for `python -m agent_farm`."""

import sys

from agent_farm.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
