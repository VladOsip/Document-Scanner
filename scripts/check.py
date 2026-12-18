"""Run every quality gate with one command: ruff, mypy (strict on src/), default pytest suite.

    python scripts/check.py
"""

from __future__ import annotations

import subprocess
import sys

GATES = [
    ("ruff", [sys.executable, "-m", "ruff", "check", "."]),
    ("mypy", [sys.executable, "-m", "mypy"]),
    ("pytest", [sys.executable, "-m", "pytest", "-q"]),
]


def main() -> int:
    failed = []
    for name, command in GATES:
        print(f"==> {name}", flush=True)
        if subprocess.call(command) != 0:
            failed.append(name)
    print("all gates passed" if not failed else f"FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
