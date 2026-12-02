"""File-based liveness heartbeat for workers.

Workers touch a file while their consume loop runs; the Docker healthcheck
runs ``python -m shared.health <path> <max_age_seconds>`` to check it is fresh.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path


def touch(path: str | Path) -> None:
    Path(path).touch()


def is_fresh(path: str | Path, max_age_seconds: float, now: float | None = None) -> bool:
    try:
        mtime = Path(path).stat().st_mtime
    except FileNotFoundError:
        return False
    now = time.time() if now is None else now
    return now - mtime <= max_age_seconds


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write("usage: python -m shared.health <heartbeat_file> <max_age_seconds>\n")
        return 2
    return 0 if is_fresh(argv[0], float(argv[1])) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
