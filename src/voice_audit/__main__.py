"""Module execution hook for `python -m voice_audit`.

Invariant: Delegates strictly to voice_audit.cli.main and propagates its exit code.
"""

from __future__ import annotations

import sys

from voice_audit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
