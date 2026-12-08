#!/usr/bin/env python3
"""Leadpoet SN71 miner menu: submit OpenRouter and Deepline keys, view them, raise or stop them.

    python3 miner.py
    python3 miner.py --wallet-name miner --hotkey-name default
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab_arena.miner_cli import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
