from __future__ import annotations

import sys
from pathlib import Path


ROOT = (Path(sys.executable).resolve().parent if "__compiled__" in globals()
        else Path(__file__).resolve().parents[1])
