"""Download USPTO splits into data/raw."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reaction_gnn.data.download_uspto import main  # noqa: E402


if __name__ == "__main__":
    main()
