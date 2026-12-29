"""Shared locations for the standalone repository and the original offline bundle."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEWM = Path(os.environ.get("CHANGEJEPA_LEWM", ROOT / "lewm")).expanduser().resolve()
WEIGHTS = ROOT / "weights"

# The offline bundle has code/ and weights/ next to each other.
if ROOT.name == "code" and not WEIGHTS.exists() and (ROOT.parent / "weights").is_dir():
    WEIGHTS = ROOT.parent / "weights"
