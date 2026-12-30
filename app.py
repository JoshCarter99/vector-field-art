"""Run the studio with editable vector fields and fixed, per-piece relief designs."""

import sys
from pathlib import Path

# Cloud may install pyproject.toml as a wheel. Prefer the checkout so source-only
# GitHub updates do not keep importing the previous installed wheel's modules.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vector_field_art.ui.app import main  # noqa: E402

main()
