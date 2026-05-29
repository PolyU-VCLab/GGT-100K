"""Ensure the bundled Recognize-Anything (`ram`) package is importable."""
from __future__ import annotations

import sys
from pathlib import Path

_FLUX_DIR = Path(__file__).resolve().parent


def ensure_ram_on_path() -> Path:
    ram_pkg = _FLUX_DIR / "ram" / "__init__.py"
    if not ram_pkg.is_file():
        raise ModuleNotFoundError(
            f"Bundled RAM code not found at {_FLUX_DIR / 'ram'}. "
            "Expected flux-controlnet/ram/ (Recognize Anything inference code)."
        )
    flux_s = str(_FLUX_DIR)
    if flux_s not in sys.path:
        sys.path.insert(0, flux_s)
    return _FLUX_DIR
