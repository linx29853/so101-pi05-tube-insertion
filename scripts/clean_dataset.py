"""Compatibility entry point for the original cleaning script."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from soarm101_pi05.cleaning import (
    detect_static_segments,
    main,
    plan,
    validate,
    window,
)

__all__ = ["detect_static_segments", "main", "plan", "validate", "window"]

if __name__ == "__main__":
    main()
