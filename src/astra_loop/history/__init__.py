"""Imports for reports that still replay the archived Run 1 code."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUN1_SOURCE_ROOT = PROJECT_ROOT / "docs/astra-trials/run-1/source"
__path__.append(str(RUN1_SOURCE_ROOT / "src/astra_loop"))
