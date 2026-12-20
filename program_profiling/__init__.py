"""Program Profiling: reproducible program life-flow generation for LLM serving.

The public surface is the ``program-profiling`` CLI (see :mod:`cli`).
Legacy event/schema identifiers such as ``harness-events/v3`` and manifest
fields such as ``harness_version`` are kept unchanged for compatibility with
existing logs and analysis tools.
"""

from __future__ import annotations

from pathlib import Path


def _read_version() -> str:
    try:
        text = (Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip()
        return text or "0.0.0"
    except OSError:
        return "0.0.0"


__version__ = _read_version()

__all__ = ["__version__"]
