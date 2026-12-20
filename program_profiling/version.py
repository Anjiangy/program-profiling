# -*- coding: utf-8 -*-
"""Program Profiling release version (single source for manifests, benchmark, release docs)."""
import hashlib
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    with open(os.path.join(_HERE, "VERSION"), encoding="utf-8") as _f:
        HARNESS_VERSION = _f.read().strip() or "0.0.0"
except Exception:
    HARNESS_VERSION = "0.0.0"

RELEASE_DATE = "2026-12-20"

# Every module/asset that influences generated events or benchmark metrics.
# Run, loop, multi, simulation, timing and schema code must all be covered so a
# baseline/config fingerprint cannot claim reproducibility for stale source.
SOURCE_FILES = (
    "run.py", "loop.py", "multi.py", "tools.py", "tool_time.py", "tool_time.json",
    "arrival.py", "pauses.py", "pred_online.py", "pred_model.json", "sim.py",
    "trajectory.py", "tool_joint.py", "events_schema.py", "workload.py",
    "version.py", "VERSION", "backend_info.py", "phases.py", "tasks.py",
)


def source_sha256():
    """Return {relative_name: sha256} for all behaviour-affecting Program Profiling files."""
    out = {}
    for name in SOURCE_FILES:
        path = os.path.join(_HERE, name)
        try:
            with open(path, "rb") as f:
                out[name] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            out[name] = None
    return out
