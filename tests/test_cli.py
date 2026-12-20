"""End-to-end CLI tests for the Program Profiling standalone package."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str, cwd: Path | None = None, input_text: str | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "program_profiling", *args],
        cwd=str(cwd or ROOT),
        env=env,
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )


def test_version_and_help():
    r = run_cli("version")
    assert r.returncode == 0, r.stderr
    assert "program-profiling 1.0.0" in r.stdout
    r = run_cli("--help")
    assert r.returncode == 0
    for word in ("run", "loads", "validate", "fidelity", "benchmark", "doctor"):
        assert word in r.stdout


def test_loads_and_init(tmp_path: Path):
    r = run_cli("loads", "--names")
    assert r.returncode == 0, r.stderr
    names = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    assert "heterogeneous-flow" in names
    assert len(names) >= 50

    r = run_cli("loads", "heterogeneous-flow")
    assert r.returncode == 0
    assert json.loads(r.stdout)["name"] == "heterogeneous-flow"

    dest = tmp_path / "my-load.json"
    r = run_cli("init", "--load", "loop-unit-short", "--out", str(dest))
    assert r.returncode == 0, r.stderr
    assert json.loads(dest.read_text(encoding="utf-8"))["name"] == "loop-unit-short"
    r = run_cli("init", "--load", "loop-unit-short", "--out", str(dest))
    assert r.returncode == 1
    r = run_cli("init", "--load", "loop-unit-short", "--out", str(dest), "--force")
    assert r.returncode == 0


def test_mock_run_validate_report(tmp_path: Path):
    run_dir = tmp_path / "run"
    r = run_cli(
        "run", "--load", "loop-unit-short", "--engine", "mock",
        "--out-dir", str(run_dir), "--run-id", "t", "--no-fidelity",
    )
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1])
    assert payload["validation_ok"] is True
    assert (run_dir / "t" / "run.json").is_file()
    assert (run_dir / "t" / "validation.json").is_file()

    r = run_cli("validate", "--run", str(run_dir / "t"))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["ok"] is True

    r = run_cli("report", "summary", str(run_dir / "t"))
    assert r.returncode == 0, r.stderr
    assert "# Run summary" in r.stdout


def test_example_custom_load_and_fidelity(tmp_path: Path):
    run_dir = tmp_path / "custom"
    r = run_cli(
        "run", "--load", "examples/custom-load.json", "--engine", "mock",
        "--out-dir", str(run_dir), "--run-id", "t", "--no-fidelity",
    )
    assert r.returncode == 0, r.stderr
    r = run_cli("validate", "--run", str(run_dir / "t"))
    assert r.returncode == 0, r.stderr
    r = run_cli("fidelity", "--run", str(run_dir / "t"), "--summary")
    assert r.returncode == 0, r.stderr
    assert "\"verdict\"" in r.stdout


def test_multi_run(tmp_path: Path):
    run_dir = tmp_path / "multi"
    r = run_cli(
        "run", "--load", "multi-hetero", "--engine", "multi",
        "--out-dir", str(run_dir), "--run-id", "t", "--no-fidelity",
    )
    assert r.returncode == 0, r.stderr
    r = run_cli("validate", "--run", str(run_dir / "t"))
    assert r.returncode == 0, r.stderr


def test_doctor_and_benchmark_list():
    r = run_cli("doctor", "--json")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["ok"] is True
    assert d["version"] == "1.0.0"
    r = run_cli("benchmark", "list")
    assert r.returncode == 0, r.stderr
    assert "loop-unit-short" in r.stdout


def test_unknown_command():
    r = run_cli("nope")
    assert r.returncode == 2
    assert "unknown command" in r.stderr
