#!/usr/bin/env python3
"""Program Profiling command-line interface.

This module is the single shell entry point for the Program Profiling tool.
It wraps the existing execution, validation, fidelity and benchmark engines
under one command while keeping the underlying scripts usable directly.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOADS = HERE / "loads"
VERSION_FILE = HERE / "VERSION"
SCRIPTS = {
    "run": HERE / "run.py",
    "validate": HERE / "events_schema.py",
    "fidelity": HERE / "fidelity.py",
    "report": HERE / "report.py",
    "benchmark": HERE / "benchmark.py",
    "replay": HERE / "replay.py",
    "outcome-report": HERE / "outcome_report.py",
}

EXAMPLES = """\
常用示例：
  program-profiling loads
  program-profiling loads heterogeneous-flow
  program-profiling run --load heterogeneous-flow --engine mock --out-dir logs --run-id demo
  program-profiling run --load heterogeneous-flow --engine multi --out-dir logs --run-id demo-multi
  program-profiling validate --run logs/demo
  program-profiling fidelity --run logs/demo --summary
  program-profiling report summary logs/demo
  program-profiling benchmark list
  program-profiling doctor
"""


def _version() -> str:
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip() or "0.0.0"
    except OSError:
        return "0.0.0"


def _resolve_load(value: str) -> Path:
    """Resolve a load path or a built-in load name."""
    raw = value.strip()
    candidates = []
    direct = Path(raw).expanduser()
    if direct.is_file():
        return direct.resolve()
    candidates.append(direct)
    if not raw.endswith(".json"):
        candidates.append(Path(raw + ".json"))
    for base in (LOADS, ROOT / "loads", ROOT):
        for c in (Path(raw), Path(raw + ".json") if not raw.endswith(".json") else Path(raw)):
            candidates.append(base / c)
    for c in candidates:
        try:
            if c.is_file():
                return c.resolve()
        except OSError:
            continue
    names = ", ".join(p.stem for p in sorted(LOADS.glob("*.json")))
    raise SystemExit(
        f"[program-profiling] load not found: {value!r}\n"
        f"  pass a path or one of: {names}"
    )


def _resolve_run_args(args: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        token = args[i]
        if token == "--load":
            if i + 1 >= len(args):
                raise SystemExit("[program-profiling] --load requires a value")
            out += ["--load", str(_resolve_load(args[i + 1]))]
            i += 2
            continue
        if token.startswith("--load="):
            out.append("--load=" + str(_resolve_load(token.split("=", 1)[1])))
            i += 1
            continue
        out.append(token)
        i += 1
    return out


def _run_script(key: str, args: list[str]) -> int:
    script = SCRIPTS.get(key)
    if script is None or not script.is_file():
        print(f"[program-profiling] internal error: missing script for {key!r}", file=sys.stderr)
        return 2
    env = os.environ.copy()
    env["PYTHONPATH"] = str(HERE) + os.pathsep + str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.call([sys.executable, str(script), *args], env=env)


def _load_meta(path: Path) -> dict:
    meta = {
        "name": path.stem,
        "path": str(path),
        "programs": None,
        "turns": None,
        "max_steps": None,
        "tool_time_model": None,
        "task_set": None,
        "description": "",
    }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - malformed user data
        meta["error"] = str(exc)
        return meta
    if not isinstance(data, dict):
        return meta
    meta["programs"] = data.get("programs")
    meta["turns"] = data.get("turns")
    meta["max_steps"] = data.get("max_steps")
    meta["tool_time_model"] = data.get("tool_time_model")
    meta["task_set"] = data.get("task_set")
    meta["description"] = str(data.get("desc") or data.get("description") or data.get("name") or "")
    return meta


def _shorten(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: max(0, width - 1)] + "…"


def _print_table(rows: list[dict]) -> None:
    headers = ("NAME", "PROGRAMS", "TURNS", "STEPS", "TOOL MODE", "DESCRIPTION")
    body = []
    for m in rows:
        body.append((
            str(m.get("name")),
            "-" if m.get("programs") is None else str(m.get("programs")),
            "-" if m.get("turns") is None else str(m.get("turns")),
            "-" if m.get("max_steps") is None else str(m.get("max_steps")),
            "-" if m.get("tool_time_model") is None else str(m.get("tool_time_model")),
            _shorten(str(m.get("description") or ""), 86),
        ))
    widths = [max(len(headers[i]), *[len(r[i]) for r in body]) if body else len(headers[i])
              for i in range(len(headers))]
    widths[-1] = min(widths[-1], 86)
    fmt = "  ".join("{:<%d}" % w for w in widths)
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for r in body:
        print(fmt.format(*r))


def _cmd_loads(args: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="program-profiling loads",
        description="List built-in loads or print one load JSON.",
    )
    ap.add_argument("name", nargs="?", help="built-in load name (without .json)")
    ap.add_argument("--json", action="store_true", help="print JSON")
    ap.add_argument("--names", action="store_true", help="print load names only")
    a = ap.parse_args(args)
    if a.name:
        p = _resolve_load(a.name)
        sys.stdout.write(p.read_text(encoding="utf-8"))
        if not p.read_text(encoding="utf-8").endswith("\n"):
            sys.stdout.write("\n")
        return 0
    files = sorted(LOADS.glob("*.json"))
    if a.names:
        for p in files:
            print(p.stem)
        return 0
    rows = [_load_meta(p) for p in files]
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        _print_table(rows)
    return 0


def _cmd_run(args: list[str]) -> int:
    if not args or args[0] in ("-h", "--help"):
        return _run_script("run", args or ["--help"])
    return _run_script("run", _resolve_run_args(args))


def _expand_event_patterns(patterns: list[str]) -> list[str]:
    files: list[str] = []
    for pat in patterns:
        p = Path(pat).expanduser()
        if p.is_dir():
            top = p / "events.jsonl"
            if top.is_file():
                files.append(str(top))
            else:
                files.extend(str(x) for x in sorted(p.glob("*/events.jsonl")))
            continue
        matched = glob.glob(str(p), recursive=True) if any(ch in str(p) for ch in "*?[") else []
        if matched:
            files.extend(matched)
        elif p.is_file():
            files.append(str(p))
        else:
            files.append(str(p))
    seen = set()
    out = []
    for f in files:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _cmd_validate(args: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="program-profiling validate",
        description="Validate Program Profiling event streams against the strict v3 schema.",
    )
    ap.add_argument("--run", "-r", action="append", default=[], metavar="DIR",
                    help="run directory (loop p*/events.jsonl or multi events.jsonl)")
    ap.add_argument("--events", nargs="+", default=None, metavar="PATH",
                    help="event files, directories or globs")
    ap.add_argument("--json", action="store_true", help="print the full JSON report")
    ap.add_argument("--allow-legacy-schema", action="store_true",
                    help="accept legacy logs without schema markers as warnings")
    a = ap.parse_args(args)
    patterns = list(a.run) + list(a.events or [])
    if not patterns:
        ap.error("provide --run DIR or --events PATH")
    files = _expand_event_patterns(patterns)
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        print("[program-profiling] event file(s) not found: " + ", ".join(missing), file=sys.stderr)
        return 2
    if not files:
        print("[program-profiling] no events.jsonl files found", file=sys.stderr)
        return 2
    cmd = ["validate"]
    if a.json:
        cmd.append("--json")
    if a.allow_legacy_schema:
        cmd.append("--allow-legacy-schema")
    cmd += ["--events", *files]
    return _run_script("validate", cmd)


def _cmd_init(args: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="program-profiling init",
        description="Copy a built-in load to the current directory as a starting template.",
    )
    ap.add_argument("--load", default="heterogeneous-flow", metavar="NAME",
                    help="built-in load name or path (default: heterogeneous-flow)")
    ap.add_argument("--out", default="program-load.json", metavar="FILE",
                    help="output file (default: program-load.json)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    a = ap.parse_args(args)
    src = _resolve_load(a.load)
    dst = Path(a.out).expanduser()
    if dst.exists() and not a.force:
        print(f"[program-profiling] refuse to overwrite {dst} (use --force)", file=sys.stderr)
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"wrote {dst} from {src.stem}")
    return 0


def _cmd_doctor(args: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="program-profiling doctor",
        description="Check Python, package data and optional analysis dependencies.",
    )
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(args)
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    py_ok = sys.version_info >= (3, 11)
    add("python", py_ok, f"{sys.version.split()[0]} at {sys.executable} (need >= 3.11)")
    add("package_version", True, _version())
    add("package_root", HERE.is_dir(), str(HERE))
    missing_scripts = [k for k, p in SCRIPTS.items() if not p.is_file()]
    add("core_scripts", not missing_scripts,
        "all present" if not missing_scripts else "missing: " + ", ".join(missing_scripts))
    loads = sorted(LOADS.glob("*.json"))
    add("builtin_loads", bool(loads), f"{len(loads)} load files in {LOADS}")
    j1 = HERE / "data" / "j1-real-tools-v3.jsonl"
    add("j1_reference", j1.is_file(),
        f"{j1} ({j1.stat().st_size} bytes)" if j1.is_file() else f"missing: {j1}")
    for mod in ("pytest", "numpy", "sklearn", "joblib", "matplotlib"):
        ok = importlib.util.find_spec(mod) is not None
        add("optional:" + mod, True, "installed" if ok else "not installed (core CLI does not require it)")
    add("platform", True, f"{platform.system()} {platform.release()} ({platform.machine()})")
    core_ok = py_ok and not missing_scripts and bool(loads) and j1.is_file()
    if a.json:
        print(json.dumps({"version": _version(), "ok": core_ok, "checks": checks},
                         ensure_ascii=False, indent=2))
    else:
        print(f"Program Profiling {_version()} ({'OK' if core_ok else 'PROBLEMS'})")
        for c in checks:
            if c["name"].startswith("optional:"):
                continue
            print(f"  [{'ok' if c['ok'] else '!!'}] {c['name']}: {c['detail']}")
        optional = [c for c in checks if c["name"].startswith("optional:")]
        print("  optional dependencies: " + ", ".join(
            f"{c['name'].split(':', 1)[1]}={'yes' if c['detail'] == 'installed' else 'no'}"
            for c in optional))
    return 0 if core_ok else 1


def _cmd_completion(args: list[str]) -> int:
    shell = args[0] if args else "bash"
    if shell != "bash":
        print(f"[program-profiling] only bash completion is bundled (got {shell!r})", file=sys.stderr)
        return 2
    path = ROOT / "completions" / "program-profiling.bash"
    if not path.is_file():
        print("[program-profiling] completion file not found", file=sys.stderr)
        return 2
    sys.stdout.write(path.read_text(encoding="utf-8"))
    return 0


def _help() -> str:
    return f"""\
Program Profiling {_version()} — reproducible program life-flow generator

用法：
  program-profiling <command> [args...]

命令：
  run             运行一个 load（mock / multi / real；参数见 run --help）
  loads           列出内置 load；loads NAME 打印指定 load JSON
  init            把内置 load 复制为本地模板
  validate        校验 events.jsonl（--run DIR 或 --events PATH）
  fidelity        与 J1 真实 trace 对照（--run DIR）
  report          人类可读运行摘要 / 单 program 查看
  benchmark       基准套件：list / run / check / update-baseline
  replay          回放已有事件 / trace
  outcome-report  对照 J1 的 outcome 报告
  doctor          检查环境、数据与可选依赖
  version         打印版本
  completion     打印 bash 补全脚本（completion bash）
  help            本帮助

{EXAMPLES}
文档：README.md；详细设计与实验：docs/report.html
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(_help())
        return 0
    if args[0] in ("-V", "--version", "version"):
        print(f"program-profiling {_version()}")
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "loads":
        return _cmd_loads(rest)
    if cmd == "run":
        return _cmd_run(rest)
    if cmd == "validate":
        return _cmd_validate(rest)
    if cmd == "init":
        return _cmd_init(rest)
    if cmd == "doctor":
        return _cmd_doctor(rest)
    if cmd == "completion":
        return _cmd_completion(rest)
    if cmd in ("fidelity", "report", "benchmark", "replay", "outcome-report"):
        return _run_script(cmd, rest)
    print(f"[program-profiling] unknown command: {cmd!r}\n", file=sys.stderr)
    print(_help(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
