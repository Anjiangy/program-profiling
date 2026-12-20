"""Generic agentic trajectory controller for synthetic multi-turn workloads.

The controller is deliberately independent from any real model.  It turns a
program's operation budget into a plausible explore -> edit -> test -> verify
loop, with optional polish cycles, tool failures and a natural ``final`` stop.
Given a fake workspace (``sim.FakeWorkspaceState``) the loop is closed: tool
results change subsequent plans and a broken test must actually be repaired
before the agent is allowed to finish.

This is a *load generator* model, not a policy or a benchmark for real models.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

TRAJECTORY_MODEL = "trajectory-agentic/v1"
LENGTH_MODES = ("short", "medium", "long", "mixed")
LENGTH_RANGES = {
    "short": (3, 10),
    "medium": (8, 22),
    "long": (24, 64),
}

_VIEW_PATHS = (
    "src/retry.py",
    "tests/test_retry.py",
    "src/a.py",
    "src/api.py",
    "src/file.py",
    "tests/test_api.py",
    "docs/README.md",
    "notes.txt",
)
_GREP_PATTERNS = (
    "expected_backoff",
    "backoff",
    "max_attempts",
    "assert ",
    "def ",
)
_FIX_PATH = "tests/test_retry.py"
_FIX_OLD = "    expected_backoff = 3.0"
_FIX_NEW = "    expected_backoff = 4.0"


def source_sha256(path: str | None = None) -> str:
    p = Path(path) if path else Path(__file__)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _sample_range(rnd, length_mode: str) -> tuple[int, int]:
    if length_mode in LENGTH_RANGES:
        return LENGTH_RANGES[length_mode]
    # mixed: mostly ordinary sessions, with a substantial long-tail share
    u = rnd.random()
    if u < 0.20:
        return LENGTH_RANGES["short"]
    if u < 0.55:
        return LENGTH_RANGES["medium"]
    return LENGTH_RANGES["long"]


def sample_target_turns(rnd, max_turns: int, min_turns: int = 1,
                        length_mode: str = "mixed") -> int:
    """Draw a target number of turns in [min_turns, max_turns]."""
    max_turns = max(1, int(max_turns))
    min_turns = max(0, min(int(min_turns), max_turns))
    lo, hi = _sample_range(rnd, length_mode)
    if max_turns < lo:
        return rnd.randint(min_turns, max_turns)
    target = rnd.randint(lo, min(hi, max_turns))
    return max(min_turns, min(max_turns, target))


def initial_state(rnd, max_turns: int, min_turns: int = 1,
                  length_mode: str = "mixed") -> dict:
    max_turns = max(1, int(max_turns))
    target = sample_target_turns(rnd, max_turns, min_turns, length_mode)
    explore_turns = max(1, min(4, 1 + max(0, target - 3) // 8))
    return {
        "model": TRAJECTORY_MODEL,
        "target_turns": target,
        "max_turns": max_turns,
        "min_turns": int(max(0, min(int(min_turns), max_turns))),
        "length_mode": length_mode,
        "turn": 0,
        "phase": "explore",
        "explore_left": explore_turns,
        "fix_applied": False,
        "test_passed": False,
        "verified": False,
        "needs_debug": False,
        "polish_i": 0,
        "created_count": 0,
        "failure_streak": 0,
        "tool_calls_total": 0,
        "finished": False,
        "end_reason": None,
    }


def validate_state(state: dict, max_turns: int) -> None:
    if not isinstance(state, dict):
        raise ValueError("trajectory state must be an object")
    if state.get("model") != TRAJECTORY_MODEL:
        raise ValueError("unsupported trajectory model")
    if not isinstance(state.get("turn"), int) or state["turn"] < 0:
        raise ValueError("invalid trajectory turn")
    if not isinstance(state.get("target_turns"), int) or state["target_turns"] < 1:
        raise ValueError("invalid trajectory target_turns")
    if state.get("target_turns") > int(max_turns):
        raise ValueError("trajectory target_turns exceeds max_turns")
    if not isinstance(state.get("phase"), str):
        raise ValueError("invalid trajectory phase")
    for key in ("fix_applied", "test_passed", "verified", "needs_debug", "finished"):
        if key in state and not isinstance(state[key], bool):
            raise ValueError("invalid trajectory flag %s" % key)


def _view_call(path: str) -> dict:
    return {"tool": "view_file", "args": {"path": path, "start": 1,
                                          "end": 120}}


def _grep_call(rnd) -> dict:
    return {"tool": "grep",
            "args": {"pattern": rnd.choice(_GREP_PATTERNS),
                     "path": rnd.choice(("tests/", "src/"))}}


def _fix_call() -> dict:
    return {"tool": "edit_file",
            "args": {"path": _FIX_PATH, "old": _FIX_OLD,
                     "new": _FIX_NEW}}


def _new_file_call(n: int) -> dict:
    path = "src/feature_%d.py" % n
    return {"tool": "edit_file",
            "args": {"path": path, "old": "",
                     "new": "def feature_%d():\n    return %d\n" % (n, n)}}


def _fix_old_present(workspace) -> bool:
    if workspace is None:
        return True
    return _FIX_OLD in workspace.files.get(_FIX_PATH, "")


def plan_turn(rnd, state: dict, workspace=None,
              max_tools_per_turn: int = 3) -> dict:
    """Return ``{"phase", "final", "calls"}`` and advance planning counters.

    ``turn`` itself is advanced by :func:`observe_turn`; planning may consume
    exploration budget and polish counters exactly once per executed turn.
    """
    max_tools = max(1, min(6, int(max_tools_per_turn)))
    turn = int(state.get("turn", 0))
    max_turns = int(state.get("max_turns", 1))
    target = int(state.get("target_turns", max_turns))
    if turn >= max_turns:
        return {"phase": "final", "final": True, "calls": [], "done": True}

    if state.get("verified") and (turn >= target - 1 or turn >= max_turns - 1):
        state["planned_final"] = True
        state["phase"] = "final"
        return {"phase": "final", "final": True, "calls": []}

    if turn == 0 or state.get("explore_left", 0) > 0:
        state["explore_left"] = max(0, state.get("explore_left", 0) - 1)
        n = min(max_tools, 1 + rnd.randint(0, 2 if target > 8 else 1))
        calls = [_view_call(rnd.choice(_VIEW_PATHS))]
        for _ in range(n - 1):
            calls.append(_grep_call(rnd))
        state["phase"] = "explore"
        return {"phase": "explore", "final": False, "calls": calls}

    if state.get("needs_debug"):
        calls = [_view_call(_FIX_PATH), _grep_call(rnd)]
        if _fix_old_present(workspace) and rnd.random() < 0.7:
            calls.append(_fix_call())
        calls = calls[:max_tools]
        state["phase"] = "debug"
        return {"phase": "debug", "final": False, "calls": calls}

    if not state.get("fix_applied"):
        calls = [_fix_call()]
        if max_tools >= 2 and rnd.random() < 0.4:
            calls.append(_view_call(_FIX_PATH))
        state["phase"] = "edit"
        return {"phase": "edit", "final": False, "calls": calls}

    if not state.get("test_passed"):
        calls = [{"tool": "run_pytest",
                  "args": {"args": "-q tests/test_retry.py"}}]
        if max_tools >= 2 and rnd.random() < 0.25:
            calls.append(_view_call("src/retry.py"))
        state["phase"] = "test"
        return {"phase": "test", "final": False, "calls": calls[:max_tools]}

    if not state.get("verified"):
        calls = [{"tool": "run_build", "args": {"target": "all"}},
                 {"tool": "run_pytest", "args": {"args": "-q tests/test_retry.py"}}]
        if max_tools >= 3 and rnd.random() < 0.5:
            calls.append({"tool": "batch_script",
                          "args": {"commands": ["ruff check src/ tests/"]}})
        state["phase"] = "verify"
        return {"phase": "verify", "final": False, "calls": calls[:max_tools]}

    # Still before target: keep doing useful-looking work until the natural
    # stopping point.  Failures here feed back into debug/test/verify cycles.
    kind = state.get("polish_i", 0) % 4
    state["polish_i"] = state.get("polish_i", 0) + 1
    if kind == 0:
        calls = [_view_call(rnd.choice(_VIEW_PATHS)), _grep_call(rnd)]
        phase = "explore"
    elif kind == 1:
        n = int(state.get("created_count", 0)) + 1
        calls = [_new_file_call(n)]
        if max_tools >= 2 and rnd.random() < 0.5:
            calls.append(_grep_call(rnd))
        phase = "edit"
    elif kind == 2:
        calls = [{"tool": "run_pytest", "args": {"args": "-q tests/"}}]
        if max_tools >= 2 and rnd.random() < 0.5:
            calls.append({"tool": "run_build", "args": {"target": "all"}})
        phase = "test"
    else:
        calls = [{"tool": "run_build", "args": {"target": "all"}},
                 {"tool": "run_pytest", "args": {"args": "-q tests/"}}]
        if max_tools >= 3 and rnd.random() < 0.5:
            calls.append({"tool": "batch_script",
                          "args": {"commands": ["ruff check src/ tests/"]}})
        phase = "verify"
    state["phase"] = phase
    return {"phase": phase, "final": False, "calls": calls[:max_tools]}


def _result_ok(res: dict) -> bool:
    return bool(res.get("ok", not res.get("failed", False)))


def observe_turn(state: dict, calls: list[dict], results: list[dict],
                 workspace=None) -> dict:
    """Apply tool results to controller state and advance the turn counter."""
    phase = state.get("phase", "")
    state["turn"] = int(state.get("turn", 0)) + 1
    state["tool_calls_total"] = (int(state.get("tool_calls_total", 0))
                                 + len(calls))
    turn_failed = False
    for call, res in zip(calls, results):
        name = call.get("tool")
        args = call.get("args") or {}
        ok = _result_ok(res)
        if not ok:
            turn_failed = True
        if name == "run_pytest":
            if ok and res.get("task_result") != "failed":
                state["test_passed"] = True
                state["verified"] = False if phase == "polish_test" else state.get("verified", False)
                state["needs_debug"] = False
            else:
                state["test_passed"] = False
                state["verified"] = False
                state["needs_debug"] = True
        elif name == "run_build":
            if not ok:
                state["verified"] = False
                state["needs_debug"] = True
        elif name == "edit_file":
            if ok:
                path = str(args.get("path", ""))
                if path == _FIX_PATH and "expected_backoff" in str(args.get("old", "")):
                    state["fix_applied"] = True
                if path.startswith("src/feature_"):
                    state["created_count"] = int(state.get("created_count", 0)) + 1
            else:
                if args.get("path") == _FIX_PATH:
                    if workspace is not None and not _fix_old_present(workspace):
                        state["fix_applied"] = True
    if phase == "debug":
        state["needs_debug"] = False
    if phase == "verify":
        all_ok = all(_result_ok(r) for r in results)
        if all_ok and state.get("test_passed"):
            state["verified"] = True
            state["needs_debug"] = False
        else:
            state["verified"] = False
            if not all_ok and not state.get("needs_debug"):
                state["needs_debug"] = True
    if phase == "edit" and state.get("test_passed"):
        # polish edit keeps the workspace healthy unless a real failure occurs
        pass
    if turn_failed:
        state["failure_streak"] = int(state.get("failure_streak", 0)) + 1
    else:
        state["failure_streak"] = 0
    state["last_phase"] = phase
    return state


def summary_from_state(state: dict) -> dict:
    return {
        "model": TRAJECTORY_MODEL,
        "target_turns": int(state.get("target_turns", 0)),
        "turn": int(state.get("turn", 0)),
        "phase": str(state.get("phase", "")),
        "verified": bool(state.get("verified", False)),
        "end_reason": state.get("end_reason"),
        "tool_calls_total": int(state.get("tool_calls_total", 0)),
    }
