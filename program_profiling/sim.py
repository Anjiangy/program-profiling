"""Fake tool catalog: synthetic, side-effect-free observations for the harness.

    All six tools are *simulated*: this module never opens project files, never runs
    commands, and never imports subprocess/pathlib.  The generated text is a
    deterministic function of (tool, args, rnd, p_fail); the same tool call with
    the same RNG state produces byte-identical output, which is what makes mock
    runs and the detailed transcript reproducible.  When p_fail is omitted the
    legacy SIM_P_FAIL environment variable is used as a fallback.

Public surface:
    FAKE_TOOL_CATALOG  metadata for every supported tool
    fake_detailed(name, args, rnd=None, p_fail=None) -> dict
        keys: output, failed, failure_kind, tool_backend
    fake(name, args, rnd=None) -> str
        backward-compatible wrapper used by older scripts; failure probability
        falls back to the SIM_P_FAIL environment variable.
"""
import os
import random
import fnmatch
import re

FAKE_TOOL_BACKEND = "fake_catalog"
FAKE_SIDE_EFFECTS = "none"

FAKE_TOOL_CATALOG = {
    "view_file": {"family": "read", "fake": True, "side_effects": "none",
                  "arg_dependent": ["path", "start", "end"]},
    "grep": {"family": "search", "fake": True, "side_effects": "none",
             "arg_dependent": ["pattern", "path", "max_hits"]},
    "edit_file": {"family": "write", "fake": True, "side_effects": "none",
                  "arg_dependent": ["path", "old", "new"]},
    "run_pytest": {"family": "test", "fake": True, "side_effects": "none",
                   "arg_dependent": ["args"]},
    "run_build": {"family": "build", "fake": True, "side_effects": "none",
                  "arg_dependent": ["target"]},
    "batch_script": {"family": "script", "fake": True, "side_effects": "none",
                     "arg_dependent": ["commands"]},
}

_LEGACY_PATHS = (
    "src/a.py",
    "src/api.py",
    "src/file.py",
    "src/retry.py",
    "tests/test_api.py",
    "tests/test_retry.py",
    "docs/README.md",
    "notes.txt",
)


def _variant_params(variant):
    v = abs(int(variant or 0))
    tax_rate = 0.05 + 0.01 * (v % 6)
    return {
        "TAG": "v%06d" % (v % 1000000),
        "ATTEMPTS": 2 + v % 5,
        "LIMIT": 64 + v % 128,
        "TAX": "%.2f" % tax_rate,
        "EXPECTED": "%.2f" % round(35.0 * (1.0 + tax_rate), 2),
        "TAXR": "%.2f" % (0.05 + 0.01 * (v % 4)),
        "TAX100": "%.2f" % round(100.0 * (0.05 + 0.01 * (v % 4)), 2),
        "VERSION": "0.1.%d" % (v % 100),
        "TTL": 120 + v % 300,
        "TIMEOUT": 1500 + (v % 10) * 100,
    }


def _fill_text(text, params):
    out = str(text)
    for key, value in params.items():
        out = out.replace("@@%s@@" % key, str(value))
    return out


def _banner(path, tag):
    if path.endswith((".c", ".h")):
        return "/* repo-state %s */\n" % tag
    if path.endswith(".rst"):
        return ".. repo-state %s\n" % tag
    if path.endswith(".md"):
        return "<!-- repo-state %s -->\n" % tag
    return "# repo-state %s\n" % tag


_TASK_BLUEPRINT_TEMPLATES = {
    "pytest_e2e": {
        "repo": "northstar/ledger",
        "files": {
            "src/ledger/__init__.py": "from .orders import order_total\n",
            "src/ledger/orders.py": (
                "def order_total(items, tax_rate=@@TAX@@):\n"
                "    subtotal = sum(item[\"price\"] for item in items)\n"
                "    return round(subtotal * (1 + tax_rate), 2)\n"
            ),
            "tests/test_e2e_orders.py": (
                "from src.ledger.orders import order_total\n\n\n"
                "def test_e2e_checkout_total():\n"
                "    items = [{\"price\": 10.0}, {\"price\": 25.0}]\n"
                "    assert order_total(items) == 36.50  # BUG @@TAG@@ stale expected total\n"
            ),
            "README.md": "# northstar/ledger\n\nCheckout ledger service.\n",
            "pyproject.toml": "[project]\nname = \"ledger\"\nversion = \"@@VERSION@@\"\n",
        },
        "failures": [{
            "kind": "pytest", "path": "tests/test_e2e_orders.py",
            "old": "    assert order_total(items) == 36.50  # BUG @@TAG@@ stale expected total",
            "new": "    assert order_total(items) == @@EXPECTED@@  # fixed",
            "test": "tests/test_e2e_orders.py::test_e2e_checkout_total",
            "message": "    assert order_total(items) == 36.50\n"
                       "AssertionError: e2e checkout total is stale",
            "failure_kind": "assertion_failure", "grep": "order_total",
        }],
        "grep_path": "tests/",
        "verify": {"tool": "run_pytest",
                   "args": {"args": "-q tests/test_e2e_orders.py::test_e2e_checkout_total"},
                   "eta": "short", "why": "single e2e test"},
    },
    "full": {
        "repo": "helios/checkout",
        "files": {
            "src/cart.py": (
                "def discount(quantity):\n"
                "    return 0.25 if quantity >= 3 else 0.0\n"
            ),
            "src/tax.py": (
                "def tax_for(amount):\n"
                "    return round(amount * @@TAXR@@, 2)\n"
            ),
            "tests/test_cart.py": (
                "from src.cart import discount\n\n\n"
                "def test_discount_table():\n"
                "    assert discount(3) == 0.25  # BUG @@TAG@@ stale discount\n"
            ),
            "tests/test_orders.py": (
                "from src.tax import tax_for\n\n\n"
                "def test_tax_table():\n"
                "    assert tax_for(100) == 7.5  # BUG @@TAG@@ stale tax\n"
            ),
            "README.md": "# helios/checkout\n",
        },
        "failures": [
            {
                "kind": "pytest", "path": "tests/test_cart.py",
                "old": "    assert discount(3) == 0.25  # BUG @@TAG@@ stale discount",
                "new": "    assert discount(3) == 0.25  # fixed discount table",
                "test": "tests/test_cart.py::test_discount_table",
                "message": "    assert discount(3) == 0.25\n"
                           "AssertionError: discount table regression",
                "failure_kind": "assertion_failure", "grep": "discount",
            },
            {
                "kind": "pytest", "path": "tests/test_orders.py",
                "old": "    assert tax_for(100) == 7.5  # BUG @@TAG@@ stale tax",
                "new": "    assert tax_for(100) == @@TAX100@@  # fixed tax table",
                "test": "tests/test_orders.py::test_tax_table",
                "message": "    assert tax_for(100) == 7.5\n"
                           "AssertionError: tax table regression",
                "failure_kind": "assertion_failure", "grep": "assert",
            },
        ],
        "grep_path": "tests/",
        "verify": {"tool": "run_pytest", "args": {"args": "-q tests/"},
                   "eta": "short", "why": "full suite after fixes"},
    },
    "build": {
        "repo": "atlas/native-bridge",
        "files": {
            "csrc/encoder.c": (
                "#include \"encoder.h\"\n\n"
                "int quantize(int x) {\n"
                "    return x / 2; /* BUG @@TAG@@ integer truncation */\n"
                "}\n"
            ),
            "csrc/encoder.h": (
                "#ifndef ENCODER_H\n#define ENCODER_H\n"
                "int quantize(int x);\n#endif\n"
            ),
            "Makefile": "all:\n\tcc -c csrc/encoder.c -o encoder.o\n",
            "README.md": "# atlas/native-bridge\n",
        },
        "failures": [{
            "kind": "build", "path": "csrc/encoder.c",
            "old": "    return x / 2; /* BUG @@TAG@@ integer truncation */",
            "new": "    return (x + 1) / 2; /* fixed rounding */",
            "test": "build:all", "target": "all",
            "message": "csrc/encoder.c:4: error: quantize truncates instead of rounding",
            "failure_kind": "build_failure", "grep": "quantize",
        }],
        "grep_path": "csrc/",
        "verify": {"tool": "run_build", "args": {"target": "all"},
                   "eta": "short", "why": "compile encoder"},
    },
    "import": {
        "repo": "orion/policy-engine",
        "files": {
            "src/pkg/__init__.py": "from .api import client\n\n__all__ = [\"client\"]\n",
            "src/pkg/api.py": (
                "from .policy import RetryPolicy  # BUG @@TAG@@ symbol was renamed\n\n\n"
                "def client():\n"
                "    return RetryPolicy()\n"
            ),
            "src/pkg/policy.py": (
                "class RetryPolicyV2:\n"
                "    max_attempts = @@ATTEMPTS@@\n\n\n"
                "def backoff(attempt):\n"
                "    return min(30.0, 0.5 * 2 ** attempt)\n"
            ),
            "tests/test_import.py": (
                "from pkg.api import client\n\n\n"
                "def test_public_api():\n"
                "    assert client() is not None\n"
            ),
            "README.md": "# orion/policy-engine\n",
        },
        "failures": [{
            "kind": "pytest", "path": "src/pkg/api.py",
            "old": "from .policy import RetryPolicy  # BUG @@TAG@@ symbol was renamed",
            "new": "from .policy import RetryPolicyV2 as RetryPolicy  # fixed import",
            "test": "tests/test_import.py::test_public_api",
            "message": "ImportError: cannot import name 'RetryPolicy' from 'pkg.policy'",
            "failure_kind": "import_error", "grep": "RetryPolicy",
        }],
        "grep_path": "src/",
        "verify": {"tool": "run_pytest",
                   "args": {"args": "-q tests/test_import.py::test_public_api"},
                   "eta": "short", "why": "single import test"},
    },
    "perf": {
        "repo": "zephyr/analytics",
        "files": {
            "src/analytics/scanner.py": (
                "PRECOMPUTE = False  # BUG @@TAG@@ scan rebuilds indexes each call\n\n\n"
                "def scan(rows):\n"
                "    return [row for row in rows if row.get(\"ok\")]\n"
            ),
            "tests/test_perf.py": (
                "from src.analytics.scanner import scan\n\n\n"
                "def test_throughput_budget():\n"
                "    assert scan([{\"ok\": True}]) == [{\"ok\": True}]\n"
            ),
            "README.md": "# zephyr/analytics\n",
        },
        "failures": [{
            "kind": "pytest", "path": "src/analytics/scanner.py",
            "old": "PRECOMPUTE = False  # BUG @@TAG@@ scan rebuilds indexes each call",
            "new": "PRECOMPUTE = True  # fixed index precompute",
            "test": "tests/test_perf.py::test_throughput_budget",
            "message": "AssertionError: throughput 3.0x below baseline (budget 12.0ms)",
            "failure_kind": "assertion_failure", "grep": "PRECOMPUTE",
        }],
        "grep_path": "src/",
        "verify": {"tool": "run_pytest", "args": {"args": "-q tests/test_perf.py"},
                   "eta": "short", "why": "perf regression test"},
    },
    "api": {
        "repo": "lumen/gateway",
        "files": {
            "src/gateway/handlers.py": (
                "def create_item(request):\n"
                "    return {\"status\": 200, \"body\": request.get(\"body\")}  "
                "# BUG @@TAG@@ expected 201\n"
            ),
            "tests/test_contract.py": (
                "from src.gateway.handlers import create_item\n\n\n"
                "def test_create_returns_201():\n"
                "    assert create_item({\"body\": {}})[\"status\"] == 201\n"
            ),
            "README.md": "# lumen/gateway\n",
        },
        "failures": [{
            "kind": "pytest", "path": "src/gateway/handlers.py",
            "old": "    return {\"status\": 200, \"body\": request.get(\"body\")}  # BUG @@TAG@@ expected 201",
            "new": "    return {\"status\": 201, \"body\": request.get(\"body\")}  # fixed status",
            "test": "tests/test_contract.py::test_create_returns_201",
            "message": "AssertionError: GET /x contract expects 201, got 200",
            "failure_kind": "assertion_failure", "grep": "\"status\":",
        }],
        "grep_path": "src/",
        "verify": {"tool": "run_pytest", "args": {"args": "-q tests/test_contract.py"},
                   "eta": "short", "why": "contract test"},
    },
    "docs": {
        "repo": "kepler/docs-site",
        "files": {
            "docs/reference/retry.rst": (
                "Retry API\n=========\n\n"
                ".. py:function:: retry_once()  # BUG @@TAG@@ removed API\n\n"
                "   Legacy retry helper.\n"
            ),
            "docs/index.rst": "Docs\n====\n\n.. toctree::\n   reference/retry\n",
            "docs/conf.py": "project = \"docs-site\"\nversion = \"@@VERSION@@\"\n",
            "README.md": "# kepler/docs-site\n",
        },
        "failures": [{
            "kind": "build", "path": "docs/reference/retry.rst",
            "old": ".. py:function:: retry_once()  # BUG @@TAG@@ removed API",
            "new": ".. py:function:: retry_with_backoff()  # fixed API reference",
            "test": "build:docs", "target": "docs",
            "message": "Sphinx warning treated as error: undefined name retry_once in docs/reference/retry.rst",
            "failure_kind": "build_failure", "grep": "retry_once",
        }],
        "grep_path": "docs/",
        "verify": {"tool": "run_build", "args": {"target": "docs"},
                   "eta": "short", "why": "docs build"},
    },
    "batch": {
        "repo": "meridian/migrations",
        "files": {},
        "generate": "batch",
        "failures": [{
            "kind": "pytest", "paths": ["pkg/"],
            "old": "retry_once", "new": "retry_with_backoff",
            "test": "tests/test_migration.py::test_no_legacy_retry",
            "message": "AssertionError: retry_once still present in pkg/mig_*.py",
            "failure_kind": "assertion_failure", "grep": "retry_once",
            "batch_command": "sed -i 's/retry_once/retry_with_backoff/g' pkg/*.py",
        }],
        "grep_path": "pkg/",
        "verify": {"tool": "run_pytest",
                   "args": {"args": "-q tests/test_migration.py::test_no_legacy_retry"},
                   "eta": "short", "why": "migration verification"},
    },
    "cache": {
        "repo": "vega/session-cache",
        "files": {
            "src/session_cache/lru.py": (
                "TTL_SECONDS = 0  # BUG @@TAG@@ expiry disabled\n\n\n"
                "def is_expired(age):\n"
                "    return TTL_SECONDS > 0 and age >= TTL_SECONDS\n"
            ),
            "tests/test_cache_lru.py": (
                "from src.session_cache.lru import is_expired\n\n\n"
                "def test_ttl_expires():\n"
                "    assert is_expired(301) is True\n"
            ),
            "README.md": "# vega/session-cache\n",
        },
        "failures": [{
            "kind": "pytest", "path": "src/session_cache/lru.py",
            "old": "TTL_SECONDS = 0  # BUG @@TAG@@ expiry disabled",
            "new": "TTL_SECONDS = @@TTL@@  # fixed expiry",
            "test": "tests/test_cache_lru.py::test_ttl_expires",
            "message": "AssertionError: stale session entry never expires",
            "failure_kind": "assertion_failure", "grep": "TTL_SECONDS",
        }],
        "grep_path": "src/",
        "verify": {"tool": "run_pytest", "args": {"args": "-q tests/test_cache_lru.py"},
                   "eta": "short", "why": "cache TTL test"},
    },
    "cli": {
        "repo": "lattice/cli",
        "files": {
            "cli/args.py": (
                "def build_parser():\n"
                "    return {\"dry_run\": {\"default\": False}}  # BUG @@TAG@@ inverted default\n"
            ),
            "tests/test_cli_args.py": (
                "from cli.args import build_parser\n\n\n"
                "def test_dry_run_default():\n"
                "    assert build_parser()[\"dry_run\"][\"default\"] is True\n"
            ),
            "README.md": "# lattice/cli\n",
        },
        "failures": [{
            "kind": "pytest", "path": "cli/args.py",
            "old": "    return {\"dry_run\": {\"default\": False}}  # BUG @@TAG@@ inverted default",
            "new": "    return {\"dry_run\": {\"default\": True}}  # fixed default",
            "test": "tests/test_cli_args.py::test_dry_run_default",
            "message": "AssertionError: --dry-run default is inverted",
            "failure_kind": "assertion_failure", "grep": "dry_run",
        }],
        "grep_path": "cli/",
        "verify": {"tool": "run_pytest", "args": {"args": "-q tests/test_cli_args.py"},
                   "eta": "short", "why": "CLI parser test"},
    },
    "config": {
        "repo": "prism/config-service",
        "files": {
            "config/service.yaml": (
                "service:\n  name: config-service\n"
                "  timeout_ms: 0  # BUG @@TAG@@ zero timeout\n  retries: @@ATTEMPTS@@\n"
            ),
            "src/config_loader.py": (
                "def load_timeout(config):\n"
                "    return int(config[\"service\"][\"timeout_ms\"])\n"
            ),
            "tests/test_config_load.py": (
                "from src.config_loader import load_timeout\n\n\n"
                "def test_timeout_is_positive():\n"
                "    assert load_timeout({\"service\": {\"timeout_ms\": 2500}}) > 0\n"
            ),
            "README.md": "# prism/config-service\n",
        },
        "failures": [{
            "kind": "pytest", "path": "config/service.yaml",
            "old": "  timeout_ms: 0  # BUG @@TAG@@ zero timeout",
            "new": "  timeout_ms: @@TIMEOUT@@  # fixed timeout",
            "test": "tests/test_config_load.py::test_timeout_is_positive",
            "message": "AssertionError: timeout_ms must be > 0",
            "failure_kind": "assertion_failure", "grep": "timeout_ms",
        }],
        "grep_path": "config/",
        "verify": {"tool": "run_pytest", "args": {"args": "-q tests/test_config_load.py"},
                   "eta": "short", "why": "config test"},
    },
}


def _task_blueprint(task_id, variant=0):
    """Return the deterministic repo-state blueprint for (task id, variant)."""
    v = abs(int(variant or 0))
    params = _variant_params(v)
    tag = params["TAG"]
    if task_id == "unit":
        files = {p: "\n".join(LINES[i % len(LINES)] for i in range(480))
                 for p in _LEGACY_PATHS}
        test_retry = "\n".join([
            "from src.retry import RetryPolicy",
            "",
            "",
            "def test_backoff():",
            "    policy = RetryPolicy()",
            "    backoff = policy.backoff(3)",
            "    expected_backoff = 3.0",
            "    assert backoff == expected_backoff",
        ])
        files["tests/test_retry.py"] = test_retry
        if v:
            for p in list(files):
                files[p] = _banner(p, tag) + files[p]
        return {
            "repo": "acme/retry-kit", "files": files,
            "failures": [{
                "kind": "pytest", "path": "tests/test_retry.py",
                "old": "    expected_backoff = 3.0",
                "new": "    expected_backoff = 4.0",
                "test": "tests/test_retry.py::test_backoff",
                "message": "    assert backoff == expected_backoff\n"
                           "AssertionError: stale expected_backoff",
                "failure_kind": "assertion_failure", "grep": "expected_backoff",
            }],
            "grep_path": "tests/",
            "verify": {"tool": "run_pytest",
                       "args": {"args": "-q tests/test_retry.py::test_backoff"},
                       "eta": "short", "why": "single unit test"},
        }
    tmpl = _TASK_BLUEPRINT_TEMPLATES.get(task_id)
    if tmpl is None:
        return None
    files = {}
    for path, text in tmpl.get("files", {}).items():
        files[path] = _banner(path, tag) + _fill_text(text, params)
    if tmpl.get("generate") == "batch":
        for i in range(40):
            text = (
                "from __future__ import annotations\n\n"
                "LEGACY_NAME = \"retry_once\"  # BUG @@TAG@@ rename to retry_with_backoff\n"
                "MODULE_ID = %d\n" % i
            )
            files["pkg/mig_%02d.py" % i] = _banner("pkg/mig_%02d.py" % i, tag) + _fill_text(text, params)
        files["tests/test_migration.py"] = _banner("tests/test_migration.py", tag) + _fill_text(
            "import pathlib\n\n\ndef test_no_legacy_retry():\n"
            "    root = pathlib.Path(\"pkg\")\n"
            "    assert not any(\"retry_once\" in p.read_text() "
            "for p in root.glob(\"mig_*.py\"))\n", params)
        files["README.md"] = _banner("README.md", tag) + _fill_text(
            "# meridian/migrations\n", params)
    failures = []
    for spec in tmpl.get("failures", []):
        item = {}
        for k, val in spec.items():
            if isinstance(val, str):
                item[k] = _fill_text(val, params)
            elif isinstance(val, list):
                item[k] = [_fill_text(x, params) if isinstance(x, str) else x for x in val]
            else:
                item[k] = val
        failures.append(item)
    verify = dict(tmpl.get("verify") or {})
    verify["args"] = dict(verify.get("args") or {})
    for k, val in list(verify["args"].items()):
        if isinstance(val, str):
            verify["args"][k] = _fill_text(val, params)
    return {
        "repo": tmpl.get("repo", ""),
        "files": files,
        "failures": failures,
        "grep_path": tmpl.get("grep_path", "src/"),
        "verify": verify,
    }


class FakeWorkspaceState:
    """In-memory, per-program fake workspace used to make tool observations
    stateful (edit -> view/grep/pytest/build see the change) without touching
    the real filesystem.  Purely deterministic for a given call sequence."""

    # Paths that exist in a fresh fake workspace.  Keeping the initial set
    # explicit means a typo in a tool argument is reported as a missing path
    # instead of silently fabricating a successful-looking 480-line file.
    _DEFAULT_PATHS = (
        "src/a.py",
        "src/api.py",
        "src/file.py",
        "src/retry.py",
        "tests/test_api.py",
        "tests/test_retry.py",
        "docs/README.md",
        "notes.txt",
    )

    def __init__(self, paths=None, task_id=None, variant=0):
        self.task_id = task_id
        try:
            variant = int(variant or 0)
        except (TypeError, ValueError):
            variant = 0
        self.task_variant = variant
        bp = _task_blueprint(task_id, variant) if task_id else None
        self.files = {}
        self.repo = ""
        self._blueprint = None
        if paths is None and bp is not None:
            self.files = dict(bp["files"])
            self.repo = str(bp.get("repo") or "")
            self._blueprint = bp
        else:
            for p in (self._DEFAULT_PATHS if paths is None else paths):
                self.files[str(p)] = "\n".join(
                    LINES[i % len(LINES)] for i in range(480))
            if task_id == "unit":
                # Legacy paths= caller compatibility: only the built-in unit
                # task overrides tests/test_retry.py, exactly as before.
                self._blueprint = _task_blueprint("unit", variant)
                if "tests/test_retry.py" in self.files:
                    self.files["tests/test_retry.py"] = "\n".join([
                        "from src.retry import RetryPolicy",
                        "",
                        "",
                        "def test_backoff():",
                        "    policy = RetryPolicy()",
                        "    backoff = policy.backoff(3)",
                        "    expected_backoff = 3.0",
                        "    assert backoff == expected_backoff",
                    ])
        self.revisions = 0
        self.broken = False
        self.file_revisions = {}
        # Lines *introduced by fake edits* that look like code errors.  The
        # pristine template already contains "raise ValueError", so we must
        # not consider a file broken until an edit introduces such a line.
        self._bad_lines = {}

    def _failure_specs(self, kind=None):
        bp = self._blueprint
        if bp is None and self.task_id == "unit":
            bp = _task_blueprint("unit", self.task_variant)
        if not bp:
            return []
        out = []
        for spec in bp.get("failures", []):
            if kind and spec.get("kind") != kind:
                continue
            old = spec.get("old")
            if not old:
                continue
            hit = False
            paths = spec.get("paths") or ([spec.get("path")] if spec.get("path") else [])
            for p in paths:
                p = str(p)
                if p.endswith("/"):
                    prefix = p.rstrip("/") + "/"
                    if any(k.startswith(prefix) and old in v
                           for k, v in self.files.items()):
                        hit = True
                        break
                elif old in self.files.get(p, ""):
                    hit = True
                    break
            if hit:
                out.append(dict(spec))
        return out

    def task_failures(self, kind=None):
        """Active seeded task failures (spec dicts) not yet repaired."""
        return self._failure_specs(kind=kind)

    def task_failure(self):
        """Return (path, line_no) for the first seeded pytest failure, or None."""
        for spec in self.task_failures("pytest"):
            path = spec.get("path")
            old = spec.get("old") or ""
            if not path:
                continue
            text = self.files.get(path, "")
            for i, line in enumerate(text.splitlines(), 1):
                if old and old in line:
                    return path, i
            return path, 1
        return None

    def _failure_paths(self, spec):
        if spec.get("path"):
            return [str(spec["path"])]
        for p in spec.get("paths") or []:
            p = str(p)
            if p.endswith("/"):
                prefix = p.rstrip("/") + "/"
                hits = sorted(k for k in self.files if k.startswith(prefix))
                if hits:
                    return hits
            elif p in self.files:
                return [p]
        return sorted(self.files)

    def mock_actions(self):
        """Deterministic sequence of fake tool actions that repairs this task."""
        import copy as _copy
        failures = self.task_failures()
        actions = []
        if not failures:
            return actions
        spec0 = failures[0]
        paths = self._failure_paths(spec0)
        path0 = paths[0] if paths else sorted(self.files)[0]
        nlines = len(self.files.get(path0, "").splitlines())
        actions.append({"tool": "view_file",
                        "args": {"path": path0, "start": 1,
                                 "end": max(1, min(120, nlines))},
                        "eta": "short", "why": "view failing file"})
        tmpl = self._blueprint or {}
        grep_path = tmpl.get("grep_path") or ("/".join(path0.split("/")[:-1]) or ".")
        actions.append({"tool": "grep",
                        "args": {"pattern": str(spec0.get("grep") or "assert"),
                                 "path": grep_path + ("/" if not grep_path.endswith("/") else "")},
                        "eta": "short", "why": "locate failure marker"})
        for spec in failures:
            if spec.get("batch_command"):
                actions.append({"tool": "batch_script",
                                "args": {"commands": [spec["batch_command"]]},
                                "eta": "long", "why": "batch migration"})
            else:
                actions.append({"tool": "edit_file",
                                "args": {"path": spec.get("path"),
                                         "old": spec.get("old"),
                                         "new": spec.get("new")},
                                "eta": "short", "why": "repair seeded failure"})
        verify = (self._blueprint or {}).get("verify")
        if verify:
            actions.append(_copy.deepcopy(verify))
        return actions

    def content(self, path):
        return self.files[path]

    def has_path(self, path):
        return path in self.files

    def has_scope(self, scope):
        scope = _norm_path(scope)
        if not scope or scope in (".", "all"):
            return True
        return any(p == scope or p.startswith(scope + "/") for p in self.files)

    def snapshot(self):
        """JSON-serialisable snapshot used by multi.py state.jsonl resume."""
        return {
            "files": dict(self.files),
            "task_id": self.task_id,
            "task_variant": int(self.task_variant),
            "repo": self.repo,
            "revisions": int(self.revisions),
            "broken": bool(self.broken),
            "file_revisions": dict(self.file_revisions),
            "bad_lines": {p: sorted(v) for p, v in self._bad_lines.items()},
        }

    def restore(self, snap):
        if not isinstance(snap, dict) or not isinstance(snap.get("files"), dict):
            raise ValueError("invalid workspace snapshot")
        files = {}
        for k, v in snap["files"].items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("invalid workspace snapshot file entry")
            files[k] = v
        if not files:
            raise ValueError("workspace snapshot is empty")
        self.files = files
        self.task_id = snap.get("task_id")
        try:
            self.task_variant = int(snap.get("task_variant", 0) or 0)
        except (TypeError, ValueError):
            self.task_variant = 0
        self._blueprint = (_task_blueprint(self.task_id, self.task_variant)
                           if self.task_id else None)
        self.repo = str(snap.get("repo") or
                         ((self._blueprint or {}).get("repo") or ""))
        self.revisions = int(snap.get("revisions", 0))
        self.broken = bool(snap.get("broken", False))
        self.file_revisions = {str(k): int(v)
                               for k, v in (snap.get("file_revisions") or {}).items()}
        bad = snap.get("bad_lines") or {}
        # Snapshot stores the offending *line text* (see snapshot(): the set
        # comes from _is_bad_line over source lines), not integer line
        # numbers.  Keep the representation stable so a resume after an edit
        # that introduced a bad line can actually restore the workspace.
        self._bad_lines = {str(k): {str(x) for x in v}
                           for k, v in bad.items() if isinstance(v, list)}

    def view(self, path, start=1, end=200):
        start = max(1, int(start))
        end = max(start, int(end))
        lines = self.content(path).splitlines()
        end = min(end, len(lines))
        body = "\n".join("%4d  %s" % (ln, lines[ln - 1])
                         for ln in range(start, end + 1))
        return "```python\n# %s\n%s\n```" % (path, body)

    def edit(self, path, old="", new=""):
        old_s, new_s = str(old or ""), str(new or "")
        if path not in self.files:
            if old_s:
                return {"ok": False, "failure_kind": "path_not_found",
                        "error": "path not found: %s" % path}
            # old == "" explicitly creates a file in the fake workspace.
            text = ""
        else:
            text = self.files[path]
        if old_s:
            if old_s not in text:
                return {"ok": False, "failure_kind": "old_text_not_found",
                        "error": "old text not found in %s; file unchanged" % path}
            text = text.replace(old_s, new_s, 1)
        else:
            # old == "" is the explicit whole-file rewrite form (used by tests
            # and by models that pass a complete replacement).
            text = new_s
        self.files[path] = text
        self.revisions += 1
        self.file_revisions[path] = self.file_revisions.get(path, 0) + 1
        # Recompute introduced bad lines for this path.  Lines that disappeared
        # with the edit no longer poison the state.
        prev = {ln for ln in self._bad_lines.get(path, set()) if ln in text}
        if old_s:
            new_bad = {ln for ln in new_s.splitlines() if _is_bad_line(ln)
                       and ln in text}
            prev |= new_bad
        else:
            prev = {ln for ln in text.splitlines() if _is_bad_line(ln)}
        self._bad_lines[path] = prev
        self.broken = any(self._bad_lines.values())
        return {"ok": True, "path": path, "lines": len(text.splitlines()),
                "replaced": len(new_s.splitlines()) if old_s else 0}

    def grep(self, path, pattern, limit=60):
        scope = _norm_path(path)
        if not self.has_scope(scope):
            return None
        hits = []
        for p, text in self.files.items():
            if not _path_in_scope(p, scope):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if pattern in line:
                    hits.append("%s:%d:  %s" % (p, i, line))
                    if len(hits) >= limit:
                        return "\n".join(hits)
        return "\n".join(hits)

    def broken_paths(self, scope=None, code_only=False):
        out = {}
        for p, lines in self._bad_lines.items():
            if not lines:
                continue
            if scope and not _path_in_scope(p, _norm_path(scope)):
                continue
            if code_only and not _is_code_path(p):
                continue
            out[p] = sorted(lines)
        return out

    def modified_count(self):
        return sum(1 for v in self.file_revisions.values() if v > 0)

FAIL_TXT = ("Traceback (most recent call last):\n"
            "  File \"tests/test_api.py\", line 21, in test_retry\n"
            "    assert r.status_code == 200\n"
            "AssertionError: 500 != 200\n[exit 1]\n")

LINES = ["def handler(request):", "    if not request.valid:", "        raise ValueError('bad input')",
         "    return cache_lookup(request.ident)", "class RetryPolicy:", "    max_attempts = 3",
         "    def backoff(self, attempt):", "        return min(30.0, 0.5 * 2 ** attempt)",
         "async def serve(req):", "    async with pool.acquire() as conn:",
         "        return await conn.execute(req.sql)"]

HINT = ("collected 480 items\n" + "".join(".F"[(i * 7) % 11 == 0] for i in range(480)) +
        "\n3 failed, 477 passed in 6.4s\n"
        "hint: this failure only reproduces with the FULL suite; run `-q tests/` "
        "or select the integration/e2e tests (`-k e2e`).")

_BAD_MARKERS = ("raise ", "syntaxerror", "traceback")
_CODE_EXTS = (".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs",
              ".java", ".c", ".cc", ".cpp", ".h", ".hpp", ".rb", ".sh")


def _norm_path(path):
    return str(path or "").replace("\\", "/").strip("/")


def _path_in_scope(path, scope):
    p = _norm_path(path)
    s = _norm_path(scope)
    if not s or s in (".", "all"):
        return True
    # Allow a simple trailing glob like "src/*" without importing fnmatch for
    # the common directory-prefix case.
    s = s[:-1] if s.endswith("*") else s
    s = s.rstrip("/")
    return p == s or p.startswith(s + "/")


def _is_bad_line(line):
    low = str(line).lower()
    return any(m in low for m in _BAD_MARKERS)


def _is_code_path(path):
    p = _norm_path(path).lower()
    return p.endswith(_CODE_EXTS)


def _fmt_seconds(duration_s, default):
    try:
        v = default if duration_s is None else float(duration_s)
    except (TypeError, ValueError):
        v = default
    return max(0.0, v)


def _p_fail_from_env():
    try:
        return float(os.environ.get("SIM_P_FAIL", "0") or 0)
    except (TypeError, ValueError):
        return 0.0


def _int_arg(v, default, lo=None, hi=None):
    try:
        n = int(v)
    except (TypeError, ValueError):
        n = int(default)
    if lo is not None:
        n = max(lo, n)
    if hi is not None:
        n = min(hi, n)
    return n


def _view(n=480, start=1, path="src/file.py"):
    lines = []
    for i in range(max(0, int(n))):
        ln = int(start) + i
        lines.append("%4d  %s" % (ln, LINES[(ln - 1) % len(LINES)]))
    return "```python\n# %s\n%s\n```" % (path, "\n".join(lines))


def _grep(n=60, pattern="assert", path="tests/"):
    return "\n".join("%s/test_%02d.py:%d:  %s" % (path.rstrip("/"), i % 40, (i * 7) % 900, pattern)
                     for i in range(1, max(1, int(n)) + 1))


def _output_for(name, a, duration_s=None):
    """Deterministic content from validated (or partially validated) args."""
    if name == "view_file":
        path = str(a.get("path") or "src/file.py")
        start = _int_arg(a.get("start"), 1, 1, 10 ** 9)
        end = _int_arg(a.get("end"), 200, 1, 10 ** 9)
        n = max(1, min(480, end - start + 1))
        return _view(n, start, path)
    if name == "grep":
        pattern = str(a.get("pattern") or "assert")
        path = str(a.get("path") or "tests/")
        n = _int_arg(a.get("max_hits"), 60, 1, 200)
        return _grep(min(max(1, n), 200), pattern, path)
    if name == "edit_file":
        path = str(a.get("path") or "src/file.py")
        new = str(a.get("new") or "")
        return "edited %s (%d lines replaced)\n%s" % (
            path, len(new.splitlines()), _view(40, 1, path))
    if name == "run_pytest":
        s = str(a.get("args") or "")
        dur = _fmt_seconds(duration_s, 6.1)
        if "-k e2e" in s or "e2e" in s:
            e2e = _fmt_seconds(duration_s, 214.6)
            return ("e2e matrix: 3 passed, 0 failed in %.1fs\n" % e2e
                    + _view(60, 1, "tests/e2e"))
        if "tests/" not in s:
            return HINT.replace("in 6.4s", "in %.1fs" % _fmt_seconds(duration_s, 6.4))
        return ("collected 480 items\n" + "".join(".F"[(i * 3) % 17 == 0] for i in range(480)) +
                "\n28 failed, 452 passed in %.1fs\n" % dur + _view(80, 1, "tests/"))
    if name == "run_build":
        target = str(a.get("target") or "all")
        dur = _fmt_seconds(duration_s, 0.8)
        return "build ok: target %s in %.1fs (fake)\n" % (target, dur)
    if name == "batch_script":
        commands = a.get("commands") or []
        if isinstance(commands, str):
            commands = [commands]
        elif not isinstance(commands, (list, tuple)):
            commands = []
        dur = _fmt_seconds(duration_s, 0.4)
        return ("".join("$ %s\nok\n" % c for c in commands)
                + "# simulated %.1fs\n" % dur + _grep(20, "assert", "tests"))
    return "ok\n" + _view(20)


def _fake_detailed_core(name, a, rnd=None, p_fail=None, state=None, duration_s=None):
    """Simulate one tool call without performing any real action.

    Returns a dict with keys: output, failed, failure_kind, tool_backend,
    returncode, injection_failed, task_result.  The output depends only on
    tool args, injected failure, optional fake workspace state and the
    sampled duration — never on the real filesystem or process environment.
    """
    a = a or {}
    try:
        pf = _p_fail_from_env() if p_fail is None else float(p_fail)
    except (TypeError, ValueError):
        pf = 0.0
    if pf <= 0:
        failed = False
    else:
        if rnd is None:
            # Deterministic fallback so callers without an RNG still get the
            # requested failure probability instead of a silent "always 0".
            # The seed depends only on (tool, args), so repeated calls with the
            # same inputs are reproducible.
            rnd = random.Random("%s|%r" % (name, sorted(a.items(), key=lambda kv: str(kv[0]))))
        failed = rnd.random() < pf
    if failed:
        return {"output": FAIL_TXT, "failed": True,
                "failure_kind": "injected_p_fail", "tool_backend": FAKE_TOOL_BACKEND,
                "returncode": 1, "injection_failed": True,
                "task_result": "not_run"}
    if name not in FAKE_TOOL_CATALOG:
        return {"output": "ok\n" + _view(20), "failed": False,
                "failure_kind": None, "tool_backend": FAKE_TOOL_BACKEND,
                "returncode": 0, "injection_failed": False,
                "task_result": "ok"}
    dur = _fmt_seconds(duration_s, 1.0)
    if state is not None:
        # Stateful fake workspace: observations depend on previous fake edits.
        if name == "view_file":
            path = str(a.get("path") or "src/file.py")
            start = _int_arg(a.get("start"), 1, 1, 10 ** 9)
            end = _int_arg(a.get("end"), 200, 1, 10 ** 9)
            if not state.has_path(path):
                return {"output": "view_file failed: path not found: %s\n" % path,
                        "failed": True, "failure_kind": "path_not_found",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "not_run"}
            return {"output": state.view(path, start, min(end, start + 479)),
                    "failed": False, "failure_kind": None,
                    "tool_backend": FAKE_TOOL_BACKEND, "returncode": 0,
                    "injection_failed": False, "task_result": "observed"}
        if name == "edit_file":
            path = str(a.get("path") or "src/file.py")
            r = state.edit(path, a.get("old") or "", a.get("new") or "")
            if not r.get("ok"):
                return {"output": "edit_file failed: %s\n" % r.get("error", "edit rejected"),
                        "failed": True, "failure_kind": r.get("failure_kind") or "edit_rejected",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "edit_rejected"}
            lines = len(str(a.get("new") or "").splitlines())
            return {"output": "edited %s (%d lines replaced)\n%s"
                              % (path, lines, state.view(path, 1, 40)),
                    "failed": False, "failure_kind": None,
                    "tool_backend": FAKE_TOOL_BACKEND, "returncode": 0,
                    "injection_failed": False, "task_result": "edited"}
        if name == "grep":
            pattern = str(a.get("pattern") or "assert")
            path = str(a.get("path") or "tests/")
            limit = _int_arg(a.get("max_hits"), 60, 1, 200)
            hits = state.grep(path, pattern, limit)
            if hits is None:
                return {"output": "grep failed: path does not exist: %s\n" % path,
                        "failed": True, "failure_kind": "path_not_found",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "not_run"}
            return {"output": hits, "failed": False, "failure_kind": None,
                    "tool_backend": FAKE_TOOL_BACKEND, "returncode": 0,
                    "injection_failed": False,
                    "task_result": "matches" if hits else "no_matches"}
        if name == "run_pytest":
            # Tests react to edits in code files (src/, tests/, etc.), never to
            # an unrelated notes/docs edit.  A pytest invocation without a
            # specific file covers the whole fake project.
            bad = state.broken_paths(code_only=True)
            if bad:
                path, lines = sorted(bad.items())[0]
                out = ("FAILED %s\n%s\n\n1 failed, 479 passed in %.1fs\n[exit 1]\n"
                       % (path, lines[0], _fmt_seconds(duration_s, 1.2)))
                return {"output": out, "failed": True,
                        "failure_kind": "state_syntax_error",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "tests_failed"}
            tfails = state.task_failures("pytest")
            if tfails:
                blocks = []
                for spec in tfails:
                    test = spec.get("test") or spec.get("path") or "tests/test_unknown.py"
                    message = spec.get("message") or "AssertionError: seeded task failure"
                    blocks.append("FAILED %s\n%s" % (test, message))
                out = ("\n".join(blocks) + "\n\n%d failed, %d passed in %.1fs\n[exit 1]\n"
                       % (len(tfails), max(0, 480 - len(tfails)),
                          _fmt_seconds(duration_s, 1.2)))
                return {"output": out, "failed": True,
                        "failure_kind": tfails[0].get("failure_kind") or "assertion_failure",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "tests_failed"}
            if name == "run_pytest":
                out = ("collected 480 items\n" + "." * 480 +
                       "\n0 failed, 480 passed in %.1fs\n" % _fmt_seconds(duration_s, 1.2))
            return {"output": out, "failed": False, "failure_kind": None,
                    "tool_backend": FAKE_TOOL_BACKEND, "returncode": 0,
                    "injection_failed": False, "task_result": "tests_passed"}
        if name == "run_build":
            target = str(a.get("target") or "all")
            bad = state.broken_paths(scope=None if target in ("", "all") else target,
                                     code_only=True)
            if bad:
                path, lines = sorted(bad.items())[0]
                out = ("build failed: %s: %s\n" % (path, lines[0])
                       + "# simulated %.1fs\n[exit 1]\n" % _fmt_seconds(duration_s, 1.0))
                return {"output": out, "failed": True,
                        "failure_kind": "state_syntax_error",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "build_failed"}
            bfails = state.task_failures("build")
            if bfails:
                spec = bfails[0]
                path = spec.get("path") or ""
                out = ("build failed: %s: %s\n" % (path, spec.get("message", "build regression"))
                       + "# simulated %.1fs\n[exit 1]\n" % _fmt_seconds(duration_s, 1.0))
                return {"output": out, "failed": True,
                        "failure_kind": spec.get("failure_kind") or "build_failure",
                        "tool_backend": FAKE_TOOL_BACKEND, "returncode": 1,
                        "injection_failed": False, "task_result": "build_failed"}
            out = "build ok (%d fake file(s) modified) in %.1fs\n" % (
                state.modified_count(), _fmt_seconds(duration_s, 1.0))
            return {"output": out, "failed": False, "failure_kind": None,
                    "tool_backend": FAKE_TOOL_BACKEND, "returncode": 0,
                    "injection_failed": False, "task_result": "build_ok"}
        if name == "batch_script":
            if state is not None:
                commands = a.get("commands") or []
                if isinstance(commands, str):
                    commands = [commands]
                elif not isinstance(commands, (list, tuple)):
                    commands = []
                for cmd in commands:
                    m = re.match(r"^sed\s+-i\s+['\"]s/([^/]+)/([^/]*)/g['\"]\s+(.+)$",
                                 str(cmd).strip())
                    if not m:
                        continue
                    old, new, globs = m.group(1), m.group(2), m.group(3).split()
                    for path in list(state.files):
                        if not any(fnmatch.fnmatch(path, g.strip()) for g in globs):
                            continue
                        text = state.files[path]
                        if old in text:
                            state.files[path] = text.replace(old, new)
                            state.revisions += 1
                            state.file_revisions[path] = state.file_revisions.get(path, 0) + 1
            return {"output": _output_for(name, a, duration_s=dur), "failed": False,
                    "failure_kind": None, "tool_backend": FAKE_TOOL_BACKEND,
                    "returncode": 0, "injection_failed": False,
                    "task_result": "script_ok"}
    out = _output_for(name, a, duration_s=dur)
    failed_stateless = False
    failure_kind = None
    task_result = "ok"
    if name == "run_pytest" and "tests/" in str(a.get("args") or ""):
        failed_stateless = True
        failure_kind = "tests_failed"
        task_result = "tests_failed"
    return {"output": out, "failed": failed_stateless,
            "failure_kind": failure_kind, "tool_backend": FAKE_TOOL_BACKEND,
            "returncode": 1 if failed_stateless else 0,
            "injection_failed": False, "task_result": task_result}


def _apply_joint_outcome(res, name, a, outcome, duration_s):
    """Apply the joint-sampled output length and failure type to a result.

    A state/injection failure from the core simulator is never hidden: only a
    previously-successful result can be turned into a joint failure.  Output
    resizing preserves the leading format marker and the trailing exit line.
    """
    r = dict(res)
    out = str(r.get("output") or "")
    try:
        import tool_joint
    except Exception:
        return r
    try:
        dur = float(duration_s) if duration_s is not None else 1.0
    except (TypeError, ValueError):
        dur = 1.0
    if not r.get("failed"):
        fk = outcome.get("failure_kind")
        if fk == "timeout":
            out = "tool timeout after %.1fs\n[exit 124]\n" % dur
            r.update({"failed": True, "failure_kind": "timeout", "returncode": 124,
                      "injection_failed": False, "task_result": "timeout"})
        elif fk == "tool_error":
            out = "tool error: simulated transient failure\n[exit 1]\n"
            r.update({"failed": True, "failure_kind": "tool_error", "returncode": 1,
                      "injection_failed": False, "task_result": "tool_error"})
        elif fk == "test_failed" and name in ("run_pytest", "run_build"):
            if name == "run_pytest":
                out = ("1 failed, 479 passed in %.1fs\n[exit 1]\n" % dur)
                tr = "tests_failed"
            else:
                out = "build failed: simulated test failure\n[exit 1]\n"
                tr = "build_failed"
            r.update({"failed": True, "failure_kind": "test_failed", "returncode": 1,
                      "injection_failed": False, "task_result": tr})
    target = outcome.get("output_chars")
    applied = False
    # Output length sampling must not manufacture observations: an empty grep
    # result (no matches) stays empty, and a failed call keeps its failure
    # receipt intact.  Only successful, non-empty receipts are resized.
    if target is not None and out.strip() and not r.get("failed"):
        out = tool_joint.resize_output(out, target)
        applied = True
    r["joint_output_chars_applied"] = applied
    r["output"] = out
    return r


def fake_detailed(name, a, rnd=None, p_fail=None, state=None, duration_s=None,
                  outcome=None):
    res = _fake_detailed_core(name, a, rnd=rnd, p_fail=p_fail,
                              state=state, duration_s=duration_s)
    if isinstance(outcome, dict):
        return _apply_joint_outcome(res, name, a, outcome, duration_s)
    return res


def fake(name, a, rnd=None):
    """Backward-compatible text-only wrapper."""
    return fake_detailed(name, a, rnd=rnd)["output"]
