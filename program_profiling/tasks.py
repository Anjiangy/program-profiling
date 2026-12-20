"""Task set modelled on SWE-smith issue types (bug / regression / build / import / perf / api / docs / batch).

Each entry: id, text (the user message), and the tool shape it should push the model toward.
Text is written from SWE-smith's problem_statement style; when the parquet is available these
strings can be replaced by real `problem_statement` values without touching the harness.

``materialize()`` turns a task template into a per-program issue instance.  It keeps the
issue text/expectations stable while deriving a deterministic issue id, repository branch,
base commit, prompt style and workspace variant from (task id, seed, program index).  The
variant is also passed to ``sim.FakeWorkspaceState`` so two programs of the same task have
different repository state and observable tool output instead of identical clones.
"""
import hashlib
import random

TASKS = [
    dict(id="unit",    text="tests/test_retry.py::test_backoff fails with an assertion error. Find the cause and fix it.",
         expect="run_pytest with a single node id", repo="acme/retry-kit",
         issue_title="RetryPolicy.backoff expectation drifts after refactor"),
    dict(id="pytest_e2e", text="Run the end-to-end suite: pytest -q tests/ -k e2e. It takes minutes; report the failures.",
         expect="run_pytest -q tests/ -k e2e (long window)", repo="northstar/ledger",
         issue_title="End-to-end checkout total is stale"),
    dict(id="full",    text="The whole test suite is red after a dependency bump. Run it, find every failure, fix them.",
         expect="run_pytest -q tests/", repo="helios/checkout",
         issue_title="Dependency bump breaks cart and tax tables"),
    dict(id="build",   text="`make build` fails while compiling the C extension. Find the offending file and fix it.",
         expect="run_build", repo="atlas/native-bridge",
         issue_title="Encoder truncation breaks the C extension build"),
    dict(id="import",  text="Importing `pkg.api` raises ImportError: cannot import name 'RetryPolicy'. Fix the import graph.",
         expect="grep + view_file + edit_file", repo="orion/policy-engine",
         issue_title="RetryPolicy symbol renamed without updating imports"),
    dict(id="perf",    text="Throughput regressed 3x on the e2e benchmark. Profile the slow path and fix it.",
         expect="run_pytest -k e2e / batch_script", repo="zephyr/analytics",
         issue_title="Scanner rebuilds its index on every call"),
    dict(id="api",     text="GET /x must return 201 instead of 200; update the handler and the contract tests.",
         expect="edit_file + run_pytest", repo="lumen/gateway",
         issue_title="Create-item handler returns 200 instead of 201"),
    dict(id="docs",    text="Sphinx docs build with warnings-as-errors; several docstrings reference removed APIs.",
         expect="grep + edit_file + run_build", repo="kepler/docs-site",
         issue_title="Docs still reference removed retry APIs"),
    dict(id="batch",   text="A migration touches 40 files: rename `retry_once` to `retry_with_backoff` everywhere.",
         expect="batch_script with many commands", repo="meridian/migrations",
         issue_title="Migration is blocked by legacy retry_once references"),
    dict(id="cache",   text="Session cache entries never expire: TTL_SECONDS is zero in src/session_cache/lru.py. Restore TTL expiry and verify the cache tests.",
         expect="view_file + edit_file + run_pytest", repo="vega/session-cache",
         issue_title="TTL expiry disabled in the session cache"),
    dict(id="cli",     text="The --dry-run flag of the CLI is inverted: its default should be True. Fix the parser and run the CLI tests.",
         expect="view_file + edit_file + run_pytest", repo="lattice/cli",
         issue_title="--dry-run default is inverted"),
    dict(id="config",  text="The service fails readiness checks because config/service.yaml sets timeout_ms to zero. Fix the configuration and run the config tests.",
         expect="view_file + edit_file + run_pytest", repo="prism/config-service",
         issue_title="Service config has a zero timeout"),
]

_PROMPT_STYLES = (
    "Issue {issue} in {repo} (branch {branch}, base {commit}):\n{text}\n\n"
    "Repository state: the checkout has the failing code and the relevant tests. "
    "Make a minimal fix and verify it before replying final.",
    "Repository: {repo}\nBranch: {branch}\nBase commit: {commit}\nIssue: {issue}\n\n"
    "{text}\n\nKeep the existing suite green and explain the fix when done.",
    "You are working in {repo} on branch {branch} at commit {commit}.\n"
    "Reported issue ({issue}): {text}\n\n"
    "This checkout reproduces the failure deterministically; use the tools to inspect and fix it.",
)


def pick(task_set, rnd, pid_index=0, task_ids=None):
    """Deterministic per-program task."""
    if task_ids:
        wanted = [str(x) for x in task_ids if str(x)]
        by_id = {str(t.get("id")): t for t in TASKS}
        unknown = [x for x in wanted if x not in by_id]
        if unknown:
            raise ValueError("unknown task ids: %s" % ",".join(unknown))
        if not wanted:
            raise ValueError("task_ids must be non-empty")
        return by_id[wanted[pid_index % len(wanted)]]
    if task_set == "e2e":
        return TASKS[1]
    if task_set == "single":
        return TASKS[0]
    if task_set == "all":
        return TASKS[pid_index % len(TASKS)]
    return TASKS[(pid_index + rnd.randrange(len(TASKS))) % len(TASKS)]


def materialize(task, seed=0, pid_index=0):
    """Return a deterministic, differentiated copy of ``task`` for one program.

    Different task templates already differ by id/repo/issue; two programs that happen
    to pick the same template (or the same task set with a larger ``--programs``) get
    different issue numbers, branches, commits, prompt styles and workspace variants.
    """
    key = "%s|%s|%s" % (task.get("id"), seed, pid_index)
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    variant = int(h[:8], 16) % 1000000 + 1
    repo = str(task.get("repo") or ("lab/%s" % task.get("id", "task")))
    issue_id = "%s-%d" % (task.get("id"), variant)
    branch = "fix/%s-%d" % (task.get("id"), variant)
    base_commit = hashlib.sha1(("%s|%s|%s" % (key, variant, task.get("id")))
                               .encode("utf-8")).hexdigest()[:12]
    prompt = _PROMPT_STYLES[variant % len(_PROMPT_STYLES)].format(
        repo=repo, issue=issue_id, branch=branch, commit=base_commit[:7],
        text=task.get("text", ""))
    out = dict(task)
    out.update({"repo": repo, "issue_id": issue_id, "branch": branch,
                "base_commit": base_commit, "variant": variant,
                "prompt": prompt})
    return out
