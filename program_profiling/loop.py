"""Program Profiling loop engine: one JSON tool call per turn, ETA declared before execution.

Responsibility boundary: this process only *produces facts* (prompt size,
tool-duration quantiles, elapsed time).  It does NOT know or compute
``t_park`` and it does NOT decide park / offload / evict; it posts the
facts to the control plane and records the answer for analysis only.

Protocol (must hold for the control plane to use it):
  {"tool": "<name>", "args": {...}, "eta": "short|mid|long", "why": "<8 words>"}
  {"final": "<one sentence>"}

Events (one JSON per line, flushed immediately):
  run          manifest snapshot
  req          one LLM request (t_start..t_end, usage, cached_tokens)
  tool         one tool execution (dur_model_s vs dur_actual_s, eta vs true_class)
  protocol_error  unparsable / bad eta / bad args (never fatal)
  req_error       HTTP failure after retries
  final        model said done
  release      POST /programs/release result
"""
import argparse, hashlib, json, os, random, subprocess, sys, time, urllib.error, urllib.request
import pred_online

_PM = pred_online.load()
_HIST = {}

from pathlib import Path

from tools import TOOLS, ETA_CLASSES, eta_class, sample_dur, validate_args
from sim import fake_detailed, FAKE_TOOL_BACKEND, FakeWorkspaceState
from tasks import TASKS, materialize as materialize_task, pick as pick_task
import tool_joint
try:
    from program_profiling import tool_time as _tool_time
except Exception:
    import tool_time as _tool_time
try:
    from program_profiling import events_schema as _schema
except Exception:
    import events_schema as _schema
try:
    from program_profiling.version import HARNESS_VERSION
except Exception:
    from version import HARNESS_VERSION
try:
    from program_profiling import backend_info as _backend_info
except Exception:
    try:
        import backend_info as _backend_info
    except Exception:
        _backend_info = None
try:
    from program_profiling import workload as _workload
except Exception:
    try:
        import workload as _workload
    except Exception:
        _workload = None

SCHEMA_VERSION = _schema.SCHEMA_VERSION
CLOCK = "unix-epoch"
_WORDS = ("context token window cache block program reasoning acting tool status retry "
          "prefix suffix schema buffer evict restore pause resume lease guard sample metric bridge").split()

SYS = """You are an engineer working in a repo. You act by calling ONE tool per turn.

Available tools:
%s

Reply with exactly one JSON object and nothing else:
  {"tool": "<name>", "args": {...}, "eta": "short|mid|long", "why": "<8 words>"}
eta is YOUR estimate of how long THIS call will take, from the command's content
(a single test is short, a whole suite is long, an e2e run is long) and from how long
similar calls took earlier in this session:
  short < 2 s, mid 2-30 s, long > 30 s
eta is mandatory. When the task is done reply: {"final": "<one sentence>"}""" % "\n".join(
    "- %s: %s" % (k, v) for k, v in TOOLS.items())


def parse_obj(txt):
    """Whole-string JSON first, then the first balanced {...} block."""
    t = (txt or "").strip()
    if not t:
        return None, "empty reply"
    try:
        return json.loads(t), None
    except Exception:
        pass
    if "```" in t:
        seg = t.split("```")[1]
        if seg.startswith("json"):
            seg = seg[4:]
        try:
            return json.loads(seg.strip()), None
        except Exception:
            pass
    depth, start, instr, esc = 0, None, False, False
    for i, ch in enumerate(t):
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(t[start:i + 1]), None
                except Exception as e:
                    return None, "bad json: %s" % e
    return None, "no json object"


def post_json(url, payload, timeout=600, retries=1):
    last = None
    for attempt in range(retries + 1):
        retryable = True
        try:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}"), None, attempt + 1
        except urllib.error.HTTPError as e:
            body = (e.read(400) or b"").decode("utf-8", "replace")
            last = "HTTP %d %s" % (e.code, body[:200])
            retryable = e.code == 429 or e.code >= 500
        except Exception as e:
            last = str(e)[:200]
        if attempt < retries and retryable:
            time.sleep(1.0)
        elif not retryable:
            break
    return None, last, retries + 1


class Emit:
    def __init__(self, path, pid, run_id, append=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a" if append else "w", encoding="utf-8")
        self.pid, self.run_id = pid, run_id

    def __call__(self, typ, **kw):
        rec = {"schema": SCHEMA_VERSION, "type": typ, "clock": CLOCK,
               "run_id": self.run_id, "pid": self.pid, "t": round(time.time(), 3)}
        rec.update(kw)
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()
        return rec

    def close(self):
        self.f.close()


def mock_reply(step, usage_cached, max_steps=4, task=None, state=None):
    def _wrap(obj):
        return {"choices": [{"message": {"content": json.dumps(obj)}}],
                "usage": {"prompt_tokens": 1200 + step * 40, "completion_tokens": 48,
                          "prompt_tokens_details": {"cached_tokens": usage_cached}}}

    if state is not None:
        actions = state.mock_actions()
        if actions:
            if max_steps >= 5:
                if step < max_steps - 1:
                    if step < len(actions):
                        obj = json.loads(json.dumps(actions[step]))
                    else:
                        safe = []
                        path0 = actions[0]["args"].get("path") if actions else None
                        if path0 and state.has_path(path0):
                            safe.append({"tool": "view_file",
                                         "args": {"path": path0, "start": 1, "end": 60},
                                         "eta": "short", "why": "safe re-read"})
                        grep_path = (getattr(state, "_blueprint", None) or {}).get("grep_path") or "."
                        if state.has_scope(grep_path):
                            safe.append({"tool": "grep",
                                         "args": {"pattern": "assert",
                                                  "path": grep_path if grep_path.endswith("/") else grep_path + "/"},
                                         "eta": "short", "why": "safe grep"})
                        if not safe:
                            safe = [{"tool": "view_file",
                                     "args": {"path": sorted(state.files)[0], "start": 1, "end": 20},
                                     "eta": "short", "why": "safe re-read"}]
                        obj = json.loads(json.dumps(safe[(step - len(actions)) % len(safe)]))
                    return _wrap(obj)
                return _wrap({"final": "mock task plan completed"})
            if max_steps == 4:
                edits = [a for a in actions
                         if a.get("tool") in ("edit_file", "batch_script")]
                verify = actions[-1] if actions[-1].get("tool") in ("run_pytest", "run_build") else None
                chosen = list(edits)
                if verify is not None:
                    chosen.append(verify)
                if len(chosen) < 3 and actions:
                    first = actions[0]
                    if first not in chosen:
                        chosen = [first] + chosen
                if step < 3:
                    act = chosen[step] if step < len(chosen) else actions[step % len(actions)]
                    return _wrap(json.loads(json.dumps(act)))
                return _wrap({"final": "mock task plan completed"})
    seq = [
        {"tool": "view_file", "args": {"path": "src/retry.py", "start": 1, "end": 120}, "eta": "short", "why": "small file"},
        {"tool": "grep", "args": {"pattern": "retry", "path": "src/"}, "eta": "short", "why": "narrow pattern"},
        {"tool": "run_pytest", "args": {"args": "-q tests/test_retry.py::test_retry"}, "eta": "short", "why": "single test"},
        {"final": "done after one test"},
    ]
    # Long mock flows: keep alternating tool calls until the last step, then
    # finish; keeps `--max-steps N` meaning N reasoning/acting rounds.
    if max_steps >= 5 and step < max_steps - 1:
        tools_seq = seq[:-1]
        obj = json.loads(json.dumps(tools_seq[step % len(tools_seq)]))
    else:
        obj = seq[min(step, len(seq) - 1)]
    return _wrap(obj)


def start_pause_sink(port, ev):
    """A2: control plane POSTs /pause {pid, from, to, reason}; harness only records."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            if self.path != "/pause":
                self.send_response(404); self.end_headers(); return
            pid, f0 = body.get("pid"), body.get("from")
            if pid is None or f0 is None:
                self.send_response(400); self.end_headers(); return
            ev("pause", kind="pause", pid=pid, **{"from": float(f0),
                                                  "to": float(body["to"]) if body.get("to") is not None else None},
               reason=body.get("reason", ""), applied=False,
               mode="record-only")
            self.send_response(204); self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _stream_chat(url, payload, timeout=600, retries=0, backoff=1.0, on_retry=None,
                 extra_headers=None):
    """A2-TTFT: 流式请求，返回 (resp_like, first_token_ts, err, attempts)。

    首个非空 delta 到达时刻即 first token；末尾 chunk 若带 usage 则回填。

    P2: HTTP 429/5xx 与网络/超时错误按 ``retries`` 重试（指数退避），
    其他 4xx 立即失败。失败时返回 (None, None, str(e), attempts)。
    """
    import urllib.request
    body = dict(payload); body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(body).encode()
    last_err = None
    attempts = int(retries) + 1
    for attempt in range(attempts):
        _hdrs = {"Content-Type": "application/json",
                 "User-Agent": "program-profiling/1.0",
                 "Accept": "application/json"}
        if extra_headers:
            _hdrs.update({str(k): str(v) for k, v in extra_headers.items()})
        req = urllib.request.Request(url, data=data, headers=_hdrs)
        parts, usage, first = [], None, None
        reasoning_parts = []
        saw_done = saw_finish = received = opened = False
        finish_reason = None
        bad_chunks = 0
        retryable = True
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                opened = True
                for raw in r:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    received = True
                    if chunk == "[DONE]":
                        saw_done = True
                        break
                    try:
                        j = json.loads(chunk)
                    except Exception:
                        bad_chunks += 1
                        continue
                    if j.get("usage"):
                        usage = j["usage"]
                    for ch in (j.get("choices") or []):
                        if ch.get("finish_reason"):
                            saw_finish = True
                            finish_reason = ch.get("finish_reason")
                        delta = ch.get("delta") or {}
                        piece = delta.get("content") or ""
                        rpiece = delta.get("reasoning_content") or ""
                        if piece:
                            if first is None:
                                first = time.time()
                            parts.append(piece)
                        if rpiece:
                            reasoning_parts.append(rpiece)
        except urllib.error.HTTPError as e:
            body_txt = ""
            try:
                body_txt = (e.read(400) or b"").decode("utf-8", "replace")
            except Exception:
                pass
            last_err = "HTTP %d %s" % (e.code, body_txt[:200])
            retryable = (not opened) and (e.code == 429 or e.code >= 500)
        except Exception as e:
            last_err = str(e)[:200]
            retryable = not opened
        else:
            problems = []
            if not (saw_done or saw_finish):
                problems.append("missing [DONE]/finish_reason")
            if usage is None:
                problems.append("missing usage")
            if not parts:
                problems.append("empty content")
            if bad_chunks:
                problems.append("%d malformed SSE chunk(s)" % bad_chunks)
            if problems:
                return None, first, "incomplete SSE: " + "; ".join(problems), attempt + 1
            resp = {"choices": [{"message": {"content": "".join(parts)}}], "usage": usage or {},
                    "_finish_reason": finish_reason,
                    "_reasoning_content": "".join(reasoning_parts)}
            return resp, first, None, attempt + 1
        if not retryable or attempt + 1 >= attempts:
            return None, None, last_err, attempt + 1
        delay = min(10.0, backoff * (2 ** attempt)) if backoff > 0 else 0.0
        if on_retry is not None:
            try:
                on_retry(attempt + 1, last_err, delay)
            except Exception:
                pass
        if delay > 0:
            time.sleep(delay)
    return None, None, last_err, attempts


def _nonstream_chat(url, payload, timeout=600, retries=0, backoff=1.0, on_retry=None,
                    extra_headers=None):
    """Real non-streaming chat completion: returns (resp_like, None, err, attempts).

    Non-streaming responses expose no first-token timestamp, so ``first_token``
    and TTFT are always null; total request latency and usage/cached tokens are
    retained. HTTP 429/5xx and network/timeout errors before a response body
    are retried like the streaming path.
    """
    body = dict(payload)
    body["stream"] = False
    body.pop("stream_options", None)
    data = json.dumps(body).encode()
    last_err = None
    attempts = int(retries) + 1
    for attempt in range(attempts):
        _hdrs = {"Content-Type": "application/json", "User-Agent": "program-profiling/1.0",
                 "Accept": "application/json"}
        if extra_headers:
            _hdrs.update({str(k): str(v) for k, v in extra_headers.items()})
        req = urllib.request.Request(url, data=data, headers=_hdrs)
        retryable = True
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            body_txt = ""
            try:
                body_txt = (e.read(400) or b"").decode("utf-8", "replace")
            except Exception:
                pass
            last_err = "HTTP %d %s" % (e.code, body_txt[:200])
            retryable = (e.code == 429 or e.code >= 500)
        except Exception as e:
            last_err = str(e)[:200]
            retryable = True
        else:
            try:
                j = json.loads(raw.decode("utf-8", "replace"))
            except Exception as e:
                return None, None, "invalid JSON response: %s" % str(e)[:160], attempt + 1
            if not isinstance(j, dict):
                return None, None, "non-stream response is not a JSON object", attempt + 1
            choices = j.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return None, None, "non-stream response missing choices", attempt + 1
            ch = choices[0]
            msg = ch.get("message") or {}
            content = msg.get("content")
            if not isinstance(content, str):
                return None, None, "non-stream response missing message.content", attempt + 1
            usage = j.get("usage")
            if not isinstance(usage, dict) or not usage:
                return None, None, "non-stream response missing usage", attempt + 1
            resp = {"choices": [{"message": {"content": content}}], "usage": usage,
                    "_finish_reason": ch.get("finish_reason"),
                    "_reasoning_content": msg.get("reasoning_content") or ""}
            return resp, None, None, attempt + 1
        if not retryable or attempt + 1 >= attempts:
            return None, None, last_err, attempt + 1
        delay = min(10.0, backoff * (2 ** attempt)) if backoff > 0 else 0.0
        if on_retry is not None:
            try:
                on_retry(attempt + 1, last_err, delay)
            except Exception:
                pass
        if delay > 0:
            time.sleep(delay)
    return None, None, last_err, attempts


def _eta_post(port, path, payload):
    if not port:
        return None
    try:
        body = json.dumps(payload).encode()
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read() or b"{}")
    except Exception:
        return None


def _realize_durs(pairs, threshold):
    """Summarise realized (tool, dur_model) samples; mirrors multi._realized."""
    import math as _m
    n = len(pairs)
    if not n:
        return {"n": 0, "long_threshold_s": threshold}
    durs = sorted(d for _, d in pairs)
    by_family = {}
    for name, d in pairs:
        by_family.setdefault(name, []).append(d)

    def _pct(v, p):
        i = min(len(v) - 1, max(0, int(_m.ceil(p * len(v))) - 1))
        return round(v[i], 4)

    fam = {}
    for k, v in by_family.items():
        v.sort()
        fam[k] = {"n": len(v), "median": _pct(v, 0.5), "p90": _pct(v, 0.9),
                  "max": round(v[-1], 4),
                  "long_share": round(sum(1 for x in v if x >= threshold) / len(v), 4)}
    return {"n": n, "long_threshold_s": threshold,
            "long_share": round(sum(1 for x in durs if x >= threshold) / n, 4),
            "median": _pct(durs, 0.5), "p90": _pct(durs, 0.9),
            "max": round(durs[-1], 4), "by_family": fam}


def _flag_given(argv, flag):
    return any(tok == flag or tok.startswith(flag + "=") for tok in argv)


def _extract_profiles(raw):
    """Accept a profile list, a load spec with program_profiles, or one profile."""
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict):
        return raw
    for k in ("program_profiles", "profiles"):
        if isinstance(raw.get(k), list):
            return raw[k]
    if isinstance(raw.get("programs"), list):
        return raw["programs"]
    if any(k in raw for k in ("name", "turns", "max_steps", "tool_time_model",
                              "time_scale", "tool_time", "task", "task_set")):
        return [raw]
    # A full load spec without profiles, or a wrapper dict, is not a profile list.
    return []


_LOOP_SPEC_KEYS = {
    "name", "desc", "workload", "scenario", "programs", "seed", "turns", "max_steps",
    "min_steps", "min_requests", "min_tools", "growth_words", "ctx_prefix", "max_tokens", "max_tool_s", "p_fail",
    "time_scale", "tool_time_model", "tool_time_scale", "long_tool_prob",
    "long_tool_threshold", "long_tool_median", "long_tool_sigma", "tool_time_config",
    "tool_time", "program_profiles", "api", "model", "task", "task_set", "task_ids",
    "task_id", "pairing", "repeats", "profile",
    # accepted multi/synthetic keys (ignored by the real-inference loop path)
    "l0", "growth", "growth_sigma", "inf_s", "inf_ctx_us", "dur_jitter", "fail_scale",
    "tool_mix", "arrival_model", "arrival_rate", "arrival_shape", "pause_model",
    "pause_prob", "pause_median", "pause_lo", "pause_hi", "pause_sigma", "pause_cap",
    "shared_prefix", "out_dir", "joint_outcome",
}

_LOOP_PROFILE_KEYS = {
    "name", "turns", "max_steps", "tool_time_model", "tool_time_scale", "long_tool_prob",
    "long_tool_threshold", "long_tool_median", "long_tool_sigma", "tool_time_config",
    "time_scale", "max_tool_s", "p_fail", "task_set", "task", "max_tokens",
    "min_steps", "min_requests", "min_tools", "growth_words", "ctx_prefix",
    "joint_outcome",
}
_MULTI_ONLY_PROFILE_KEYS = {
    "inf_s", "inf_ctx_us", "growth", "growth_sigma", "l0", "dur_jitter", "fail_scale",
}
_PROFILE_INT = {"turns", "max_steps", "max_tokens", "min_steps", "min_requests",
                "min_tools", "growth_words", "ctx_prefix"}
_PROFILE_FLOAT = {"tool_time_scale", "long_tool_prob", "long_tool_threshold",
                  "long_tool_median", "long_tool_sigma", "time_scale", "max_tool_s", "p_fail"}


def _apply_loop_load(a, argv):
    """Fill loop args from a shared loads/*.json; explicit CLI flags win."""
    if not a.load:
        return []
    try:
        with open(a.load, encoding="utf-8") as lf:
            spec = json.load(lf)
    except Exception as e:
        raise SystemExit("[loop] cannot read load %r: %s" % (a.load, e))
    if _workload is not None:
        try:
            spec = _workload.normalize(spec)
        except Exception as e:
            raise SystemExit("[loop] bad load workload: %s" % e)
    if not isinstance(spec, dict):
        raise SystemExit("[loop] load spec must be a JSON object")
    unknown = sorted(k for k in spec if k not in _LOOP_SPEC_KEYS)
    if unknown:
        print("[harness] warning: unknown load keys ignored: %s" % ", ".join(unknown),
              file=sys.stderr)
    int_keys = {"programs", "seed", "max_tokens", "min_steps", "min_requests",
                "min_tools", "growth_words", "ctx_prefix"}
    float_keys = {"max_tool_s", "p_fail", "time_scale", "tool_time_scale",
                  "long_tool_prob", "long_tool_threshold", "long_tool_median", "long_tool_sigma"}
    for key, attr, flag in (
            ("programs", "programs", "--programs"), ("seed", "seed", "--seed"),
            ("max_tokens", "max_tokens", "--max-tokens"), ("max_tool_s", "max_tool_s", "--max-tool-s"),
            ("p_fail", "p_fail", "--p-fail"), ("time_scale", "time_scale", "--time-scale"),
            ("task_set", "task_set", "--task-set"), ("task", "task", "--task"),
            ("task_id", "task_id", "--task-id"),
            ("min_steps", "min_steps", "--min-steps"), ("growth_words", "growth_words", "--growth-words"),
            ("min_requests", "min_requests", "--min-requests"),
            ("min_tools", "min_tools", "--min-tools"),
            ("ctx_prefix", "ctx_prefix", "--ctx-prefix"), ("api", "api", "--api"),
            ("model", "model", "--model")):
        if key in spec and not _flag_given(argv, flag):
            v = spec[key]
            setattr(a, attr, int(v) if key in int_keys else (float(v) if key in float_keys else v))
    if not _flag_given(argv, "--max-steps"):
        if "max_steps" in spec:
            a.max_steps = int(spec["max_steps"])
        elif "turns" in spec:
            a.max_steps = int(spec["turns"])
    if "task_ids" in spec and not _flag_given(argv, "--task-ids"):
        v = spec["task_ids"]
        a.task_ids = ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v or "")
    tt = dict(spec.get("tool_time") or {})
    for k in ("tool_time_model", "tool_time_scale", "long_tool_prob", "long_tool_threshold",
              "long_tool_median", "long_tool_sigma", "tool_time_config"):
        if k in spec:
            tt[k] = spec[k]
    for dest, key, flag in (
            ("tool_time_model", "tool_time_model", "--tool-time-model"),
            ("tool_time_scale", "tool_time_scale", "--tool-time-scale"),
            ("long_tool_prob", "long_tool_prob", "--long-tool-prob"),
            ("long_tool_threshold", "long_tool_threshold", "--long-tool-threshold"),
            ("long_tool_median", "long_tool_median", "--long-tool-median"),
            ("long_tool_sigma", "long_tool_sigma", "--long-tool-sigma"),
            ("tool_time_config", "tool_time_config", "--tool-time-config")):
        if not _flag_given(argv, flag) and tt.get(key) not in (None, ""):
            v = tt[key]
            if key == "tool_time_scale":
                v = float(v)
            elif key in ("long_tool_prob", "long_tool_threshold", "long_tool_median", "long_tool_sigma"):
                v = float(v)
            setattr(a, dest, v)
    if "joint_outcome" in spec and not _flag_given(argv, "--no-joint-outcome"):
        a.no_joint_outcome = not bool(spec["joint_outcome"])
    return spec.get("program_profiles") or []


def _apply_loop_profile(a, prof, argv):
    """Apply one program profile to loop args without overriding explicit CLI flags."""
    if not isinstance(prof, dict):
        return "base"
    for k, v in prof.items():
        if k == "name":
            continue
        if k == "joint_outcome":
            if not _flag_given(argv, "--no-joint-outcome"):
                a.no_joint_outcome = not bool(v)
            continue
        if k in _MULTI_ONLY_PROFILE_KEYS:
            continue
        if k not in _LOOP_PROFILE_KEYS:
            print("[program-profiling] warning: unknown profile key ignored by loop: %s" % k,
                  file=sys.stderr)
            continue
        attr, flag = ("max_steps", "--max-steps") if k in ("turns", "max_steps") else \
            (k, "--" + k.replace("_", "-"))
        if _flag_given(argv, flag):
            continue
        if k in _PROFILE_INT:
            v = int(v)
        elif k in _PROFILE_FLOAT:
            v = float(v)
        setattr(a, attr, v)
    return str(prof.get("name") or "profile")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("API", "http://127.0.0.1:8110/v1/chat/completions"))
    ap.add_argument("--model", default=os.environ.get("MODEL", "Qwen2.5-14B-Instruct"))
    ap.add_argument("--program-id", default=os.environ.get("PROGRAM_ID", "p0"))
    ap.add_argument("--run-id", default=os.environ.get("RUN_ID", time.strftime("run-%Y%m%d-%H%M%S")))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "logs"))
    ap.add_argument("--load", default="", help="path to loads/*.json (shared workload/profile spec)")
    ap.add_argument("--program-profiles", default="",
                    help="optional profile JSON (list or {programs/profiles:[...]}); overrides --load")
    ap.add_argument("--profile-index", type=int, default=None,
                    help="profile assigned to this program (default: digits in --program-id)")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")))
    ap.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "8")))
    ap.add_argument("--min-steps", type=int, default=int(os.environ.get("MIN_STEPS", "0")),
                    help="keep calling tools for at least this many steps; final is rejected earlier")
    ap.add_argument("--min-requests", type=int, default=None,
                    help="minimum number of requests (including the final one) before a final reply is accepted; default derives from --min-steps for backward compatibility")
    ap.add_argument("--min-tools", type=int, default=None,
                    help="minimum number of completed tool calls before a final reply is accepted; default 0")
    ap.add_argument("--no-joint-outcome", action="store_true",
                    help="disable the joint duration/output-length/failure sampler (old independent behavior)")
    ap.add_argument("--growth-words", type=int, default=int(os.environ.get("GROWTH_WORDS", "0")), help="extra filler words per turn; 0 = tool output drives growth")
    ap.add_argument("--ctx-prefix", type=int, default=int(os.environ.get("CTX_PREFIX", "0")))
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("MAX_TOKENS", "400")))
    ap.add_argument("--max-tool-s", type=float, default=float(os.environ.get("MAX_TOOL_S", "0")))
    ap.add_argument("--p-fail", type=float, default=0.0, help="mock: tool failure probability")
    ap.add_argument("--time-scale", type=float, default=float(os.environ.get("TIME_SCALE", "1.0")))
    ap.add_argument("--task", default=os.environ.get("TASK"))
    ap.add_argument("--task-set", default=os.environ.get("TASK_SET", "all"),
                    choices=["single", "all", "rotate", "e2e"])
    ap.add_argument("--task-ids", default=os.environ.get("TASK_IDS", ""),
                    help="optional comma-separated task ids; overrides task_set order")
    ap.add_argument("--task-id", default=os.environ.get("TASK_ID", ""),
                    help="explicit task id for this program (overrides task_set/task_ids)")
    ap.add_argument("--release-url", default=os.environ.get("RELEASE_URL", ""))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-bad", type=int, default=0, help="first N mock replies are malformed text")
    ap.add_argument("--mock-bad-args", type=int, default=0,
                    help="next N mock replies carry wrongly-typed args (tests validate_args)")
    ap.add_argument("--max-protocol-errors", type=int, default=3)
    ap.add_argument("--request-timeout", type=float,
                    default=float(os.environ.get("PROGRAM_PROFILING_REQUEST_TIMEOUT")
                                  or os.environ.get("HARNESS_REQUEST_TIMEOUT", "600")))
    ap.add_argument("--max-retries", type=int,
                    default=int(os.environ.get("PROGRAM_PROFILING_MAX_RETRIES")
                                or os.environ.get("HARNESS_MAX_RETRIES", "2")),
                    help="retries for HTTP 429/5xx and network/timeout errors (real backend)")
    ap.add_argument("--retry-backoff", type=float,
                    default=float(os.environ.get("PROGRAM_PROFILING_RETRY_BACKOFF")
                                  or os.environ.get("HARNESS_RETRY_BACKOFF", "1.0")))
    ap.add_argument("--non-stream", action="store_true",
                    help="real backend: use a non-streaming chat completion (no first-token/TTFT; usage and latency still recorded)")
    ap.add_argument("--send-program-id", action="store_true",
                    help="put program_id in the chat body (control plane needs it; vLLM rejects it)")
    ap.add_argument("--kv-tag", action="store_true",
                    help="send x-request-id: kv::<program_id>::<run>:<step> so a KV-park engine can associate blocks")
    ap.add_argument("--append", action="store_true", help="append to events.jsonl instead of truncating")
    ap.add_argument("--transcript", action="store_true",
                    help="write per-turn transcript.jsonl with full input messages and raw model output")
    ap.add_argument("--programs", type=int, default=int(os.environ.get("PROGRAMS", "1")),
                    help="A1: N>1 时并发起 N 个 program（每个独立 --program-id 后缀、独立 out-dir）")
    ap.add_argument("--pred", default="hgb", choices=["per_tool","hgb"],
                    help="M2: 在线预测器（hgb=pred_model_v2.pkl；per_tool=旧基线）")
    ap.add_argument("--eta-port", type=int, default=int(os.environ.get("ETA_PORT", "0")),
                    help="control plane port; the harness only posts facts, it does not decide")
    ap.add_argument("--pause-port", type=int, default=int(os.environ.get("PAUSE_PORT", "0")),
                    help="A2: POST /pause sink port")
    ap.add_argument("--tool-time-model", default=os.environ.get("TOOL_TIME_MODEL", "formula"),
                    choices=["formula", "short", "heavy", "mixed", "j1v3"],
                    help="tool duration model: formula=legacy; short=mini-swe-like; "
                         "heavy=short + long mixture; mixed=empirical J1 sum_* quantiles")
    ap.add_argument("--tool-time-scale", type=float,
                    default=float(os.environ.get("TOOL_TIME_SCALE", "1.0")))
    ap.add_argument("--long-tool-prob", type=float,
                    default=(float(os.environ["LONG_TOOL_PROB"]) if os.environ.get("LONG_TOOL_PROB") else None),
                    help="probability of a long duration draw (heavy default 0.55)")
    ap.add_argument("--long-tool-threshold", type=float,
                    default=(float(os.environ["LONG_TOOL_THRESHOLD"]) if os.environ.get("LONG_TOOL_THRESHOLD") else None))
    ap.add_argument("--long-tool-median", type=float,
                    default=(float(os.environ["LONG_TOOL_MEDIAN"]) if os.environ.get("LONG_TOOL_MEDIAN") else None))
    ap.add_argument("--long-tool-sigma", type=float,
                    default=(float(os.environ["LONG_TOOL_SIGMA"]) if os.environ.get("LONG_TOOL_SIGMA") else None))
    ap.add_argument("--tool-time-config", default=os.environ.get("TOOL_TIME_CONFIG", ""),
                    help="path to a JSON preset file (default program_profiling/tool_time.json)")
    a = ap.parse_args()
    if a.request_timeout is not None and a.request_timeout < 0:
        a.request_timeout = None  # -1 disables the business request timeout
    def _bad(msg):
        raise SystemExit("[loop] " + msg)
    argv = sys.argv[1:]
    load_profiles = _apply_loop_load(a, argv)
    cli_profiles = None
    if a.program_profiles:
        try:
            with open(a.program_profiles, encoding="utf-8") as pf:
                raw = json.load(pf)
        except Exception as e:
            _bad("cannot read --program-profiles %r: %s" % (a.program_profiles, e))
        cli_profiles = _extract_profiles(raw)
    _profiles = cli_profiles if cli_profiles is not None else load_profiles
    if _profiles is not None and not isinstance(_profiles, list):
        _bad("program_profiles must be a list of objects")
    if _profiles is not None and any(not isinstance(x, dict) for x in _profiles):
        _bad("program_profiles entries must be objects")
    for _pi, _pf in enumerate(_profiles or []):
        _plabel = "%s#%d" % (_pf.get("name") or "profile", _pi)
        for _k, _v in _pf.items():
            if _k in _MULTI_ONLY_PROFILE_KEYS:
                continue
            if _k == "name" or _v is None:
                continue
            if _k not in _LOOP_PROFILE_KEYS:
                print("[program-profiling] warning: unknown profile key ignored by loop: %s" % _k,
                      file=sys.stderr)
                continue
            if _k == "tool_time_model":
                if _v not in ("formula", "short", "heavy", "mixed", "j1v3"):
                    _bad("%s unknown tool_time_model: %r" % (_plabel, _v))
                continue
            if _k == "joint_outcome":
                if not isinstance(_v, bool):
                    _bad("%s joint_outcome must be true or false" % _plabel)
                continue
            try:
                if _k in _PROFILE_INT:
                    _v = int(_v)
                elif _k in _PROFILE_FLOAT:
                    _v = float(_v)
            except Exception:
                _bad("%s key %s is not numeric" % (_plabel, _k))
            if _k in _PROFILE_INT and _v < 0:
                _bad("%s %s out of range: %r" % (_plabel, _k, _v))
            if _k == "p_fail" and not (0.0 <= _v <= 1.0):
                _bad("%s %s out of range: %r" % (_plabel, _k, _v))
            if _k in ("time_scale", "tool_time_scale", "long_tool_sigma", "max_tool_s") and _v < 0:
                _bad("%s %s out of range: %r" % (_plabel, _k, _v))
            if _k == "long_tool_prob" and not (0.0 <= _v <= 1.0):
                _bad("%s %s out of range: %r" % (_plabel, _k, _v))
            if _k in ("long_tool_threshold", "long_tool_median") and _v <= 0:
                _bad("%s %s out of range: %r" % (_plabel, _k, _v))
    _pid_idx = a.profile_index if a.profile_index is not None \
        else int("".join(c for c in (a.program_id or "") if c.isdigit()) or 0)
    a._profile_index = _pid_idx
    a._profile_name = "base"
    if _profiles:
        _prof = _profiles[_pid_idx % len(_profiles)]
        a._profile_name = _apply_loop_profile(a, _prof, argv)
    _task_ids = [x.strip() for x in str(getattr(a, "task_ids", "") or "").split(",")
                 if x.strip()]
    if _task_ids:
        _known_ids = {str(t.get("id")) for t in TASKS}
        _bad_ids = [x for x in _task_ids if x not in _known_ids]
        if _bad_ids:
            _bad("unknown task_ids: %s" % ",".join(_bad_ids))
    a._task_ids = _task_ids
    _task_id = str(getattr(a, "task_id", "") or "").strip()
    if _task_id:
        _known_ids = {str(t.get("id")) for t in TASKS}
        if _task_id not in _known_ids:
            _bad("unknown task_id: %s" % _task_id)
    a._task_id = _task_id
    # Backward compatibility: old specs only had min_steps, which the old code
    # implemented as a step-index floor (one request per step).  Translate it
    # into an explicit request minimum and keep the two rules independent.
    if a.min_requests is None:
        a.min_requests = max(0, int(a.min_steps or 0))
    if a.min_tools is None:
        a.min_tools = 0
    if a.non_stream and a.mock:
        _bad("--non-stream is for the real backend only (drop --mock)")
    if int(a.min_requests) < 0:
        _bad("min_requests must be >= 0")
    if int(a.min_tools) < 0:
        _bad("min_tools must be >= 0")
    os.environ["SIM_P_FAIL"] = str(a.p_fail)
    def _rng(name, val, lo=None, hi=None):
        if val is None:
            return
        if (lo is not None and val < lo) or (hi is not None and val > hi):
            _bad("%s out of range: %r" % (name, val))
    _rng("tool_time_scale", a.tool_time_scale, 0)
    _rng("long_tool_prob", a.long_tool_prob, 0, 1)
    _rng("long_tool_threshold", a.long_tool_threshold, 1e-6)
    _rng("long_tool_median", a.long_tool_median, 1e-6)
    _rng("long_tool_sigma", a.long_tool_sigma, 0)
    _rng("p_fail", a.p_fail, 0, 1)
    _rng("time_scale", a.time_scale, 0)
    _rng("max_tool_s", a.max_tool_s, 0)
    if a.tool_time_model not in ("formula", "short", "heavy", "mixed", "j1v3"):
        _bad("unknown tool_time_model: %r" % a.tool_time_model)
    _tool_time.configure(model=a.tool_time_model, scale=a.tool_time_scale,
                         long_prob=a.long_tool_prob, long_threshold=a.long_tool_threshold,
                         long_median=a.long_tool_median, long_sigma=a.long_tool_sigma,
                         config_path=a.tool_time_config or None)
    _act = _tool_time.active()
    _act_tt = _act or {}
    _long_thr = a.long_tool_threshold if a.long_tool_threshold is not None \
        else float(_act_tt.get("long_threshold", 30.0))
    if a.programs > 1:
        import subprocess
        base_out = a.out_dir
        procs = []
        for i in range(a.programs):
            raw, skip = [], False
            for x in sys.argv[1:]:
                if skip: skip = False; continue
                if x == "--programs": skip = True; continue
                raw.append(x)
            child = [sys.executable, __file__] + raw
            child += ["--programs", "1",
                      "--program-id", "%s-p%d" % (a.program_id or "p", i),
                      "--out-dir", os.path.join(base_out, "p%d" % i),
                      "--seed", str(a.seed * 1000 + i),
                      "--profile-index", str(i)]
            child += ["--append"] if "--append" in sys.argv else []
            procs.append(subprocess.Popen(child))
        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            raise SystemExit("[loop] child program failed: %s" % rcs)
        return

    rnd = random.Random(a.seed)
    pid_idx = a._profile_index
    if _task_id:
        task = next(t for t in TASKS if str(t.get("id")) == _task_id)
        task = materialize_task(task, seed=a.seed, pid_index=0)
    else:
        task = pick_task(a.task_set, random.Random(a.seed), pid_idx,
                         task_ids=(a._task_ids or None))
        task = materialize_task(task, seed=a.seed, pid_index=pid_idx)
    fake_state = FakeWorkspaceState(task_id=task.get("id"),
                                    variant=int(task.get("variant") or 0))
    _long_plan = _tool_time.plan_long(rnd, a.max_steps, act=_act)
    task_text = a.task or task.get("prompt") or task["text"]
    prompt_sha256 = hashlib.sha256(task_text.encode("utf-8")).hexdigest()
    workspace_sha256 = hashlib.sha256(
        json.dumps(fake_state.snapshot()["files"], sort_keys=True,
                   ensure_ascii=False).encode("utf-8")).hexdigest()
    out = Path(a.out_dir) / a.run_id / a.program_id
    ev_path = out / "events.jsonl"
    ev = Emit(ev_path, a.program_id, a.run_id, append=a.append)
    tr = None
    tool_out = None
    if a.transcript:
        tr = open(out / "transcript.jsonl", "a" if a.append else "w", encoding="utf-8")
        tool_out = open(out / "tool_outputs.jsonl", "a" if a.append else "w", encoding="utf-8")
    def _tr(step, req_msgs, txt, usage, t_start, t_end, ft, err=None):
        if tr is None:
            return
        tr.write(json.dumps({"step": step, "model": a.model, "api": a.api,
                             "t_start": t_start, "t_end": t_end, "first_token": ft,
                             "request": req_msgs, "response": txt,
                             "usage": usage, "error": err}, ensure_ascii=False) + "\n")
        tr.flush()
    if a.pause_port:
        start_pause_sink(a.pause_port, ev)
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        sha = ""
    load_path = os.path.abspath(a.load) if a.load else None
    load_sha = None
    if load_path and os.path.exists(load_path):
        with open(load_path, "rb") as lf:
            load_sha = hashlib.sha256(lf.read()).hexdigest()
    manifest = {
        "schema": SCHEMA_VERSION, "kind": "manifest/v1",
        "harness_version": HARNESS_VERSION,
        "backend": "mock" if a.mock else "real", "clock": CLOCK,
        "first_token_semantics": "real streaming: time of first non-empty delta; null when mock/non-streaming",
        "time_scale_semantics": "scales synthetic tool sleep only; LLM inference time is not scaled",
        "fake_tools": True, "tool_backend": FAKE_TOOL_BACKEND,
        "pause_mode": "record-only",
        "run_id": a.run_id, "program_id": a.program_id,
        "profile": getattr(a, "_profile_name", "base"),
        "profile_index": getattr(a, "_profile_index", pid_idx),
        "seed": a.seed, "model": a.model,
        "api": a.api, "task": task_text, "task_id": task["id"], "max_steps": a.max_steps,
        "task_repo": task.get("repo"), "task_issue": task.get("issue_id"),
        "task_branch": task.get("branch"), "task_base_commit": task.get("base_commit"),
        "task_variant": task.get("variant"),
        "task_selection": ("explicit --task-id" if _task_id else "pick_task"),
        "prompt_sha256": prompt_sha256, "workspace_sha256": workspace_sha256,
        "max_tokens": a.max_tokens, "growth_words": a.growth_words,
        "ctx_prefix": a.ctx_prefix, "task_set": a.task_set,
        "task_ids": list(getattr(a, "_task_ids", []) or []),
        "time_scale": a.time_scale, "min_steps": a.min_steps,
        "min_requests": a.min_requests, "min_tools": a.min_tools,
        "max_tool_s": a.max_tool_s, "p_fail": a.p_fail, "git_sha": sha,
        "joint_outcome": (not bool(getattr(a, "no_joint_outcome", False))),
        "started_at": round(time.time(), 3),
        "mock": a.mock, "stream": (not a.mock and not a.non_stream),
        "non_stream": bool(a.non_stream),
        "response_mode": ("mock" if a.mock else ("nonstream" if a.non_stream else "stream")),
        "request_timeout": a.request_timeout, "max_retries": a.max_retries,
        "retry_backoff": a.retry_backoff,
        "backend_info": ({"kind": "mock"} if a.mock else
                         (_backend_info.probe(a.api, a.model, timeout=2.0)
                          if _backend_info is not None else {"kind": "real"})),
        "transcript": bool(a.transcript),
        "load": load_path, "load_sha256": load_sha,
        "tool_time_model": a.tool_time_model,
        "tool_time_scale": a.tool_time_scale, "long_tool_prob": a.long_tool_prob,
        "long_tool_threshold": a.long_tool_threshold, "long_tool_median": a.long_tool_median,
        "long_tool_sigma": a.long_tool_sigma, "long_threshold_s": _long_thr,
        "tool_time_config": (a.tool_time_config or None),
        "tool_time_effective": {k: _act_tt.get(k) for k in
                                ("model", "scale", "long_prob", "long_threshold",
                                 "long_median", "long_sigma", "long_cap")},
    }
    _cfg_view = {k: manifest.get(k) for k in (
        "harness_version", "profile", "seed", "model", "task", "task_id",
        "task_repo", "task_issue", "task_branch", "task_base_commit",
        "task_variant", "prompt_sha256", "workspace_sha256",
        "task_ids", "task_selection",
        "max_steps", "min_steps", "min_requests", "min_tools",
        "max_tokens", "growth_words", "ctx_prefix",
        "time_scale", "max_tool_s", "p_fail", "mock", "stream", "non_stream",
        "response_mode", "load_sha256",
        "joint_outcome",
        "tool_time_model", "tool_time_scale", "long_tool_prob",
        "long_tool_threshold", "long_tool_median", "long_tool_sigma",
        "tool_time_config", "tool_time_effective")}
    manifest["config_fp"] = hashlib.sha256(
        json.dumps(_cfg_view, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    ev("run", **{k: v for k, v in manifest.items() if k != "kind"})

    if a.ctx_prefix > 0:
        _unit = "The quick brown fox jumps over the lazy dog. "
        task_text = (_unit * int(a.ctx_prefix * 3.6 / len(_unit) + 1))[: int(a.ctx_prefix * 3.6)] + "\n\n" + task_text
    sys_prompt = SYS
    _limits = []
    if a.min_requests > 1:
        _limits.append("make at least %d requests (including this final one)" % a.min_requests)
    if a.min_tools > 0:
        _limits.append("complete at least %d tool calls" % a.min_tools)
    if _limits:
        sys_prompt += ("\n\nBefore replying final you must " + " and ".join(_limits)
                       + ". A final reply that does not meet these minimums is rejected and "
                       "you will be asked to continue; the two minimums are independent.")
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": task_text}]
    n_req = n_tool = n_err = n_protocol = n_truncated = 0
    n_attempts = 0
    n_final = n_final_early = 0
    ended_by = "max_steps"
    _tool_durs = []
    _prompt_tokens = None
    def _ctx_est():
        if _prompt_tokens is not None and not a.mock:
            return int(_prompt_tokens)
        return sum(len(str(mm.get("content", ""))) for mm in msgs) // 4
    try:
        from online2 import Predictor as _P2
        _P2 = _P2() if a.pred == "hgb" else None
    except Exception:
        _P2 = None
    cached = 0
    try:
        for step in range(a.max_steps):
            t0 = time.time()
            rid = "%s:%s:%d" % (a.run_id, a.program_id, step)
            _extra = ({"x-request-id": "kv::%s::%s" % (a.program_id, rid)}
                      if getattr(a, "kv_tag", False) else None)
            req_msgs = [{"role": m.get("role"), "content": m.get("content")} for m in msgs]
            if a.mock:
                if step < a.mock_bad:
                    resp = {"choices": [{"message": {"content": "I will now look at the file."}}],
                            "usage": {"prompt_tokens": 1000, "completion_tokens": 12,
                                      "prompt_tokens_details": {"cached_tokens": cached}}}
                elif step < a.mock_bad + a.mock_bad_args:
                    bad = {"tool": "view_file", "args": {"path": 123, "end": "lots"}, "eta": "short"}
                    resp = {"choices": [{"message": {"content": json.dumps(bad)}}],
                            "usage": {"prompt_tokens": 1000, "completion_tokens": 20,
                                      "prompt_tokens_details": {"cached_tokens": cached}}}
                else:
                    resp = mock_reply(step, cached, a.max_steps, task=task,
                                      state=fake_state)
                err, attempts, ft = None, 1, None
            elif a.non_stream:
                payload = {"model": a.model, "messages": msgs, "temperature": 0,
                           "max_tokens": a.max_tokens}
                if a.send_program_id:
                    payload["program_id"] = a.program_id
                resp, ft, err, attempts = _nonstream_chat(
                    a.api, payload, timeout=a.request_timeout,
                    retries=a.max_retries, backoff=a.retry_backoff,
                    on_retry=lambda n, e, d: ev("retry", step=step, attempt=n,
                                                request_id=rid, err=e, delay_s=round(d, 3)),
                    extra_headers=_extra)
            else:
                payload = {"model": a.model, "messages": msgs, "temperature": 0, "max_tokens": a.max_tokens}
                if a.send_program_id:
                    payload["program_id"] = a.program_id
                resp, ft, err, attempts = _stream_chat(
                    a.api, payload, timeout=a.request_timeout,
                    retries=a.max_retries, backoff=a.retry_backoff,
                    on_retry=lambda n, e, d: ev("retry", step=step, attempt=n,
                                                request_id=rid, err=e, delay_s=round(d, 3)),
                    extra_headers=_extra)
            n_attempts += max(1, int(attempts or 1))
            t1 = time.time()
            first_token = round(ft, 3) if ft is not None else None
            n_req += 1
            if err or not resp:
                n_err += 1
                ended_by = "req_error"
                ev("req_error", step=step, err=err, attempts=attempts, request_id=rid,
                   t_start=round(t0, 3), t_end=round(t1, 3))
                _tr(step, req_msgs, "", {}, round(t0, 3), round(t1, 3), None, err=err)
                break
            usage = resp.get("usage") or {}
            _pt = usage.get("prompt_tokens")
            if _pt:
                try:
                    _prompt_tokens = int(_pt)
                except (TypeError, ValueError):
                    pass
            cached = (((usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                       or usage.get("cached_tokens") or 0))
            _streamed = (not a.mock and not a.non_stream)
            _fts = ("none-nonstream" if a.non_stream
                    else ("stream-delta" if _streamed else "none-mock"))
            ev("req", step=step, t_start=round(t0, 3), t_end=round(t1, 3), dur_s=round(t1 - t0, 3),
               prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
               cached_tokens=cached, first_token=first_token, attempts=attempts,
               request_id=rid,
               ttft_s=(round(ft - t0, 3) if (ft is not None and _streamed) else None),
               stream=_streamed, usage_source=("mock" if a.mock else "api"),
               first_token_source=_fts,
               finish_reason=(None if a.mock else resp.get("_finish_reason")),
               truncated=((not a.mock) and resp.get("_finish_reason") == "length"),
               reasoning_chars=(0 if a.mock else len(resp.get("_reasoning_content") or "")),
               profile=getattr(a, "_profile_name", "base"))
            txt = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
            _tr(step, req_msgs, txt, usage, round(t0, 3), round(t1, 3), first_token)
            if (not a.mock) and resp.get("_finish_reason") == "length":
                n_truncated += 1
                n_protocol += 1
                ev("protocol_error", step=step, reason="truncated: finish_reason=length",
                   raw=(txt or "")[:200], truncated=True)
                msgs += [{"role": "assistant", "content": (txt or "")[:400]},
                         {"role": "user", "content": "Output was truncated by max_tokens "
                          "(finish_reason=length). Reply with one compact JSON object."}]
                ev("empty_retry", step=step, reason="truncated: finish_reason=length")
                if n_protocol >= a.max_protocol_errors:
                    ended_by = "truncated"
                    break
                continue
            obj, perr = parse_obj(txt)
            if obj is None or not isinstance(obj, dict):
                n_protocol += 1
                ev("protocol_error", step=step, reason=perr, raw=(txt or "")[:200])
                _g = random.Random("%s:%s:%d" % (a.seed, a.program_id, step))
                msgs += [{"role": "assistant", "content": txt[:400]},
                         {"role": "user", "content": "Invalid reply (%s). Reply with exactly one JSON object and nothing else." % perr}]
                ev("empty_retry", step=step, reason=perr)
                if n_protocol >= a.max_protocol_errors:
                    ended_by = "protocol_errors"
                    break
                continue
            if "final" in obj:
                ftext = obj.get("final")
                if not isinstance(ftext, str) or not ftext.strip():
                    n_protocol += 1
                    ev("protocol_error", step=step, reason="final must be a non-empty string",
                       raw=json.dumps(obj, ensure_ascii=False)[:200])
                    msgs += [{"role": "assistant", "content": txt[:400]},
                             {"role": "user", "content": "Invalid reply (final must be a non-empty "
                              "string). Reply with exactly one JSON object."}]
                    if n_protocol >= a.max_protocol_errors:
                        ended_by = "protocol_errors"
                        break
                    continue
                if "tool" in obj:
                    n_protocol += 1
                    ev("protocol_error", step=step, reason="reply has both final and tool",
                       raw=json.dumps(obj, ensure_ascii=False)[:200])
                    msgs += [{"role": "assistant", "content": txt[:400]},
                             {"role": "user", "content": "Invalid reply (final and tool are mutually "
                              "exclusive). Reply with exactly one JSON object."}]
                    if n_protocol >= a.max_protocol_errors:
                        ended_by = "protocol_errors"
                        break
                    continue
                if n_req < a.min_requests or n_tool < a.min_tools:
                    n_final_early += 1
                    _reasons = []
                    if n_req < a.min_requests:
                        _reasons.append("min_requests")
                    if n_tool < a.min_tools:
                        _reasons.append("min_tools")
                    ev("final_early", step=step, text=str(obj.get("final"))[:200],
                       reason=",".join(_reasons), n_req_so_far=n_req,
                       n_tool_so_far=n_tool, min_requests=a.min_requests,
                       min_tools=a.min_tools)
                    _need = []
                    if n_req < a.min_requests:
                        _need.append("%d more request(s) (need %d total, have %d)"
                                     % (a.min_requests - n_req, a.min_requests, n_req))
                    if n_tool < a.min_tools:
                        _need.append("%d more tool call(s) (need %d total, have %d)"
                                     % (a.min_tools - n_tool, a.min_tools, n_tool))
                    msgs += [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:200]},
                             {"role": "user", "content": "Not yet: " + "; ".join(_need)
                              + ". Reply with one tool JSON object."}]
                    continue
                n_final += 1
                ended_by = "final"
                ev("final", step=step, text=str(ftext)[:400])
                break
            name, argsobj, eta = obj.get("tool"), obj.get("args"), obj.get("eta")
            eta = (eta or "").lower() if isinstance(eta, str) else ""
            if name == "run_pytest" and isinstance(argsobj, dict) and "args" not in argsobj:
                argsobj = dict(argsobj)
                argsobj["args"] = ""
                ev("args_coerced", step=step, tool=name, raw="missing args -> ''")
            if isinstance(argsobj, str):
                _v = argsobj
                argsobj = {"pattern": _v} if name == "grep" else ({"path": _v} if name in ("view_file", "edit_file") else {"args": _v})
                ev("args_coerced", step=step, tool=name, raw=_v[:120])
            if name not in TOOLS or not isinstance(argsobj, dict) or eta not in ETA_CLASSES:
                n_protocol += 1
                bad = "bad tool" if name not in TOOLS else ("args not dict" if not isinstance(argsobj, dict) else "bad eta")
                ev("protocol_error", step=step, reason=bad, raw=json.dumps(obj, ensure_ascii=False)[:200])
                msgs += [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:400]},
                         {"role": "user", "content": "Invalid reply (%s). eta must be one of short|mid|long." % bad}]
                if n_protocol >= a.max_protocol_errors:
                    ended_by = "protocol_errors"
                    break
                continue
            clean_args, aerr = validate_args(name, argsobj)
            if aerr:
                n_protocol += 1
                ev("protocol_error", step=step, reason="bad args: " + aerr,
                   raw=json.dumps(obj, ensure_ascii=False)[:200])
                msgs += [{"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:400]},
                         {"role": "user", "content": "Invalid args (%s). Fix the types and resend." % aerr}]
                if n_protocol >= a.max_protocol_errors:
                    ended_by = "protocol_errors"
                    break
                continue
            argsobj = clean_args
            failed = False
            _fl = None
            out_sha256 = None
            out_truncated = False
            failure_kind = None
            try:
                _fl = _long_plan[step] if _long_plan is not None else None
                dur_model = sample_dur(name, argsobj, rnd, force_long=_fl, act=_act)
                _phase = tool_joint.phase_for(step, n_tool)
                _outcome = None
                if not bool(getattr(a, "no_joint_outcome", False)):
                    _outcome = tool_joint.sample_outcome(name, _phase, rnd, dur_model)
                res = fake_detailed(name, argsobj, rnd, p_fail=a.p_fail,
                                    state=fake_state, duration_s=dur_model,
                                    outcome=_outcome)
                out_text = res["output"]
                failed = bool(res.get("failed"))
                failure_kind = res.get("failure_kind")
                out_sha256 = hashlib.sha256(out_text.encode("utf-8")).hexdigest()
                out_truncated = len(out_text) > 40000
            except Exception as e:
                n_protocol += 1
                ev("protocol_error", step=step, reason="runtime: %s" % str(e)[:120],
                   raw=json.dumps(obj, ensure_ascii=False)[:200])
                if n_protocol >= a.max_protocol_errors:
                    ended_by = "protocol_errors"
                    break
                continue
            dur_actual = dur_model * a.time_scale
            capped = False
            if a.max_tool_s > 0 and dur_actual > a.max_tool_s:
                dur_actual, capped = a.max_tool_s, True
            scaled = capped or abs(a.time_scale - 1.0) > 1e-9
            _ctxc = _ctx_est()
            _hh = _HIST.get(name, [])
            _hm = sorted(_hh)[len(_hh) // 2] if _hh else {"view_file":0.6,"grep":0.8,"edit_file":0.5,"run_pytest":6.0,"run_build":8.0,"batch_script":2.0}.get(name, 1.0)
            _nc = 1
            try:
                _sc = str(argsobj.get("script") or argsobj.get("cmds") or "")
                _nc = max(1, sum(1 for _l in _sc.splitlines() if _l.strip()))
            except Exception:
                _nc = 1
            # Facts only: report the harness's own duration distribution.
            # t_park / p_long / park decisions belong to the control plane.
            _q10 = max(0.05, 0.5 * _hm)
            _q50 = float(_hm or 0.0)
            _q90 = max(_q50 * 2.0, _q50 + 0.05)
            _qsrc = "hist"
            try:
                import act_q
                _qd = act_q.q(name, json.dumps(argsobj, ensure_ascii=False), _hh,
                              [x for v in _HIST.values() for x in v], _ctxc, _nc, eta)
                if _qd:
                    _q10 = float(_qd.get(0.1) or _qd.get(0.05) or _q10)
                    _q50 = float(_qd.get(0.5) or _q50)
                    _q90 = float(_qd.get(0.9) or _qd.get(0.95) or _q90)
                    _qsrc = act_q.ver()
            except Exception:
                pass
            ev("eta_q", step=step, tool=name, eta_q10=round(_q10, 3),
               eta_q50=round(_q50, 3), eta_q90=round(_q90, 3),
               eta_s=round(_q50, 3), eta_s_p90=round(_q90, 3), eta_src=_qsrc)
            _dec = _eta_post(a.eta_port, "/eta", {
                "pid": a.program_id, "tool": name, "step": step,
                "cmd": json.dumps(argsobj, ensure_ascii=False),
                "hist": [round(float(x), 4) for x in _hh],
                "hist_all": [round(float(x), 4) for v in _HIST.values() for x in v],
                "ctx_tokens": _ctxc, "eta_cls": eta,
                "eta_s": round(_q50, 3),
                "eta_q10": round(_q10, 3), "eta_q50": round(_q50, 3), "eta_q90": round(_q90, 3),
                "n_cmd": _nc, "hist_med_s": round(_hm, 3),
                "elapsed_s": 0.0, "ts": round(time.time(), 3)}) or {}
            ev("eta_pre", step=step, tool=name, eta_cls=eta, ctx_tokens=_ctxc,
               eta_q10=round(_q10, 3), eta_q50=round(_q50, 3), eta_q90=round(_q90, 3),
               eta_s=round(_q50, 3), n_cmd=_nc, hist_med_s=round(_hm, 3),
               ctl_action=_dec.get("action"), ctl_p_long=_dec.get("p_long"),
               ctl_p_fit=_dec.get("p_fit"), ctl_worth=_dec.get("worth"),
               ctl_need_s=_dec.get("need_s"),
               ctl_t_park_s=_dec.get("t_park_s"), ctl_policy=_dec.get("policy"))
            ts = time.time()
            if not a.mock and dur_actual > 0:
                time.sleep(dur_actual)
            te = time.time()
            n_tool += 1
            _tool_durs.append((name, float(dur_model)))
            _h = _HIST.setdefault(name, [])
            _p2v = None
            if _P2 is not None:
                _ctx2 = _ctx_est()
                _p2v = _P2.predict(name, argsobj, _ctx2, step)
            if _p2v is not None:
                _pd = {"pred_s": round(float(_p2v), 3)}
            else:
                _pd = pred_online.predict(_PM, name, argsobj, _ctx_est(), step,
                                          sorted(_h)[len(_h) // 2] if _h else 0.0, len(_h)) or {}
            if _P2 is not None:
                _P2.observe(name, dur_model)
            _h.append(dur_model)
            _eta_ok = (not failed) and (eta == eta_class(dur_model))
            ev("tool", step=step, tool=name, args=argsobj, eta=eta, eta_ok=_eta_ok,
                failed=failed, ok=(not failed), fake_tool=True,
               tool_backend=FAKE_TOOL_BACKEND, failure_kind=failure_kind,
                returncode=res.get("returncode"), injection_failed=res.get("injection_failed"),
                task_result=res.get("task_result"),
                phase=_phase, joint_outcome_model=(_outcome or {}).get("model"),
               joint_output_chars=((_outcome or {}).get("output_chars")),
               joint_output_chars_applied=res.get("joint_output_chars_applied"),
               joint_failure_kind=((_outcome or {}).get("failure_kind")),
               profile=getattr(a, "_profile_name", "base"),
               out_chars=len(out_text), out_sha256=out_sha256,
               out_preview=out_text[:160], out_truncated=out_truncated,
               forced_long=(bool(_fl) if _fl is not None else None),
               true_class=eta_class(dur_model), dur_model_s=round(dur_model, 3),
               pred_s=_pd.get("pred_s"), pred_lo=_pd.get("pred_lo"), pred_hi=_pd.get("pred_hi"),
               dur_actual_s=round(te - ts, 3), time_scaled=scaled, t_start=round(ts, 3), t_end=round(te, 3),
               ctx_tokens=_ctxc)
            if tool_out is not None:
                tool_out.write(json.dumps({
                    "step": step, "tool": name, "args": argsobj,
                    "output": out_text, "failed": failed, "failure_kind": failure_kind,
                    "phase": _phase, "joint": _outcome,
                    "fake_tool": True, "tool_backend": FAKE_TOOL_BACKEND,
                    "dur_model_s": round(dur_model, 3),
                    "dur_actual_s": round(te - ts, 3)}, ensure_ascii=False) + "\n")
                tool_out.flush()
            _eta_post(a.eta_port, "/eta_done", {"pid": a.program_id, "step": step,
                                                 "dur_actual": round(dur_model if a.mock else (te - ts), 3)})
            msgs += [{"role": "assistant", "content": json.dumps({"tool": name, "args": argsobj, "eta": eta}, ensure_ascii=False)},
                     {"role": "user", "content": "[tool=%s elapsed=%.1fs]\n%s" % (name, dur_model, out_text[:40000] + (" growthpad" * a.growth_words if a.growth_words else ""))}]
    finally:
        if a.release_url and not a.mock:
            res, err, _ = post_json(a.release_url, {"program_id": a.program_id}, retries=0)
            ev("release", ok=(err is None), err=err, resp=(res or {}))
        _real = _realize_durs(_tool_durs, _long_thr)
        # A declared final reply that satisfied both minimum rules is the
        # unique completion verdict; earlier protocol/request hiccups remain
        # visible in their own counters but cannot contradict completion.
        _status = ("completed" if n_final else
                   ("req_error" if n_err else
                    ("truncated" if n_truncated else
                     ("protocol_errors" if n_protocol else "incomplete"))))
        ev("summary", n_req=n_req, n_tool=n_tool, n_req_error=n_err, n_protocol_error=n_protocol,
           n_truncated=n_truncated,
           n_attempts=n_attempts, n_physical_attempts=n_attempts,
           n_final=n_final, n_final_early=n_final_early, ended_by=ended_by,
           min_requests=a.min_requests, min_tools=a.min_tools,
           status=_status, profile=getattr(a, "_profile_name", "base"),
           harness_version=HARNESS_VERSION, config_fp=manifest.get("config_fp"),
           realized=_real, effective={"tool_time_model": a.tool_time_model,
                                       "tool_time_scale": a.tool_time_scale,
                                       "long_tool_prob": a.long_tool_prob,
                                       "long_threshold_s": _long_thr,
                                       "long_tool_median": _act_tt.get("long_median"),
                                       "long_tool_sigma": _act_tt.get("long_sigma"),
                                       "profile": getattr(a, "_profile_name", "base"),
                                       "time_scale": a.time_scale, "max_tool_s": a.max_tool_s,
                                       "p_fail": a.p_fail, "tool_time_config": a.tool_time_config or None,
                                       "joint_outcome_model": (
                                           None if bool(getattr(a, "no_joint_outcome", False))
                                           else tool_joint.JOINT_MODEL)})
        ev.close()
        if tr is not None:
            tr.close()
        if tool_out is not None:
            tool_out.close()
        try:
            events_sha = hashlib.sha256(ev_path.read_bytes()).hexdigest()
        except Exception:
            events_sha = None
        status = _status
        manifest_final = dict(manifest, finished_at=round(time.time(), 3), status=status,
                              n_req=n_req, n_tool=n_tool, n_req_error=n_err,
                              n_protocol_error=n_protocol, n_truncated=n_truncated,
                              n_final=n_final,
                              n_attempts=n_attempts,
                              n_final_early=n_final_early, ended_by=ended_by,
                              events="events.jsonl",
                              events_sha256=events_sha,
                              transcript_file=("transcript.jsonl" if a.transcript else None),
                              tool_outputs_file=("tool_outputs.jsonl" if a.transcript else None))
        manifest_path.write_text(json.dumps(manifest_final, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print("run=%s pid=%s req=%d tool=%d req_err=%d protocol_err=%d out=%s"
          % (a.run_id, a.program_id, n_req, n_tool, n_err, n_protocol, out))
    if status != "completed":
        print("[loop] run ended with status=%s (nonzero exit)" % status, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
