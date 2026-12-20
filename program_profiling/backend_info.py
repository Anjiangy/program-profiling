# -*- coding: utf-8 -*-
"""Probe an OpenAI-compatible inference endpoint and record its server metadata.

The harness is backend-agnostic: it only needs ``POST <api>`` with SSE streaming
and an OpenAI-style ``usage`` block.  This module captures enough server metadata
(``/version``, ``/v1/models``) to make a run attributable to a specific engine /
model build without coupling to vLLM internals.  It never raises.
"""
import json
import urllib.error
import urllib.request

INFO_SCHEMA = "harness-backend-info/v1"


def _base_url(api):
    api = str(api or "").strip()
    if "/v1/" in api:
        return api.split("/v1/", 1)[0]
    api = api.rstrip("/")
    if api.endswith("/v1"):
        api = api[:-3]
    return api


def _get_json(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": "harness/1.0",
                                                "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    txt = raw.decode("utf-8", "replace").strip()
    try:
        return json.loads(txt), txt
    except Exception:
        return None, txt[:500]


def probe(api, model=None, timeout=3.0):
    """Return a JSON-serializable metadata dict; ``ok`` means the server answered."""
    api = str(api or "").strip()
    out = {
        "schema": INFO_SCHEMA,
        "api": api,
        "requested_model": model,
        "ok": False,
        "model_found": False,
        "server_version": None,
        "models": [],
        "selected_model": None,
        "errors": [],
    }
    base = _base_url(api)
    if not base:
        out["errors"].append("empty api url")
        return out
    try:
        data, txt = _get_json(base + "/version", timeout)
        if isinstance(data, dict):
            ver = data.get("version") or data.get("server")
            if isinstance(ver, str) and ver:
                out["server_version"] = ver
            else:
                out["errors"].append("version: JSON lacks version string")
        else:
            out["server_version_raw"] = txt[:200] or None
            out["errors"].append("version: non-JSON response")
    except Exception as e:
        out["errors"].append("version: %s" % str(e)[:160])
    try:
        data, _ = _get_json(base + "/v1/models", timeout)
        items = (data or {}).get("data") if isinstance(data, dict) else None
        if isinstance(items, list) and items:
            for it in items:
                if not isinstance(it, dict):
                    continue
                mid = it.get("id")
                if not isinstance(mid, str) or not mid:
                    continue
                rec = {"id": mid}
                for k in ("max_model_len", "root", "parent", "owned_by"):
                    if it.get(k) is not None:
                        rec[k] = it.get(k)
                out["models"].append(rec)
            if not out["models"]:
                out["errors"].append("models: no valid model ids")
            if model:
                sel = next((m for m in out["models"] if m.get("id") == model), None)
                out["selected_model"] = sel
                out["model_found"] = sel is not None
                if sel is None:
                    out["errors"].append("requested model %r not served" % model)
            elif out["models"]:
                out["selected_model"] = out["models"][0]
        else:
            out["errors"].append("models: unexpected or empty response shape")
    except Exception as e:
        out["errors"].append("models: %s" % str(e)[:160])
    out["ok"] = bool(out["models"]) and bool(out["server_version"]) \
        and (not model or out["model_found"])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="probe an OpenAI-compatible backend")
    ap.add_argument("--api", default="http://127.0.0.1:8110/v1/chat/completions")
    ap.add_argument("--model", default="Qwen2.5-14B-Instruct")
    ap.add_argument("--timeout", type=float, default=3.0)
    a = ap.parse_args()
    print(json.dumps(probe(a.api, a.model, a.timeout), ensure_ascii=False, indent=2))
