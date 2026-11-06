#!/usr/bin/env python3
"""One cheap credential probe of a model seat's account, made before a Run starts (framework/run/credprobe.py).

The seat's metering proxy (think_proxy.py) holds the seat's credential for the whole session; a credential that went
stale (a subscription whose login was replaced, a revoked key) answers every model call 401 / 403 and the seat cannot
play. Before every start of a Run, the Runner calls this script once per model seat, with the seat's credential
variables in this process's environment only (loaded from their files by framework/backends/docker.py CRED_LOADER:
the Runner's own process never holds a value), and refuses the start when the account rejects the probe.

    python3 credprobe_child.py ROUTE [--model NAME] [--timeout S]

ROUTE is the seat's gateway route (framework/backends/model_seats.py seat_route): anthropic, openrouter, chatgpt,
azure, azure_sol, or a native-harness vendor route (think_proxy.py VENDOR_ROUTES). The probe reads the same variables
and the same upstream overrides (THINK_*_UPSTREAM, $EO_SELFHOST_ROUTES) as the proxy and sends the same
authentication headers, to the cheapest endpoint of the route:

  chatgpt       GET /backend-api/wham/usage            (the plan's usage; no quota)
  openrouter    GET /v1/key                            (the key's own record; no cost)
  anthropic     POST /v1/messages, max_tokens 1        (no free endpoint takes a subscription token)
  azure*        GET /openai/v1/models                  (no cost)
  vendor routes a GET path the route allows (/v1/models, /v1/api-key, ...), Gemini GET /v1beta/models; an
                Anthropic-wire route POST /v1/messages/count_tokens when allowed, else /v1/messages with max_tokens 1
  auth=seat     not probed: the login is in the seat, the proxy holds no credential

It prints ONE JSON line {route, result, status, why} and never a credential, a header or a response body:
  ok       the account accepted the probe (2xx)
  stale    the account rejected it: 401, or 403 with a JSON body (a 403 page from a CDN is not the account's answer)
  unknown  anything else (429, 5xx, a network error, a missing variable): the start is not refused for it
  skipped  nothing to probe (auth=seat)
Standard library only.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

# the seat's metering proxy (players/metering/think_proxy.py): its route tables, upstreams and no-redirect opener;
# imported only, nothing is served. Run with python -I (no script dir on sys.path): the path is added here.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "players", "metering"))
import think_proxy as tp  # noqa: E402

CLAUDE_CODE_SYSTEM = "You are Claude Code, Anthropic's official CLI for Claude."


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _model(model: str | None) -> str:
    """The probe's model: --model, else the first plain name of the seat's model lock (THINK_MODEL)."""
    if model:
        return model
    for m in _env("THINK_MODEL").split(","):
        m = m.strip().split("/")[-1]
        if m and not any(c in m for c in "*?["):
            return m
    return ""


def request(route: str, model: str | None = None):
    """(url, method, headers, body) of the probe on `route`; (None, why) when there is nothing to probe or a variable
    is missing."""
    route = (route or "").strip().lower()
    opts = dict(x.split("=", 1) for x in os.environ.get("THINK_OPENAI_ROUTE", "").split(";")[1:] if "=" in x)
    if route == "chatgpt":
        tok, acct = _env("CODEX_ACCESS_TOKEN"), _env("CODEX_ACCOUNT_ID")
        if not tok:
            return None, "CODEX_ACCESS_TOKEN not set"
        return (tp.CHATGPT_UPSTREAM.rstrip("/") + "/backend-api/wham/usage", "GET",
                {"Authorization": f"Bearer {tok}", "chatgpt-account-id": acct, "originator": "codex_cli_rs",
                 "User-Agent": "codex_cli_rs"}, None)
    if route == "openrouter":
        key = _env("OPENROUTER_API_KEY")
        if not key:
            return None, "OPENROUTER_API_KEY not set"
        return tp.UPSTREAM.rstrip("/") + "/v1/key", "GET", {"Authorization": f"Bearer {key}"}, None
    if route == "anthropic":
        tok, m = _env("CLAUDE_CODE_OAUTH_TOKEN"), _model(model)
        if not tok:
            return None, "CLAUDE_CODE_OAUTH_TOKEN not set"
        if not m:
            return None, "no model to probe with"
        body = {"model": m, "max_tokens": 1, "system": CLAUDE_CODE_SYSTEM,
                "messages": [{"role": "user", "content": "hi"}]}
        return (tp.ANTHROPIC_UPSTREAM.rstrip("/") + "/v1/messages", "POST",
                {"Authorization": f"Bearer {tok}", "anthropic-version": "2023-06-01",
                 "anthropic-beta": "oauth-2025-04-20", "content-type": "application/json"},
                json.dumps(body).encode())
    if route in tp.AZURE_ROUTES:
        ep_var, key_var, _ = tp.AZURE_ROUTES[route]
        base, key = _env(ep_var).rstrip("/").removesuffix("/models"), _env(key_var)
        if not base or not key:
            return None, f"{ep_var} / {key_var} not set"
        return base + "/openai/v1/models", "GET", {"api-key": key}, None
    vendor = tp.VENDOR_ROUTES.get(route)
    if vendor is None:
        return None, f"no probe for route {route!r}"
    if vendor["auth"] == "seat" or opts.get("auth", "").strip().lower() == "seat":
        return None, "skipped: the login is in the seat"
    upstream = tp.vendor_upstream(route, vendor)
    key = _env(vendor["key"])
    if not upstream:
        return None, f"route {route} has no upstream"
    if not key:
        return None, f"{vendor['key']} not set"
    headers = {"Authorization": f"Bearer {key}"} if vendor["auth"] == "bearer" else {vendor["auth"]: key}
    if vendor["wire"] == "gemini":
        return upstream + "/v1beta/models", "GET", headers, None
    gets = sorted(p for meth, p in vendor["paths"] if meth == "GET")
    if gets:
        return upstream + gets[0], "GET", headers, None
    if vendor["wire"] == "anthropic":
        m = _model(model)
        if not m:
            return None, "no model to probe with"
        headers.update({"anthropic-version": "2023-06-01", "content-type": "application/json"})
        msgs = [{"role": "user", "content": "hi"}]
        if ("POST", "/v1/messages/count_tokens") in vendor["paths"]:
            return (upstream + "/v1/messages/count_tokens", "POST", headers,
                    json.dumps({"model": m, "messages": msgs}).encode())
        return (upstream + "/v1/messages", "POST", headers,
                json.dumps({"model": m, "max_tokens": 1, "messages": msgs}).encode())
    return None, f"no probe for route {route!r}"


def verdict(status: int | None, content_type: str = "") -> str:
    """ok | stale | unknown of an HTTP answer to the probe."""
    if status is None:
        return "unknown"
    if 200 <= status < 300:
        return "ok"
    if status == 401 or (status == 403 and "json" in (content_type or "").lower()):
        return "stale"
    return "unknown"


def probe(route: str, model: str | None = None, timeout: float = 30.0) -> dict:
    out = {"route": route, "result": "unknown", "status": None, "why": ""}
    req = request(route, model)
    if req[0] is None:
        out["why"] = req[1]
        if req[1].startswith("skipped"):
            out["result"] = "skipped"
        return out
    url, method, headers, body = req
    try:
        resp = tp.OPENER.open(urllib.request.Request(url, data=body, method=method, headers=headers),
                              timeout=timeout)
    except urllib.error.HTTPError as e:
        resp = e
    except Exception as e:  # noqa: BLE001  (a network error says nothing about the credential)
        out["why"] = type(e).__name__
        return out
    try:
        out["status"] = int(resp.status if hasattr(resp, "status") else resp.code)
        ctype = resp.headers.get("Content-Type", "") if resp.headers else ""
    finally:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    out["result"] = verdict(out["status"], ctype)
    out["why"] = {"ok": "accepted", "stale": "the account rejected the credential"}.get(out["result"],
                                                                                         "no verdict from this answer")
    return out


def main(argv: list[str]) -> int:
    import argparse  # noqa: PLC0415
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("route")
    p.add_argument("--model", default=None)
    p.add_argument("--timeout", type=float, default=30.0)
    a = p.parse_args(argv)
    print(json.dumps(probe(a.route, a.model, a.timeout), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
