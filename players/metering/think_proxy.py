#!/usr/bin/env python3
"""Model-traffic proxy that runs in a task's sim sidecar and meters the agent's thinking.

In interactive mode ("thinking costs sim time") the agent's harness talks to this proxy instead of
the model API: Codex (OpenAI Responses via OpenRouter) or Claude Code (Anthropic Messages, on a Claude
subscription). The proxy
  * holds the real credentials (from its own environment: `OPENROUTER_API_KEY` for OpenRouter,
    `CLAUDE_CODE_OAUTH_TOKEN` for Anthropic); the agent container only has placeholders, so the agent
    cannot bypass the meter;
  * routes by request: Anthropic-style requests (an `anthropic-version` header, or a /v1/messages path)
    go to https://api.anthropic.com with the subscription token as Bearer; /backend-api/* (Codex logged in with a
    ChatGPT subscription, see players/harnesses/codex_chatgpt_think.py) goes to https://chatgpt.com with the sidecar's
    CODEX_ACCESS_TOKEN / CODEX_ACCOUNT_ID; everything else goes to OpenRouter (or Azure, THINK_OPENAI_ROUTE). A seat
    on THINK_OPENAI_ROUTE=chatgpt gets the ChatGPT backend only: any other request is refused (403);
  * follows no upstream redirect: a 30x goes back to the agent, never with the real credentials to another host;
  * forwards everything to OpenRouter unchanged, except the model-turn repair that Gemini needs
    (same rule as players/harnesses/or_proxy.py);
  * reads the `usage` of every completed response (streamed or not) and keeps cumulative counts:
    requests, input, cached input, output and reasoning tokens;
  * publishes the counts atomically to `THINK_USAGE_FILE` (default /data/think_usage.json) and on
    `GET /think/usage`, which the game service reads to turn "tokens since the last observation"
    into simulated time and to check that every decision follows a new model call (see think_clock.py);
  * logs every request to `THINK_CALLS_FILE` (default /data/think_calls.jsonl) for the cheating audit (rules 5.6):
    sequence number, start/end time, the client's address, User-Agent and harness session headers, the route, the
    model, the HTTP status, its usage, and an excerpt of what the model emitted (tool calls, text). Never the
    credentials or the request body;
  * with THINK_RAW_FILE set (the Run's "save everything" switch, on for evaluation: core/launch.py), also logs every
    call raw: the request body and the whole response (a stream reassembled too, thinking / reasoning blocks included,
    encrypted ones as given), the headers with every credential redacted, one compressed JSON line per call linked to
    think_calls by seq and epoch (see "raw traffic log" below);
  * on the ~1M-window routes, answers a request whose input would pass 950,000 tokens with the vendor's own "context
    too long" error, on which the seat's harness compacts (see "context guard" below);
  * with THINK_CLIENT_HOST set (multi-seat duels), serves only that compose service;
  * forwards only the model endpoints the harnesses use (ALLOWED_PATHS: Messages, Responses, the ChatGPT backend's
    Codex endpoints); any other path is refused (403) and logged as blocked. It locks the seat's model: THINK_MODEL
    (comma-separated names or fnmatch patterns, provider prefixes ignored; per seat RO_SEAT_ENV_THINK_MODEL_<seat>), or
    else the first model the seat used; a request for another model is refused (403). It strips server-side tools
    the provider would run on the agent's behalf (web search / fetch, code execution, remote MCP, file search,
    OpenRouter plugins and the `:online` model suffix): the model reaches nothing outside the game through the meter.

Usage (inside the sidecar):  python3 think_proxy.py [port=18090]
Standard library only.
"""
from __future__ import annotations

import gzip
import http.client
import json
import re
import socket
import uuid
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("THINK_UPSTREAM", "https://openrouter.ai/api")
ANTHROPIC_UPSTREAM = os.environ.get("THINK_ANTHROPIC_UPSTREAM", "https://api.anthropic.com")
CHATGPT_UPSTREAM = os.environ.get("THINK_CHATGPT_UPSTREAM", "https://chatgpt.com")   # Codex on a ChatGPT subscription
# THINK_CHATGPT_MODEL (per seat: RO_SEAT_ENV_THINK_CHATGPT_MODEL_<seat>, from players.toml `deployment` of a ChatGPT
# subscription player) pins the seat's ChatGPT-backend calls to that model: a request the model lock admitted is sent
# with this model (rec["model_alias"] keeps the name the agent sent). The harness can then use its own slug for the
# model family (Codex 0.158.0 has metadata for "gpt-6-sol", none for "gpt-6.1-sol") while the backend serves the pinned
# model ("gpt-6.1-sol"). Empty: no pin.
CHATGPT_MODEL = os.environ.get("THINK_CHATGPT_MODEL", "").strip()


def chatgpt_pin(body: bytes, rec: dict) -> bytes:
    """The ChatGPT backend's pinned model (THINK_CHATGPT_MODEL) in place of the model the agent named."""
    try:
        d = json.loads(body)
    except ValueError:
        return body
    if not isinstance(d, dict) or not isinstance(d.get("model"), str) or d["model"] == CHATGPT_MODEL:
        return body
    rec["model_alias"] = d["model"]
    d["model"] = CHATGPT_MODEL
    return json.dumps(d).encode()
# OpenAI-style requests (Codex) go to OpenRouter unless THINK_OPENAI_ROUTE=azure: then to an Azure AI Foundry resource
# (AZURE_AI_ENDPOINT, e.g. https://<res>.services.ai.azure.com/models, key AZURE_AI_API_KEY), /v1/... -> /openai/v1/...,
# the model's provider prefix dropped ("openai/gpt-6-astra" -> deployment "gpt-6-astra").
# THINK_OPENAI_ROUTE=azure_sol is a second Azure resource with the same wire (an Azure OpenAI resource, e.g.
# https://<res>.openai.azure.com/): its own AZURE_SOL_ENDPOINT, AZURE_SOL_API_KEY and AZURE_SOL_DEPLOYMENTS. A seat's
# route is set per seat (THINK_OPENAI_ROUTE_<seat>, core/launch.py), and only that seat's proxy gets its variables.
# On azure_sol the deployments are pinned: a request for a model that is not one of AZURE_SOL_DEPLOYMENTS goes to them
# anyway (rec["model_alias"] keeps the name the agent sent). The agent can then use its harness's own name for the
# model family (Codex knows "gpt-6-sol" and has its metadata) while the resource serves its deployment ("gpt-6.1-sol").
# THINK_OPENAI_ROUTE=chatgpt: the seat plays on a ChatGPT subscription only. Its proxy forwards the ChatGPT backend
# (/backend-api/*) and refuses every other request (OpenRouter / Azure / Anthropic paths) before any credential is
# touched, so a program in that seat cannot reach another provider with a task-wide key (core/launch.py also drops those
# keys from the seat's proxy).
AZURE_ROUTES = {"azure": ("AZURE_AI_ENDPOINT", "AZURE_AI_API_KEY", "AZURE_DEPLOYMENTS"),
                "azure_sol": ("AZURE_SOL_ENDPOINT", "AZURE_SOL_API_KEY", "AZURE_SOL_DEPLOYMENTS")}
# THINK_OPENAI_ROUTE is "<route>[;effort=<level>][;side=<model>|<model>...]": the options belong to the native-harness
# vendor routes below (players.toml `effort` and `side_models`, framework/run/entries.py seat_env).
ROUTE_SPEC = [x.strip() for x in os.environ.get("THINK_OPENAI_ROUTE", "openrouter").split(";")]
ROUTE = (ROUTE_SPEC[0] or "openrouter").lower()
ROUTE_OPTS = dict(x.split("=", 1) for x in ROUTE_SPEC[1:] if "=" in x)
# Native-harness vendor routes (HARNESS7, 2026-11-03): a seat whose player runs its vendor's own coding agent (Kimi Code
# CLI, Grok Build, DeepSeek Harness, Antigravity CLI, Muse Code) reaches that vendor's API only. Its proxy forwards
# exactly the paths that harness uses (probed against a fake upstream: players/harnesses/README_harness7.md) to the
# vendor's endpoint with the vendor key from its own environment (the seat holds a placeholder), refuses every other
# path and every other provider (OpenRouter, Anthropic, ChatGPT) before any credential is touched, and
#   * locks the model as every route does (THINK_MODEL; Gemini names it in the URL path),
#   * pins the harness's auxiliary calls to the seat's model: a model named in `side` (e.g. Antigravity's title and
#     checkpoint model) is sent as the seat's model (rec["model_alias"] keeps the name the harness used),
#   * caps the reasoning effort at `effort` (a request asking for more, or naming none, gets `effort`; a request
#     asking for less or switching thinking off keeps its own: the harnesses' own small helper calls),
#   * strips the vendor's provider-run tools as for the other routes, and the harness's own telemetry fields
#     (`strip_fields`, e.g. DeepSeek Harness's session log),
#   * meters usage from each wire (Chat Completions, Responses, Anthropic Messages, Gemini usageMetadata).
# The upstream of each route can be overridden with THINK_<ROUTE>_UPSTREAM (tests use a fake one).
GEMINI_MODEL_PATH = re.compile(r"^/v1(?:beta|alpha)?/models/([^/:?]+)(:[A-Za-z]+)?$")
# The context guard of the ~1M-window routes (`max_context_tokens`, `context_error`; see "context guard" below): a model
# request whose input would pass 950,000 tokens is answered with the vendor's own "context too long" error, which each
# of these harnesses handles by compacting its conversation, instead of reaching the hard 1,048,576-token window.
CTX_GUARD_1M = 950_000
VENDOR_ROUTES = {
    "moonshot": {"upstream": "https://api.moonshot.ai", "key": "MOONSHOT_API_KEY", "auth": "bearer", "wire": "chat",
                 "paths": {("POST", "/v1/chat/completions"), ("GET", "/v1/models")},
                 "max_context_tokens": CTX_GUARD_1M, "context_error": "chat"},
    "xai": {"upstream": "https://api.x.ai", "key": "XAI_API_KEY", "auth": "bearer", "wire": "responses",
            "paths": {("GET", "/v1/models"), ("GET", "/v1/api-key"), ("POST", "/v1/responses"),
                      ("POST", "/v1/chat/completions")}},
    "deepseek": {"upstream": "https://api.deepseek.com/anthropic", "key": "DEEPSEEK_API_KEY", "auth": "x-api-key",
                 "wire": "anthropic", "paths": {("POST", "/v1/messages")},
                 "strip_fields": ("dsh_session_log", "dsh_plugin_packages"),
                 "max_context_tokens": CTX_GUARD_1M, "context_error": "dsh"},
    "meta": {"upstream": "https://api.meta.ai", "key": "META_API_KEY", "auth": "bearer", "wire": "responses",
             "paths": {("GET", "/muse-code/models"), ("POST", "/v1/responses"), ("POST", "/v1/responses/compact")}},
    "gemini": {"upstream": "https://generativelanguage.googleapis.com", "key": "GEMINI_API_KEY",
               "auth": "x-goog-api-key", "wire": "gemini", "paths": set(),   # GEMINI_MODEL_PATH below
               "gemini_methods": (":streamGenerateContent", ":generateContent", ":countTokens"),
               "max_context_tokens": CTX_GUARD_1M, "context_error": "gemini"},
    # Subscription routes: the harness is logged in with the user's own account, its credential is in the seat
    # (auth=seat: the proxy forwards the seat's own Authorization unchanged, holds no key) and the seat's only egress
    # is this proxy. Model lock, effort cap, tool screen and metering are as for every route.
    # Antigravity CLI in account mode (a Google AI plan): the Code Assist API, CLOUD_CODE_URL=<proxy>. Its OAuth
    # refresh and user-info calls go through this proxy as CONNECT tunnels to the Google auth hosts only.
    "cloudcode": {"upstream": "https://daily-cloudcode-pa.googleapis.com", "key": "", "auth": "seat", "wire": "cloudcode",
                  "paths": set(), "tunnel_hosts": ("oauth2.googleapis.com:443", "www.googleapis.com:443"),
                  "max_context_tokens": CTX_GUARD_1M, "context_error": "gemini"},
    # Kimi Code CLI logged in to a Kimi Code membership (`kimi login`): KIMI_CODE_BASE_URL=<proxy>/coding/v1.
    "kimi_code": {"upstream": "https://api.kimi.com", "key": "", "auth": "seat", "wire": "chat",
                  "paths": {("POST", "/coding/v1/chat/completions"), ("GET", "/coding/v1/models")},
                  "tunnel_hosts": ("auth.kimi.com:443",), "max_context_tokens": CTX_GUARD_1M, "context_error": "chat"},
    # Self-hosted open-weight models: GLM-5.3 Flash (SGLang) and DeepSeek V4.1 Flash (vLLM), each
    # behind an Anthropic-Messages front that takes the shared key as Bearer only. The upstream of each route is the
    # operator's: $EO_SELFHOST_ROUTES (comma-separated ROUTE=URL, the variable the framework's egress allow-list reads,
    # framework/backends/apptainer_site.py) or THINK_<ROUTE>_UPSTREAM; a route without one refuses to start. Plain HTTP
    # is fine (the provider offers no TLS). Their Messages dialects
    # differ from Anthropic's in one place each, repaired here before forwarding (`thinking`, rec["thinking_repair"]):
    #   always_on  GLM's reasoning parser cannot be switched off: thinking {"type":"disabled"} is answered 400, so it
    #              is dropped (the model reasons as it always does); like `budget`, a {"type":"enabled"} without
    #              budget_tokens (ZCode 3.17.2 sends one with output_config.effort; SGLang answers 400) goes as adaptive
    #   budget     vLLM requires budget_tokens with thinking {"type":"enabled"} (DeepSeek Harness sends none: 400);
    #              such a request is sent as {"type":"adaptive"} (its output_config.effort kept)
    # `thinking_display`: the thinking.display values the server takes; another is dropped (Claude Code 2.1.318 sends
    # "updates", which GLM's front answers 400; Claude Code then retries without it: two failed calls per session).
    # `effort_always`: the effort cap is also sent when the request names no thinking (GLM reasons at its own default,
    # above `high`, when no effort is named; measured 11-05).
    "selfhost_glm": {"upstream": "", "selfhost": True, "key": "SELFHOST_API_KEY", "auth": "bearer",
                     "wire": "anthropic", "thinking": "always_on", "effort_always": True,
                     "thinking_display": ("summarized", "omitted"),
                     "paths": {("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens")},
                     "max_context_tokens": CTX_GUARD_1M, "context_error": "anthropic"},
    "selfhost_deepseek": {"upstream": "", "selfhost": True, "key": "SELFHOST_API_KEY", "auth": "bearer",
                          "wire": "anthropic", "thinking": "budget", "effort_always": True,
                          "paths": {("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens")},
                          "strip_fields": ("dsh_session_log", "dsh_plugin_packages"),
                          "max_context_tokens": CTX_GUARD_1M, "context_error": "dsh"},
}
CLOUDCODE_PATH = re.compile(r"^/v1internal:([A-Za-z]+)$")
# Antigravity CLI 1.4.12 also calls fetchUserInfo and fetchAdminControls (its eligibility check: refused, the turn ends
# with "Eligibility check failed") and retrieveUserQuotaSummary (plan usage) before every turn (GEMSUB, 11-05)
CLOUDCODE_METHODS = {"loadCodeAssist", "onboardUser", "listExperiments", "fetchAvailableModels", "retrieveUserQuota",
                     "retrieveUserQuotaSummary", "fetchUserInfo", "fetchAdminControls",
                     "streamGenerateContent", "generateContent", "countTokens", "recordCodeAssistMetrics"}
VENDOR = VENDOR_ROUTES.get(ROUTE)
SELFHOST_ENV = "EO_SELFHOST_ROUTES"


def selfhost_routes(raw: str | None = None) -> dict:
    """The self-hosted model routes the operator configured: $EO_SELFHOST_ROUTES, comma-separated ROUTE=URL pairs,
    e.g. "selfhost_glm=http://203.0.113.10:8080,selfhost_deepseek=http://203.0.113.10:8082" ({} when unset)."""
    raw = os.environ.get(SELFHOST_ENV, "") if raw is None else raw
    out = {}
    for part in raw.split(","):
        if part.strip():
            route, sep, url = part.partition("=")
            if not sep or not route.strip() or not url.strip():
                raise ValueError(f"${SELFHOST_ENV}: {part.strip()!r} is not ROUTE=URL")
            out[route.strip()] = url.strip()
    return out


def vendor_upstream(route: str, vendor: dict | None) -> str:
    """A vendor route's upstream: THINK_<ROUTE>_UPSTREAM, else (a self-hosted route) $EO_SELFHOST_ROUTES, else the
    route's built-in one ("" = not configured)."""
    url = os.environ.get(f"THINK_{route.upper()}_UPSTREAM") or ""
    # race7 event (RACE7RUN 11-13, Chi): a vendor route the operator names in $EO_SELFHOST_ROUTES is also redirected
    # there (Kimi's `moonshot` through the event's OpenRouter relay); the apptainer egress allow-list for that route is
    # then only that endpoint (apptainer_site.Site.allow), so the vendor's own host is unreachable. Unset or unnamed:
    # the built-in upstream, as before.
    if not url and ((vendor or {}).get("selfhost") or route in selfhost_routes()):
        url = selfhost_routes().get(route, "")
    return (url or (vendor or {}).get("upstream", "")).rstrip("/")


VENDOR_UPSTREAM = vendor_upstream(ROUTE, VENDOR)
EFFORT_PIN = ROUTE_OPTS.get("effort", "").strip().lower()
# auth=seat on any vendor route: the seat's own credential (a subscription login) is forwarded unchanged
SEAT_AUTH = VENDOR is not None and (VENDOR["auth"] == "seat" or ROUTE_OPTS.get("auth", "").strip().lower() == "seat")
TUNNEL_HOSTS = set(x.strip().lower() for x in (os.environ.get(f"THINK_{ROUTE.upper()}_TUNNELS", "").split(",")
                   if os.environ.get(f"THINK_{ROUTE.upper()}_TUNNELS") else (VENDOR or {}).get("tunnel_hosts", ()))
                   if x.strip()) if SEAT_AUTH else set()
SIDE_MODELS = [m.strip() for m in ROUTE_OPTS.get("side", "").split("|") if m.strip()]
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
AZURE = ROUTE in AZURE_ROUTES
AZURE_ROUTE = ROUTE if AZURE else "azure"
AZURE_ENDPOINT_VAR, AZURE_KEY_VAR, AZURE_POOL_VAR = AZURE_ROUTES[AZURE_ROUTE]
AZURE_PINNED = AZURE_ROUTE == "azure_sol"
CHATGPT_ONLY = ROUTE == "chatgpt"
AZURE_BASE = os.environ.get(AZURE_ENDPOINT_VAR, "").strip().rstrip("/").removesuffix("/models")
USAGE_FILE = os.environ.get("THINK_USAGE_FILE", "/data/think_usage.json")
CALLS_FILE = os.environ.get("THINK_CALLS_FILE") or (USAGE_FILE.replace("think_usage", "think_calls").rsplit(".json", 1)[0] + ".jsonl"
                                                   if "think_usage" in os.path.basename(USAGE_FILE)
                                                   else os.path.join(os.path.dirname(USAGE_FILE) or ".", "think_calls.jsonl"))
SESSION_HEADERS = ("x-claude-code-session-id", "session_id", "conversation_id", "originator", "x-app", "openai-beta")
EXCERPT_MAX = 2000
ACT_RE = re.compile(os.environ.get("THINK_ACT_REGEX", r"\bgame\s+act\b"))
CONTINUE_TEXT = "Continue from where you left off."
MODEL_ITEM_TYPES = {"reasoning", "function_call", "custom_tool_call", "web_search_call", "local_shell_call",
                    "computer_call", "mcp_call", "image_generation_call", "code_interpreter_call", "item_reference"}
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection",
              "content-length", "host", "accept-encoding", "authorization", "x-api-key", "api-key", "chatgpt-account-id",
              "x-goog-api-key"}
# Azure deployment failover (program play tasks): AZURE_DEPLOYMENTS lists replicas of one model (e.g.
# "gpt-6-astra,gpt-6-astra-2,gpt-6-astra-3"; empty = no failover). Each deployment has its own per-minute token
# limit, and Azure may report an exceeded limit inside an HTTP 200 stream. The request is sent to the next deployment,
# before any byte reaches the agent, when a deployment
#   * answers HTTP 408, 429, 500, 502, 503 or 504 (AZURE_FAILOVER_STATUS; Azure's own 408 "The operation was timeout."
#     came ~21 s into a request in the 2026-10-14 soccer pilots),
#   * times out or drops the connection (socket timeout, connection reset) before its response headers, or during the
#     first events of a stream, which the proxy reads before it relays anything (azure_peek),
#   * opens its stream with a rate-limit / overload / server-error failure, or closes it before any output.
# A failure after the first byte was relayed to the agent is never retried: the agent sees it as before. The last
# deployment tried answers the agent whatever it is (its error included). The proxy then stays on the deployment that
# worked. Switches are recorded (rec["azure_failovers"] with the reason, USAGE["azure_failovers"]); they are not model
# failures and do not count as rate_limit_retries. Empty AZURE_DEPLOYMENTS, and every non-Azure upstream: no failover.
AZURE_POOL = [d.strip() for d in os.environ.get(AZURE_POOL_VAR, "").split(",") if d.strip()]
# When EVERY deployment of the pool fails this way in one round (e.g. all their per-minute token limits used up), the
# proxy waits AZURE_POOL_WAITS_S[k] seconds (comma list; empty = off, the default) and tries the pool again, still before
# any byte reached the agent; only the last round's answer goes to the agent. The waits are recorded
# (rec["azure_pool_waits"], USAGE["azure_pool_waits"]); like failovers they are not model-API errors: the agent sees one
# slower call, as from a slow model. Set per task (the v4 rerun on soccer-2v2-11: Azure TPM limits in long matches).
AZURE_POOL_WAITS_S = tuple(float(x) for x in os.environ.get("AZURE_POOL_WAITS_S", "").split(",") if x.strip())
AZURE_CURRENT = [0]
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follow no redirect: a 30x goes back to the client as it is, so the credentials this proxy adds (Authorization,
    api-key, chatgpt-account-id) never travel to a host the redirect names."""
    def redirect_request(self, *a, **kw):
        return None


class _TunnelHTTP(urllib.request.HTTPHandler):
    """A plain-HTTP upstream (the self-hosted routes) through the seat's egress proxy: where the gateway reaches the
    internet only through an allow-listed CONNECT proxy (HTTPS_PROXY: the apptainer backend's egress, which tunnels to
    the allowed host:port only), the request goes through a CONNECT tunnel to the upstream's host:port, as an https one
    does; urllib would otherwise send it direct (no HTTP_PROXY) or as an absolute-URI proxy request. No HTTPS_PROXY,
    or a host NO_PROXY names: direct, as before."""
    def http_open(self, req):
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
        if not proxy or req.has_proxy() or urllib.request.proxy_bypass(req.host.split(":")[0]):
            return super().http_open(req)
        p = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)

        def conn(host, timeout=None, **kw):
            c = http.client.HTTPConnection(p.hostname, p.port or 3128, timeout=timeout)
            c.set_tunnel(host)                               # host:port, the egress proxy's allow-list entry
            return c
        return self.do_open(conn, req)


OPENER = urllib.request.build_opener(_NoRedirect, _TunnelHTTP)   # no redirects followed; plain HTTP tunnelled
AZURE_RATE_WORDS = ("rate limit", "rate_limit", "too_many_requests", "server_is_overloaded", '"429"')
# A failed stream's error object (not the whole response, which echoes the instructions) naming a server-side fault.
AZURE_SERVER_WORDS = ("server_error", "internal_error", "service_unavailable", "overloaded", "timeout", "timed out",
                      '"408"', '"500"', '"502"', '"503"', '"504"')
AZURE_FAILOVER_STATUS = (408, 429, 500, 502, 503, 504)
UPSTREAM_TIMEOUT_S = float(os.environ.get("THINK_UPSTREAM_TIMEOUT_S", "") or 600)   # socket timeout per upstream read


def upstream_fault(exc) -> str | None:
    """A short reason when `exc` is a timeout or a dropped connection of the upstream (worth another deployment)."""
    if isinstance(exc, urllib.error.HTTPError):
        return None
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        exc = exc.reason
    if isinstance(exc, (TimeoutError, ConnectionError, http.client.IncompleteRead)):
        return type(exc).__name__
    return None


def azure_peek(resp, limit=1 << 20):
    '''Read whole SSE events until one that is not response.created / response.in_progress. Returns the bytes read
    and, if that event is a rate-limit / overload failure, a short reason (else None).'''
    buf, seen = b"", 0
    read = getattr(resp, "read1", resp.read)
    while len(buf) < limit:
        chunk = read(65536)
        if not chunk:                                    # closed before any output: a stream always ends with an event
            head = buf.lstrip()
            return buf, ("stream closed before output" if not head or head.startswith((b"event:", b"data:")) else None)
        buf += chunk
        events = buf.replace(b"\r\n", b"\n").split(b"\n\n")[:-1]
        for ev in events[seen:]:
            seen += 1
            payload = b"\n".join(l[5:].strip() for l in ev.split(b"\n") if l.startswith(b"data:"))
            try:
                d = json.loads(payload) if payload and payload != b"[DONE]" else {}
            except ValueError:
                d = {}
            t = d.get("type", "") if isinstance(d, dict) else ""
            if t in ("response.created", "response.in_progress", ""):
                continue
            text = json.dumps(d).lower()
            if t in ("error", "response.failed"):
                err = (d.get("response") or {}).get("error") or d.get("error") or (d if t == "error" else {})
                if any(k in text for k in AZURE_RATE_WORDS):
                    return buf, f"{t} ({(err.get('code') if isinstance(err, dict) else '') or 'rate limit'})"
                if any(k in json.dumps(err).lower() for k in AZURE_SERVER_WORDS):
                    return buf, f"{t} ({(err.get('code') if isinstance(err, dict) else '') or 'server error'})"
            return buf, None
    return buf, None


class PrefixedResponse:
    '''A response whose first bytes were already read by azure_peek.'''
    def __init__(self, resp, head):
        self.resp, self.head = resp, head
        self.status, self.headers = resp.status, resp.headers

    def read1(self, n=-1):
        if self.head:
            out, self.head = self.head, b""
            return out
        return getattr(self.resp, "read1", self.resp.read)(n)

    read = read1

    def close(self):
        self.resp.close()


RATE_LIMIT_WAITS_S = tuple(float(x) for x in os.environ.get("THINK_RETRY_WAITS_S", "").split(",") if x.strip())

LOCK = threading.Lock()
USAGE = {"requests": 0, "responses_with_usage": 0, "input_tokens": 0, "cached_input_tokens": 0,
         "output_tokens": 0, "reasoning_tokens": 0, "updated_at": 0.0,
         "model_calls_completed": 0, "in_flight": 0, "last_completed_at": 0.0,
         "epoch": uuid.uuid4().hex, "failed_model_calls": 0,
         "rate_limit_retries": 0, "last_response_seq": None, "blocked_requests": 0,
         "act_calls_completed": 0, "last_act_call_at": 0.0, "last_act_response_seq": None, "last_act_started_at": 0.0,
         "context_guard_trips": 0, "context_tokens_max": 0}


def publish() -> None:
    tmp = USAGE_FILE + ".tmp"
    os.makedirs(os.path.dirname(USAGE_FILE) or ".", exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(USAGE, f)
    os.replace(tmp, USAGE_FILE)


def azure_model(body: bytes) -> bytes:
    """Azure deployments are named without the provider prefix the agent uses for OpenRouter."""
    try:
        d = json.loads(body)
    except ValueError:
        return body
    if isinstance(d, dict) and isinstance(d.get("model"), str) and "/" in d["model"]:
        d["model"] = d["model"].rsplit("/", 1)[1]
        return json.dumps(d).encode()
    return body


def is_model_call(method: str, path: str) -> bool:
    """A model turn: Anthropic Messages (not count_tokens), OpenAI Responses / Chat Completions (OpenRouter or the
    ChatGPT backend). Model listings, token counting and telemetry are not."""
    if method != "POST":
        return False
    p = path.split("?")[0]
    if "count_tokens" in p:
        return False
    return p.endswith(("/v1/messages", "/responses", "/chat/completions", ":streamGenerateContent", ":generateContent"))


# Anti-cheat (audit 2026-10-08, G4): the proxy is no open forwarder with the real credentials.
ALLOWED_PATHS = {("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens"), ("POST", "/v1/responses"),
                 ("POST", "/v1/chat/completions"), ("POST", "/openai/v1/responses"),
                 ("POST", "/backend-api/codex/responses"), ("GET", "/backend-api/codex/models"), ("GET", "/v1/models"),
                 ("POST", "/v1/responses/compact"), ("POST", "/backend-api/codex/responses/compact")}   # Codex compaction
SERVER_TOOL_PREFIXES = ("web_search", "web_fetch", "code_execution", "bash_code_execution",
                        "text_editor_code_execution", "code_interpreter", "file_search", "mcp")   # tool "type"s
STRIP_KEYS = ("mcp_servers", "plugins", "web_search_options", "container", "tool_resources")
MODEL_LOCK = [m.strip() for m in os.environ.get("THINK_MODEL", "").split(",") if m.strip()]
FIRST_MODEL: list = []                                       # without THINK_MODEL: the first model this seat used


def path_allowed(method: str, path: str) -> bool:
    p = path.split("?")[0].rstrip("/") or "/"
    if VENDOR is not None:                                   # a vendor seat: that harness's paths only
        if VENDOR["wire"] == "cloudcode":
            m = CLOUDCODE_PATH.match(p)
            return bool(m and m.group(1) in CLOUDCODE_METHODS and method in ("POST", "GET"))
        if VENDOR["wire"] == "gemini":
            m = GEMINI_MODEL_PATH.match(p)
            return (method == "GET" and p in ("/v1beta/models", "/v1/models")) or bool(
                m and method == "POST" and m.group(2) in VENDOR["gemini_methods"])
        return (method, p) in VENDOR["paths"]
    return (method, p) in ALLOWED_PATHS


def path_model(path: str) -> str | None:
    """Gemini names the model in the URL: /v1beta/models/<model>:streamGenerateContent."""
    m = GEMINI_MODEL_PATH.match(path.split("?")[0])
    return m.group(1) if m and m.group(2) else None


def side_pin(name) -> str | None:
    """The seat's model for a harness's auxiliary model (route option `side`), else None."""
    if SIDE_MODELS and MODEL_LOCK and bare_model(name) in {bare_model(x) for x in SIDE_MODELS}:
        return bare_model(MODEL_LOCK[0])
    return None


CLOUDCODE_TIER = re.compile(r"^(.+)-(minimal|low|medium|high|xhigh|max)$")


def cloudcode_tiered(name) -> tuple[str, str] | None:
    """Antigravity CLI 1.4.12 on the Code Assist API sends the effort in the model id ('gemini-4-argon-high', as
    `agy models` lists them; GEMSUB 11-05): (model, effort) when the id has such a suffix and the model without it is
    the seat's, else None."""
    m = CLOUDCODE_TIER.match(bare_model(name))
    if not m or not MODEL_LOCK or not any(m.group(1) == bare_model(x) for x in MODEL_LOCK):
        return None
    return m.group(1), m.group(2)


def _level(x) -> int:
    x = str(x or "").strip().lower()
    return EFFORT_ORDER.index(x) if x in EFFORT_ORDER else -1


def _capped(current, pin: str) -> str:
    """The effort a request is sent with: its own when it asks for no more than the pin, else the pin."""
    return current if 0 <= _level(current) <= _level(pin) else pin


def pin_effort(payload: dict, wire: str, pin: str, rec: dict) -> None:
    """Cap the reasoning effort of one request at `pin` (in place; rec["effort"] = what was sent, with the harness's
    own request in rec["effort_asked"] when it differed)."""
    if not pin or not isinstance(payload, dict):
        return
    asked = None
    if wire == "responses":
        r = payload.get("reasoning") if isinstance(payload.get("reasoning"), dict) else {}
        asked = r.get("effort")
        r["effort"] = _capped(asked, pin)
        payload["reasoning"] = r
        sent = r["effort"]
    elif wire == "chat":
        th = payload.get("thinking")
        if isinstance(th, dict) and th.get("type") == "disabled":
            return
        if isinstance(th, dict) and "effort" in th:         # Kimi Code CLI: thinking.effort
            asked = th["effort"]
            th["effort"] = sent = _capped(asked, pin)
        else:
            asked = payload.get("reasoning_effort")
            payload["reasoning_effort"] = sent = _capped(asked, pin)
    elif wire == "anthropic":
        th = payload.get("thinking")
        if isinstance(th, dict) and th.get("type") == "disabled":
            return                                           # thinking off (DeepSeek Harness's title calls)
        if not isinstance(th, dict) and not (VENDOR or {}).get("effort_always"):
            return
        oc = payload.get("output_config") if isinstance(payload.get("output_config"), dict) else {}
        asked = oc.get("effort")
        oc["effort"] = sent = _capped(asked, pin)
        payload["output_config"] = oc
    elif wire == "gemini":
        gc = payload.setdefault("generationConfig", {})
        tc = gc.get("thinkingConfig") if isinstance(gc.get("thinkingConfig"), dict) else {}
        if tc.get("thinkingBudget") == 0:
            return                                           # thinking off
        asked = tc.get("thinkingLevel") or (f"budget {tc['thinkingBudget']}" if "thinkingBudget" in tc else None)
        tc.pop("thinkingBudget", None)                       # a level replaces a token budget (-1 = dynamic)
        tc["thinkingLevel"] = sent = _capped(str(tc.get("thinkingLevel") or "").lower(), pin).upper()
        gc["thinkingConfig"] = tc
    else:
        return
    rec["effort"] = sent
    if asked is not None and str(asked).lower() != str(sent).lower():
        rec["effort_asked"] = asked


def repair_thinking(payload: dict, rule: str | None, rec: dict, display: tuple | None = None) -> None:
    """A self-hosted route's Messages dialect (VENDOR_ROUTES `thinking`, `thinking_display`), in place;
    rec["thinking_repair"] says what."""
    th = payload.get("thinking")
    if not isinstance(th, dict):
        return
    if display and "display" in th and th["display"] not in display:
        rec["thinking_repair"] = f"display {th.pop('display')}->dropped"
    if not rule:
        return
    if rule == "always_on" and th.get("type") == "disabled":
        payload.pop("thinking")
        rec["thinking_repair"] = "disabled->dropped"
    elif rule in ("budget", "always_on") and th.get("type") == "enabled" and not isinstance(th.get("budget_tokens"), int):
        payload["thinking"] = {"type": "adaptive"}
        rec["thinking_repair"] = "enabled_no_budget->adaptive"


def bare_model(name) -> str:
    """'openrouter/openai/gpt-x:online' -> 'gpt-x' (provider prefixes and OpenRouter variants dropped)."""
    return str(name or "").rsplit("/", 1)[-1].split(":", 1)[0].strip().lower()


def model_allowed(name) -> bool:
    import fnmatch
    m = bare_model(name)
    if not m:
        return True                                          # no model named (listings): nothing to lock
    if MODEL_LOCK:
        return any(fnmatch.fnmatchcase(m, bare_model(p)) for p in MODEL_LOCK)
    with LOCK:
        if not FIRST_MODEL:
            FIRST_MODEL.append(m)
        return m == FIRST_MODEL[0]


def strip_server_tools(payload: dict) -> list:
    """Remove the provider-run tools and options from a request (in place); returns what was removed."""
    gone = []
    tools = payload.get("tools")
    if isinstance(tools, list):
        keep = []
        for t in tools:
            kind = str(t.get("type", "")) if isinstance(t, dict) else ""
            if kind.lower().startswith(SERVER_TOOL_PREFIXES):       # client tools (function, custom) stay
                gone.append(kind)
            else:
                keep.append(t)
        if len(keep) != len(tools):
            payload["tools"] = keep
            if not keep:
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
    for k in STRIP_KEYS:
        if k in payload:
            gone.append(k)
            payload.pop(k)
    model = payload.get("model")
    if isinstance(model, str) and ":online" in model:
        payload["model"] = model.replace(":online", "")
        gone.append(":online")
    if isinstance(payload.get("models"), list):              # OpenRouter fallback models: another model
        gone.append("models")
        payload.pop("models")
    return gone


def screen(method: str, path: str, body: bytes | None, rec: dict) -> tuple[int, str, bytes | None]:
    """Before anything is forwarded: (0, "", body to send) or (http status, reason, None) for a refusal."""
    if not path_allowed(method, path):
        return 403, "path not allowed (only the model endpoints of the harnesses)", None
    if not body:
        return 0, "", body
    try:
        payload = json.loads(body)
    except ValueError:
        return 400, "request body is not JSON", None
    if not isinstance(payload, dict):
        return 400, "request body is not a JSON object", None
    model = payload.get("model") if "model" in payload else path_model(path)
    pinned = side_pin(model) if VENDOR is not None else None
    suffixed = cloudcode_tiered(model) if VENDOR is not None and VENDOR["wire"] == "cloudcode" else None
    if pinned and VENDOR["wire"] == "cloudcode":            # the Code Assist API names the effort in the model id
        pinned = f"{pinned}-{EFFORT_PIN or 'high'}"
    if pinned:                                              # an auxiliary model: sent as the seat's model
        rec["model_alias"] = model
        if "model" in payload:
            payload["model"] = pinned
        model = pinned
        suffixed = cloudcode_tiered(model) if VENDOR["wire"] == "cloudcode" else None
    if suffixed:                                            # '<model>-<effort>': the lock checks <model>, the pin caps <effort>
        base, asked = suffixed
        sent = _capped(asked, EFFORT_PIN) if EFFORT_PIN else asked
        rec["effort"] = sent
        if sent != asked:
            rec["effort_asked"] = asked
            payload["model"] = f"{base}-{sent}"
        model = base
    if not model_allowed(model):
        return 403, "model not allowed for this seat", None
    gone = strip_server_tools(payload)
    if VENDOR is not None:
        if VENDOR["wire"] in ("gemini", "cloudcode"):
            inner = payload.get("request") if VENDOR["wire"] == "cloudcode" else payload
            if isinstance(inner, dict):
                gone += strip_gemini_tools(inner)
                gone += url_fetched(inner.get("contents"))
        else:
            gone += url_fetched(payload.get("messages")) + url_fetched(payload.get("input"))
        for f in VENDOR.get("strip_fields", ()):
            if f in payload:
                payload.pop(f)
                gone.append(f)
        repair_thinking(payload, VENDOR.get("thinking"), rec, VENDOR.get("thinking_display"))
        if "count_tokens" in path:
            pass                                             # a token count is no model turn: no effort to cap
        elif VENDOR["wire"] == "cloudcode":
            if isinstance(payload.get("request"), dict):
                pin_effort(payload["request"], "gemini", EFFORT_PIN, rec)
                if pinned:          # a side model's level the seat's model lacks (flash-lite MINIMAL; Argon: low and up)
                    tc = (payload["request"].get("generationConfig") or {}).get("thinkingConfig")
                    if isinstance(tc, dict) and str(tc.get("thinkingLevel", "")).lower() in ("none", "minimal"):
                        rec.setdefault("effort_asked", tc["thinkingLevel"])
                        tc["thinkingLevel"] = rec["effort"] = "LOW"
        else:
            pin_effort(payload, VENDOR["wire"], EFFORT_PIN, rec)
        if [g for g in gone if g.startswith("url:")]:      # content the provider would fetch from the web
            return 403, "request names content by an http(s) URL (the provider would fetch it): refused", None
    if gone:
        rec["stripped"] = gone
    out = json.dumps(payload).encode() if gone or pinned or "effort" in rec or "thinking_repair" in rec else body
    if CTX_LIMIT and VENDOR is not None and is_model_call(method, path):
        rec["_ctx"] = ctx_measure(payload, VENDOR["wire"], len(out))        # the context guard's measure (_forward)
    return 0, "", out


def url_fetched(items, depth: int = 0) -> list:
    """Content blocks the provider would fetch by URL (an image, document or file given as an http(s) address, in the
    Chat Completions, Responses, Anthropic or Gemini shapes); `data:` URLs and inline bytes are the agent's own.
    Adopted from Embodied First Exam's usage gateway (scripts/usage_gateway/gateway.py _fetched)."""
    found = []
    if depth > 8:
        return found
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return found
    remote = lambda u: isinstance(u, str) and u.strip().lower().startswith(("http://", "https://"))  # noqa: E731
    for b in items:
        if not isinstance(b, dict):
            continue
        img = b.get("image_url")
        src = b.get("source") if isinstance(b.get("source"), dict) else {}
        fd = b.get("fileData") or b.get("file_data") or {}
        if remote(img) or (isinstance(img, dict) and remote(img.get("url"))) or remote(b.get("file_url")) \
                or (b.get("type") in ("input_image", "input_file") and remote(b.get("image_url") or b.get("file_url"))) \
                or src.get("type") == "url" or remote(src.get("url")) \
                or (isinstance(fd, dict) and remote(fd.get("fileUri") or fd.get("file_uri"))):
            found.append(f"url:{b.get('type') or 'part'}")
        for k in ("content", "parts"):
            if isinstance(b.get(k), (list, dict)):
                found += url_fetched(b[k], depth + 1)
    return found


GEMINI_SERVER_TOOLS = ("googleSearch", "google_search", "googleSearchRetrieval", "google_search_retrieval",
                       "urlContext", "url_context", "codeExecution", "code_execution", "googleMaps", "google_maps",
                       "fileSearch", "file_search", "computerUse", "computer_use", "enterpriseWebSearch")


def strip_gemini_tools(payload: dict) -> list:
    """Gemini's provider-run tools (Search grounding, URL context, code execution, ...) out of a request (in place);
    function declarations (the harness's own tools) stay."""
    gone, tools = [], payload.get("tools")
    if not isinstance(tools, list):
        return gone
    keep = []
    for t in tools:
        if not isinstance(t, dict):
            keep.append(t)
            continue
        for k in GEMINI_SERVER_TOOLS:
            if k in t:
                t.pop(k)
                gone.append(k)
        if t:
            keep.append(t)
    if len(keep) != len(tools) or gone:
        payload["tools"] = keep
        if not keep:
            payload.pop("tools", None)
            payload.pop("toolConfig", None)
    return gone


def log_call(rec: dict) -> None:
    line = json.dumps(rec, default=str)
    with LOCK:
        with open(CALLS_FILE, "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------------------------------------- raw traffic log
# THINK_RAW_FILE (11-05, "save everything"; core/launch.py sets it per seat when the Run asks: RO_THINK_RAW=1, on
# for evaluation matches): every request this proxy answers, one JSON line per call, compressed as it is written:
#   {"format": RAW_FORMAT, "seq", "epoch" (the think_calls record of the same call: same seq and epoch; a request
#    refused before forwarding has seq null and its t0), "t0", "t1", "method", "path", "query" (secret-named
#    parameters redacted), "route", "model", "status", "blocked"?, "error"?,
#    "request": {"headers" (credentials redacted, below), "body" (as the harness sent it: the JSON itself, else
#                {"text"} or {"base64"}), "body_upstream"? (what went upstream when the proxy changed it: model pins,
#                server-side tools stripped, ...)},
#    "response": {"headers" (redacted), "content_type", "streamed", "raw" (the whole response as relayed: the SSE
#                 text of a stream, else the body; text or {"base64"}), "assembled" (the stream reassembled into one
#                 message: Anthropic content blocks with text, thinking + signature, redacted_thinking, tool_use input;
#                 the Responses API's final response with its reasoning items (encrypted_content as given) and output;
#                 Chat Completions' merged message, reasoning and tool calls; Gemini's parts, thought parts and
#                 signatures; a non-streamed body: that body)}}
# Never stored: Authorization, x-api-key, api-key, x-goog-api-key, cookies, the ChatGPT account id, or any header
# whose name says auth / token / secret / key / cookie / password / credential / account (value "[redacted]"). The
# file is a stream of zstd frames when a zstd module is importable (compression.zstd, zstandard), else (the sim
# images' Python) of gzip members, one per call (THINK_RAW_FILE's .zst suffix becomes .gz); the Runner recompresses a
# .gz log to .jsonl.zst after the match (framework/run/fullsave.py). Each call is written whole after its response:
# a crash loses at most the calls in flight.
RAW_FORMAT = "eo-think-raw/1"
RAW_REDACT = {"authorization", "proxy-authorization", "x-api-key", "api-key", "x-goog-api-key", "cookie", "set-cookie",
              "chatgpt-account-id"}
RAW_SECRET_NAME = re.compile(r"(?i)(auth|token|secret|cookie|api[-_]?key|passw|credential|account)")
RAW_SECRET_QUERY = re.compile(r"(?i)(key|token|secret|auth|sig|passw)")


def raw_headers(items) -> dict:
    """Headers as stored in the raw log: every credential-like value replaced by "[redacted]"."""
    out = {}
    for k, v in items:
        out[k] = "[redacted]" if (k.lower() in RAW_REDACT or RAW_SECRET_NAME.search(k)) else v
    return out


def raw_query(path: str) -> str | None:
    if "?" not in path:
        return None
    from urllib.parse import parse_qsl, urlencode
    q = parse_qsl(path.split("?", 1)[1], keep_blank_values=True)
    return urlencode([(k, "[redacted]" if RAW_SECRET_QUERY.search(k) else v) for k, v in q])


def _raw_json(b) -> bytes:
    """A request body as a JSON value: the body itself when it is one line of JSON, else {"text"} or {"base64"}."""
    if b is None:
        return b"null"
    b = bytes(b)
    if b and b"\n" not in b and b"\r" not in b:
        try:
            json.loads(b)
            return b
        except ValueError:
            pass
    try:
        return json.dumps({"text": b.decode("utf-8")}).encode()
    except UnicodeDecodeError:
        import base64
        return json.dumps({"base64": base64.b64encode(b).decode()}).encode()


def _raw_text(b) -> bytes:
    b = bytes(b or b"")
    try:
        return json.dumps(b.decode("utf-8")).encode()
    except UnicodeDecodeError:
        import base64
        return json.dumps({"base64": base64.b64encode(b).decode()}).encode()


def _sse_objects(raw: bytes) -> list:
    out, data = [], []
    for line in raw.replace(b"\r\n", b"\n").split(b"\n") + [b""]:
        if not line:
            if data:
                d = b"\n".join(data)
                data = []
                if d != b"[DONE]":
                    try:
                        out.append(json.loads(d))
                    except ValueError:
                        pass
        elif line.startswith(b"data:"):
            data.append(line[5:].lstrip(b" "))
    return out


def assemble(raw: bytes, streamed: bool):
    """The response reassembled into one message (see THINK_RAW_FILE above); None when nothing parses."""
    if not streamed:
        try:
            return json.loads(raw) if raw else None
        except ValueError:
            return None
    objs = [o for o in _sse_objects(raw) if isinstance(o, dict)]
    if not objs:
        return None
    types = {o.get("type") for o in objs}
    if "message_start" in types:                                   # Anthropic Messages
        msg, blocks = {}, {}
        for o in objs:
            t = o.get("type")
            if t == "message_start":
                msg = dict(o.get("message") or {})
            elif t == "content_block_start":
                blocks[o.get("index", 0)] = dict(o.get("content_block") or {})
            elif t == "content_block_delta":
                b, d = blocks.setdefault(o.get("index", 0), {}), o.get("delta") or {}
                dt = d.get("type")
                if dt == "text_delta":
                    b["text"] = b.get("text", "") + d.get("text", "")
                elif dt == "thinking_delta":
                    b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
                elif dt == "signature_delta":
                    b["signature"] = b.get("signature", "") + d.get("signature", "")
                elif dt == "input_json_delta":
                    b["_json"] = b.get("_json", "") + d.get("partial_json", "")
                elif dt == "citations_delta":
                    b.setdefault("citations", []).append(d.get("citation"))
                else:
                    b.setdefault("deltas", []).append(d)
            elif t == "message_delta":
                msg.update(dict(o.get("delta") or {}))
                if o.get("usage"):
                    msg["usage"] = {**(msg.get("usage") or {}), **o["usage"]}
            elif t == "error":
                msg["error"] = o.get("error")
        for b in blocks.values():
            if "_json" in b:
                j = b.pop("_json")
                try:
                    b["input"] = json.loads(j) if j else {}
                except ValueError:
                    b["input_text"] = j
        msg["content"] = [blocks[i] for i in sorted(blocks)]
        return {"wire": "anthropic", "message": msg}
    final = next((o.get("response") for o in reversed(objs)
                  if o.get("type") in ("response.completed", "response.done", "response.incomplete", "response.failed")
                  and isinstance(o.get("response"), dict)), None)
    if final is not None or any(str(t or "").startswith("response.") for t in types):   # Responses API
        items = [o.get("item") for o in objs if o.get("type") == "response.output_item.done" and o.get("item")]
        if final is not None:
            if not final.get("output") and items:
                final = {**final, "output": items}
            return {"wire": "responses", "response": final}
        return {"wire": "responses", "response": None, "output_items": items,
                "errors": [o for o in objs if o.get("type") == "error" or o.get("error")]}
    if any(str(o.get("object", "")).startswith("chat.completion") for o in objs):   # Chat Completions
        choices, usage, rid, model = {}, None, None, None
        for o in objs:
            rid, model = o.get("id", rid), o.get("model", model)
            usage = o.get("usage") or usage
            for ch in o.get("choices") or []:
                c = choices.setdefault(ch.get("index", 0), {"role": "assistant", "content": "", "tool_calls": {}})
                d = ch.get("delta") or ch.get("message") or {}
                for f in ("content", "reasoning_content", "reasoning", "refusal"):
                    if isinstance(d.get(f), str):
                        c[f] = c.get(f, "") + d[f]
                if d.get("reasoning_details"):
                    c.setdefault("reasoning_details", []).extend(d["reasoning_details"])
                for tc in d.get("tool_calls") or []:
                    t = c["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                       "function": {"name": "", "arguments": ""}})
                    t["id"] = tc.get("id") or t["id"]
                    for f in ("name", "arguments"):
                        t["function"][f] += (tc.get("function") or {}).get(f) or ""
                if ch.get("finish_reason"):
                    c["finish_reason"] = ch["finish_reason"]
        for c in choices.values():
            c["tool_calls"] = [c["tool_calls"][i] for i in sorted(c["tool_calls"])]
        return {"wire": "chat", "id": rid, "model": model, "usage": usage,
                "choices": [choices[i] for i in sorted(choices)]}
    if any("candidates" in o or isinstance(o.get("response"), dict) for o in objs):   # Gemini / Code Assist
        parts, usage, finish, rid = [], None, None, None
        for o in objs:
            g = o["response"] if isinstance(o.get("response"), dict) and "candidates" not in o else o
            rid = g.get("responseId", rid)
            usage = g.get("usageMetadata") or usage
            for cand in g.get("candidates") or []:
                finish = cand.get("finishReason") or finish
                for p in (cand.get("content") or {}).get("parts") or []:
                    last = parts[-1] if parts else None
                    if (last is not None and "text" in p and "text" in last and set(p) <= {"text", "thought"}
                            and set(last) <= {"text", "thought"} and bool(p.get("thought")) == bool(last.get("thought"))):
                        last["text"] += p["text"]
                    else:
                        parts.append(dict(p))
        return {"wire": "gemini", "responseId": rid, "parts": parts, "finishReason": finish, "usageMetadata": usage}
    return {"wire": "unknown", "events": len(objs)}


class RawLog:
    """THINK_RAW_FILE's writer: one JSON line per call, a zstd frame (zstd module) or a gzip member each."""

    def __init__(self, path: str):
        self.lock = threading.Lock()
        self.zstd = None
        try:                                                    # Python 3.14
            from compression import zstd as _z                  # type: ignore
            self.zstd = lambda b: _z.compress(b, level=3)
        except ImportError:
            try:
                import zstandard as _zs                         # type: ignore
                self.zstd = _zs.ZstdCompressor(level=3).compress
            except ImportError:
                self.zstd = None
        if self.zstd is None and path.endswith(".zst"):
            path = path[:-4] + ".gz"
        elif self.zstd is not None and path.endswith(".gz"):
            path = path[:-3] + ".zst"
        self.path = path
        self.calls = 0

    def write(self, line: bytes) -> None:
        if self.zstd is not None:
            data = self.zstd(line + b"\n")
        else:
            import gzip
            data = gzip.compress(line + b"\n", compresslevel=1)
        with self.lock:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "ab") as f:
                f.write(data)
            self.calls += 1


RAW = RawLog(os.environ["THINK_RAW_FILE"].strip()) if os.environ.get("THINK_RAW_FILE", "").strip() else None


def log_raw(rec: dict, req_headers, body, sent, resp: dict | None) -> None:
    """One call's raw record (THINK_RAW_FILE); never raises: a raw-log failure never affects the call."""
    if RAW is None:
        return
    try:
        head = {"format": RAW_FORMAT, "seq": rec.get("seq"), "epoch": rec.get("epoch"), "t0": rec.get("t0"),
                "t1": rec.get("t1"), "method": rec.get("method"), "path": rec.get("path"),
                "query": rec.get("_query"), "route": rec.get("route"), "model": rec.get("model"),
                "status": rec.get("status")}
        for k in ("blocked", "error", "model_alias", "completed"):
            if rec.get(k) is not None:
                head[k] = rec[k]
        parts = [json.dumps(head, default=str)[:-1].encode(), b', "request": {"headers": ',
                 json.dumps(raw_headers(req_headers)).encode(), b', "body": ', _raw_json(body)]
        if sent is not None and sent != body:
            parts += [b', "body_upstream": ', _raw_json(sent)]
        parts.append(b"}")
        if resp is not None:
            raw = bytes(resp.get("raw") or b"")
            parts += [b', "response": {"headers": ', json.dumps(raw_headers(resp.get("headers") or [])).encode(),
                      b', "content_type": ', json.dumps(resp.get("content_type") or "").encode(),
                      b', "streamed": ', b"true" if resp.get("streamed") else b"false",
                      b', "raw": ', _raw_text(raw),
                      b', "assembled": ', json.dumps(assemble(raw, bool(resp.get("streamed"))), default=str).encode(),
                      b"}"]
        parts.append(b"}")
        RAW.write(b"".join(parts))
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"think_proxy: raw log failed: {exc!r}\n")


def _allowed_client(addr: str) -> bool:
    """Multi-seat duels: THINK_CLIENT_HOST names the only compose service allowed to use this proxy, so one seat
    cannot think on (or hide its thinking behind) the other seat's meter. Unset: anyone (single-player tasks)."""
    host = os.environ.get("THINK_CLIENT_HOST")
    if not host:
        return True
    try:
        import socket
        return addr in {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except OSError:
        return False


class Excerpt:
    """What the model emitted in one response, from its stream or JSON body: tool calls and text, truncated."""
    def __init__(self):
        self.parts: list[str] = []
        self.n = 0

    def add(self, s) -> None:
        if not s or self.n >= EXCERPT_MAX:
            return
        s = str(s)[: EXCERPT_MAX - self.n]
        self.parts.append(s); self.n += len(s)

    def feed_event(self, ev: dict) -> None:
        t = ev.get("type", "")
        if t == "content_block_start":                                   # Anthropic
            cb = ev.get("content_block") or {}
            if cb.get("type") in ("tool_use", "server_tool_use"):
                self.add(f"[tool {cb.get('name')}] ")
        elif t == "content_block_delta":
            d = ev.get("delta") or {}
            self.add(d.get("partial_json") or d.get("text"))
        elif t == "response.output_item.done":                            # OpenAI Responses
            it = ev.get("item") or {}
            if it.get("type") in ("function_call", "custom_tool_call"):
                self.add(f"[tool {it.get('name')}] {it.get('arguments') or it.get('input') or ''} ")
            elif it.get("type") == "local_shell_call":
                self.add(f"[shell] {json.dumps(it.get('action'))} ")
        elif t == "response.output_text.delta":
            self.add(ev.get("delta"))

    def feed_body(self, obj: dict) -> None:
        for cb in obj.get("content") or []:                              # Anthropic, non-streamed
            if cb.get("type") == "tool_use":
                self.add(f"[tool {cb.get('name')}] {json.dumps(cb.get('input'))} ")
            elif cb.get("type") == "text":
                self.add(cb.get("text"))
        for it in obj.get("output") or []:                               # Responses, non-streamed
            self.feed_event({"type": "response.output_item.done", "item": it})

    def text(self) -> str:
        return "".join(self.parts)


def account(usage: dict) -> None:
    """Add one response's usage (Responses API or Chat Completions shape)."""
    if not isinstance(usage, dict):
        return 0
    inp = input_tokens(usage)
    out = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)
    det_in = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    det_out = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    cached = int(det_in.get("cached_tokens", usage.get("cached_tokens", 0)) or 0)   # Moonshot: top-level cached_tokens
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:   # Anthropic shape
        cached = int(usage.get("cache_read_input_tokens", 0) or 0)
    with LOCK:
        USAGE["responses_with_usage"] += 1
        USAGE["input_tokens"] += inp
        USAGE["cached_input_tokens"] += cached
        USAGE["output_tokens"] += out
        USAGE["reasoning_tokens"] += int(det_out.get("reasoning_tokens", 0) or 0)
        USAGE["updated_at"] = time.time()
        publish()
    return out


class AnthropicStream:
    """Collects one Messages stream's usage: input from message_start, final output from message_delta."""
    def __init__(self):
        self.usage: dict = {}

    def feed(self, line: bytes, excerpt: "Excerpt | None" = None) -> None:
        if not line.startswith(b"data:"):
            return
        try:
            ev = json.loads(line[5:].strip() or b"{}")
        except ValueError:
            return
        if excerpt is not None:
            excerpt.feed_event(ev)
        if ev.get("type") == "message_start":
            self.usage.update((ev.get("message") or {}).get("usage") or {})
        elif ev.get("type") == "message_delta" and ev.get("usage"):
            self.usage.update(ev["usage"])


def is_anthropic(path: str, headers) -> bool:
    """Codex (OpenRouter) only uses /v1/responses (and /v1/models); Claude Code uses /v1/messages*, /api/*
    and always sends anthropic-version."""
    if path.startswith("/v1/responses") or path.startswith("/v1/chat"):
        return False
    return bool(headers.get("anthropic-version")) or path.startswith(("/v1/messages", "/v1/complete", "/api/"))


def usage_from_sse_line(line: bytes) -> dict | None:
    if not line.startswith(b"data:"):
        return None
    data = line[5:].strip()
    if not data or data == b"[DONE]":
        return None
    try:
        ev = json.loads(data)
    except ValueError:
        return None
    if ev.get("type") in ("response.completed", "response.done", "response.incomplete"):
        return (ev.get("response") or {}).get("usage")
    if "usage" in ev and ev.get("object", "").startswith("chat.completion"):
        return ev.get("usage")
    return None


def repair(body: bytes, path: str) -> bytes:
    if "/responses" not in path:
        return body
    try:
        payload = json.loads(body)
    except ValueError:
        return body
    items = payload.get("input")
    if isinstance(items, list) and items and isinstance(items[-1], dict) and (
            items[-1].get("role") == "assistant" or items[-1].get("type") in MODEL_ITEM_TYPES):
        items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": CONTINUE_TEXT}]})
        return json.dumps(payload).encode()
    return body


def _pipe(a, b) -> None:
    """Relay bytes both ways until either side closes (a CONNECT tunnel)."""
    import select
    socks = [a, b]
    try:
        while True:
            r, _, x = select.select(socks, [], socks, 600)
            if x or not r:
                return
            for s_ in r:
                data = s_.recv(65536)
                if not data:
                    return
                (b if s_ is a else a).sendall(data)
    finally:
        b.close()


def cloudcode_quota(path: str, status: int, body: bytes, rec: dict) -> None:
    """A subscription seat's plan usage, as its harness reads it (Code Assist retrieveUserQuota: per-model buckets with
    the remaining fraction and the reset time), into the call record and USAGE["cloudcode_quota"]; an upstream error
    (e.g. 429 RESOURCE_EXHAUSTED when the plan's window is used up) into rec["upstream_error"]. No credential is in
    either."""
    try:
        obj = json.loads(body) if body else None
    except ValueError:
        obj = None
    if status >= 400:
        err = obj.get("error") if isinstance(obj, dict) else None
        rec["upstream_error"] = (json.dumps(err) if err else body[:500].decode(errors="replace"))[:500]
    elif path.split("?")[0].endswith((":retrieveUserQuota", ":retrieveUserQuotaSummary")) and isinstance(obj, dict):
        key = "cloudcode_quota" if path.split("?")[0].endswith(":retrieveUserQuota") else "cloudcode_quota_summary"
        rec[key] = obj
        with LOCK:
            USAGE[key] = {"at": round(time.time(), 3), **obj}
            publish()
    elif path.split("?")[0].endswith(":loadCodeAssist") and isinstance(obj, dict):
        # the plan tier only (ids and names; no project or account fields)
        tier = {k: {f: obj[k].get(f) for f in ("id", "name") if isinstance(obj[k], dict)}
                for k in ("currentTier", "paidTier") if isinstance(obj.get(k), dict)}
        if tier:
            rec["cloudcode_tier"] = tier
            with LOCK:
                USAGE["cloudcode_tier"] = tier
                publish()


def open_tunnel(host: str, port: int, timeout: float = 30) -> socket.socket:
    """A TCP connection to host:port for a CONNECT tunnel: through this proxy's own HTTPS proxy when it has one
    (HTTPS_PROXY: e.g. the world's allow-listed egress proxy under apptainer, where the world has no other way out),
    else direct. Raises OSError when the upstream proxy refuses."""
    proxy = urllib.request.getproxies().get("https")
    if not proxy or urllib.request.proxy_bypass(host):
        return socket.create_connection((host, port), timeout=timeout)
    u = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
    up = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
    try:
        up.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = up.recv(1)
            if not chunk or len(head) > 8192:
                raise OSError("upstream proxy closed during CONNECT")
            head += chunk
        line = head.split(b"\r\n", 1)[0]
        status = line.split()
        if len(status) < 2 or status[1] != b"200":
            raise OSError(f"upstream proxy refused CONNECT: {line[:80]!r}")
    except BaseException:
        up.close()
        raise
    return up


# ---------------------------------------------------------------------------------------------- context guard
# A seat whose conversation reaches its model's hard context window gets an API error on every later turn, and its
# match may then be lost for a reason that is not the model's play. The harnesses of the ~1M-window models compact
# their conversations by themselves well before that (players.toml, "context"); the guard is the backstop for when
# they do not: a route with `max_context_tokens` (CTX_GUARD_1M = 950,000 on the moonshot, kimi_code, deepseek,
# gemini, cloudcode, selfhost_glm and selfhost_deepseek routes; route option `max_context=<n>` overrides, 0 = off)
# answers a model request whose input would pass that many tokens with the vendor's own "context too long" error, in
# the dialect its harness recognizes and handles by compacting and retrying (`context_error`, CTX_ERROR below). It never
# truncates or edits a conversation itself: the harness decides what to keep. The refusal is recorded as a call record
# with `blocked` = "context_guard ..." and `context_guard` = {tokens, limit, basis, items} (model_call false, as every
# refusal of the gateway: an agent-side refusal for the judge's model-access rule, never a provider failure), and
# counted in the usage file (`context_guard_trips`, `context_guard_last`). Every model call record of a guarded route
# also carries `context_tokens_est`, and the usage file the largest estimate so far (`context_tokens_max`).
#
# The estimate (no tokenizer: standard library only). A request's text size is its body in bytes less its inline
# media (base64 images, documents), and each media part counts CTX_MEDIA_TOKENS:
#   * usage + tail (the normal case): the same conversation (same system part and first item, cache_control marks
#     ignored) was answered before; its reported input tokens (cached and uncached) are the base, and only what
#     was added since (the new tail: the previous answer, tool results, the next user turn) is estimated, at the seat's
#     own tokens-per-byte ratio. Error: that ratio's error on the tail only (a turn's tail is typically < 50k tokens,
#     so a few thousand tokens), plus about 1k per new image.
#   * bytes (a new conversation, one that shrank after a compaction, or the first request of a resumed session):
#     the whole text at the seat's ratio. The ratio is calibrated from the seat's own answered requests of >= 20 KB
#     (the median of the last 15 reported-tokens / text-bytes readings); before the first one it is 0.30 tokens per
#     byte, which overestimates English, code and JSON (about 0.25-0.29) by 5-20 %, and is within about 10 % for UTF-8
#     CJK text; media at 1,500 tokens each (a large screenshot on Anthropic-style vision, several Gemini tiles).
CTX_LIMIT = int(ROUTE_OPTS.get("max_context") or 0) if "max_context" in ROUTE_OPTS else int(
    (VENDOR or {}).get("max_context_tokens") or 0)
CTX_DIALECT = ROUTE_OPTS.get("context_error") or (VENDOR or {}).get("context_error", "")
CTX_MEDIA_TOKENS = 1500
CTX_RATIO_DEFAULT = 0.30
CTX_RATIO_MIN_BYTES = 20_000
CTX_RATIOS: list = []                                   # the latest tokens-per-text-byte readings
CTX_ANCHORS: dict = {}                                  # conversation key -> (items, text bytes, media, input tokens)
CTX_ANCHORS_MAX = 64
CTX_B64 = re.compile(r"[A-Za-z0-9+/=_-]{64}")


def input_tokens(usage) -> int:
    """A response's input tokens, cached ones included (Responses, Chat Completions, Anthropic, Gemini as metered)."""
    if not isinstance(usage, dict):
        return 0
    inp = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:   # Anthropic shape
        inp += int(usage.get("cache_read_input_tokens", 0) or 0) + int(usage.get("cache_creation_input_tokens", 0) or 0)
    return inp


def ctx_items(payload: dict, wire: str) -> tuple[list, object]:
    """(the conversation's items, its system part) of a model request."""
    if wire == "cloudcode":
        payload = payload.get("request") if isinstance(payload.get("request"), dict) else {}
    if wire in ("gemini", "cloudcode"):
        return (list(payload.get("contents") or []),
                payload.get("systemInstruction") or payload.get("system_instruction"))
    for items, system in (("messages", "system"), ("input", "instructions")):
        if isinstance(payload.get(items), list):
            return payload[items], payload.get(system)
    return [], payload.get("system") or payload.get("instructions")


def ctx_media(obj) -> tuple[int, int]:
    """(inline media parts, their characters): base64 `data` fields (Anthropic image / document sources, Gemini
    inlineData) and data: URLs (OpenAI-style image_url, input_image)."""
    n = size = 0
    stack = [obj]
    while stack:
        o = stack.pop()
        for k, v in (o.items() if isinstance(o, dict) else enumerate(o)):
            if isinstance(v, (dict, list)):
                stack.append(v)
            elif isinstance(v, str) and len(v) > 256 and (
                    v.startswith("data:") or (k in ("data", "bytes", "file_data") and CTX_B64.match(v))):
                n += 1
                size += len(v)
    return n, size


def _no_cache_marks(x):
    if isinstance(x, dict):
        return {k: _no_cache_marks(v) for k, v in x.items() if k != "cache_control"}
    if isinstance(x, list):
        return [_no_cache_marks(v) for v in x]
    return x


def ctx_measure(payload: dict, wire: str, body_len: int) -> dict:
    """What the estimate needs of one request: its conversation key, item count, text bytes and media parts."""
    import hashlib
    items, system = ctx_items(payload, wire)
    media, media_chars = ctx_media(payload)
    first = []                                          # the leading system items and the first item after them
    for it in items:
        first.append(it)
        if not (isinstance(it, dict) and it.get("role") in ("system", "developer")):
            break
    head = json.dumps([_no_cache_marks(system), _no_cache_marks(first)], sort_keys=True, default=str)
    return {"key": hashlib.sha1(head.encode()).hexdigest()[:16], "items": len(items),
            "text": max(0, body_len - media_chars), "media": media}


def ctx_ratio() -> float:
    with LOCK:
        r = sorted(CTX_RATIOS)
    return r[len(r) // 2] if r else CTX_RATIO_DEFAULT


def ctx_estimate(m: dict) -> tuple[int, str]:
    """(estimated input tokens, basis "usage+tail" | "bytes") of a measured request (ctx_measure)."""
    r = ctx_ratio()
    with LOCK:
        a = CTX_ANCHORS.get(m["key"])
    if a and m["items"] >= a[0] and m["text"] >= a[1]:
        return int(a[3] + r * (m["text"] - a[1]) + CTX_MEDIA_TOKENS * max(0, m["media"] - a[2])), "usage+tail"
    return int(r * m["text"] + CTX_MEDIA_TOKENS * m["media"]), "bytes"


def ctx_learn(m: dict, usage) -> None:
    """An answered request's reported input tokens: the base of its conversation's next estimate, and (a request of at
    least CTX_RATIO_MIN_BYTES) a reading of the seat's tokens per text byte."""
    tokens = input_tokens(usage)
    if tokens <= 0:
        return
    with LOCK:
        CTX_ANCHORS.pop(m["key"], None)
        CTX_ANCHORS[m["key"]] = (m["items"], m["text"], m["media"], tokens)
        while len(CTX_ANCHORS) > CTX_ANCHORS_MAX:
            CTX_ANCHORS.pop(next(iter(CTX_ANCHORS)))
        if m["text"] >= CTX_RATIO_MIN_BYTES:
            r = (tokens - CTX_MEDIA_TOKENS * m["media"]) / m["text"]
            if 0.05 <= r <= 1.5:
                CTX_RATIOS.append(r)
                del CTX_RATIOS[:-15]


def ctx_error(dialect: str, tokens: int, limit: int) -> dict:
    """The vendor-style "context too long" answer (HTTP 400) each harness recognizes and handles by compacting:
      anthropic  Claude Code (selfhost_glm): Anthropic's own message, from which it also reads how many tokens to drop
                 ("prompt is too long: N tokens > M maximum", reactive compaction)
      dsh        DeepSeek Harness: the same, with "maximum context length" (its overflow classifier,
                 @deepseek-ai/dsh-llm isContextWindowExceededError, does not know Anthropic's wording)
      chat       Kimi Code CLI (OpenAI-compatible Moonshot API): Moonshot's wording plus "maximum context length"
                 (CONTEXT_OVERFLOW_MESSAGE_PATTERNS -> APIContextOverflowError -> recoverFromContextOverflow)
      gemini     Antigravity CLI (Gemini API and Code Assist API): Gemini's INVALID_ARGUMENT token-count message"""
    if dialect in ("anthropic", "dsh"):
        msg = f"prompt is too long: {tokens} tokens > {limit} maximum"
        if dialect == "dsh":
            msg += f" (this model's maximum context length is {limit} tokens)"
        return {"type": "error", "error": {"type": "invalid_request_error", "message": msg}}
    if dialect == "gemini":
        return {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message":
                          f"The input token count ({tokens}) exceeds the maximum number of tokens allowed ({limit})."}}
    return {"error": {"type": "invalid_request_error", "code": "context_length_exceeded", "message":
                      f"Invalid request: Your request exceeded model token limit: {limit} (requested: {tokens}); "
                      f"this model's maximum context length is {limit} tokens"}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("think_proxy: %s\n" % (fmt % args))

    def _json(self, code: int, obj: dict) -> None:
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if not _allowed_client(self.client_address[0]):
            self.send_error(403, "not your seat's proxy"); return
        if self.path.rstrip("/") == "/think/usage":
            with LOCK:
                return self._json(200, dict(USAGE))
        return self._forward(None)

    def do_CONNECT(self):
        """A CONNECT tunnel, only to the auth hosts of a subscription route (TUNNEL_HOSTS: the harness's own OAuth
        refresh); every other target is refused and logged as blocked. The tunnel's bytes are not model calls."""
        target = self.path.strip().lower()
        rec = {"t0": round(time.time(), 3), "client": self.client_address[0], "method": "CONNECT", "path": target,
               "model_call": False}
        if not _allowed_client(self.client_address[0]) or target not in TUNNEL_HOSTS:
            rec.update(status=403, blocked="CONNECT target not allowed for this seat", t1=round(time.time(), 3))
            with LOCK:
                USAGE["blocked_requests"] = USAGE.get("blocked_requests", 0) + 1
                publish()
            log_call(rec)
            self.send_response(403); self.send_header("Content-Length", "0"); self.end_headers()
            return
        host, _, port = target.partition(":")
        try:
            up = open_tunnel(host, int(port or 443))
        except OSError as exc:
            rec.update(status=502, error=type(exc).__name__)
            log_call(rec)
            self.send_response(502); self.send_header("Content-Length", "0"); self.end_headers()
            return
        self.send_response(200, "Connection established"); self.end_headers()
        rec["status"] = 200
        log_call(rec)
        self.close_connection = True
        _pipe(self.connection, up)

    def do_POST(self):
        if not _allowed_client(self.client_address[0]):
            self.send_error(403, "not your seat's proxy"); return
        return self._forward(self._body())

    def _body(self) -> bytes:
        """The request body: Content-Length, or chunked transfer coding (Antigravity CLI 1.4.12 streams its
        streamGenerateContent requests chunked: read as Content-Length 0, the request went upstream empty and came
        back 400 INVALID_ARGUMENT; GEMSUB 11-05). A gzip Content-Encoding is decoded so the screen sees JSON."""
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            parts = []
            while True:
                size = int(self.rfile.readline().split(b";", 1)[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):   # trailers
                        pass
                    break
                parts.append(self.rfile.read(size))
                self.rfile.readline()                                         # the chunk's CRLF
            body = b"".join(parts)
        else:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
        if body and (self.headers.get("Content-Encoding") or "").lower() == "gzip":
            body = gzip.decompress(body)
            del self.headers["Content-Encoding"]
        return body

    def _forward(self, body: bytes | None) -> None:
        pre = {}
        received = body                                        # the raw log keeps what the harness sent
        self.raw_resp = None
        code, why, body = screen(self.command, self.path, body, pre)
        if not code and VENDOR is not None and not VENDOR_UPSTREAM:
            code, why = 500, f"route {ROUTE}: no upstream"
        if not code and CHATGPT_ONLY and not self.path.startswith("/backend-api/"):
            code, why = 403, "route chatgpt: only the ChatGPT backend (/backend-api/*) is forwarded for this seat"
        if code:                                               # refused before any credential is touched
            rec = {"t0": round(time.time(), 3), "client": self.client_address[0], "method": self.command,
                   "path": self.path.split("?")[0][:200], "user_agent": self.headers.get("User-Agent", ""),
                   "model_call": False, "status": code, "blocked": why, "t1": round(time.time(), 3)}
            with LOCK:
                USAGE["blocked_requests"] = USAGE.get("blocked_requests", 0) + 1
                rec["epoch"] = USAGE["epoch"]
                publish()
            log_call(rec)
            reply = {"error": {"type": "think_proxy_refused", "message": f"think_proxy: {why}"}}
            if RAW is not None:
                log_raw({**rec, "_query": raw_query(self.path)}, self.headers.items(), received, None,
                        {"headers": [], "content_type": "application/json", "raw": json.dumps(reply).encode()})
            return self._json(code, reply)
        self.ctx = pre.pop("_ctx", None)
        if self.ctx is not None:                               # the context guard (before any credential is touched)
            est, basis = ctx_estimate(self.ctx)
            pre["context_tokens_est"] = est
            with LOCK:
                USAGE["context_tokens_max"] = max(USAGE.get("context_tokens_max", 0), est)
            if est > CTX_LIMIT:
                return self._context_refusal(received, est, basis)
        self.upath = self.path
        if VENDOR is not None and pre.get("model_alias") and VENDOR["wire"] == "gemini":   # the pinned model's URL
            self.upath = self.path.replace(f"/models/{pre['model_alias']}:", f"/models/{side_pin(pre['model_alias'])}:", 1)
        chatgpt = VENDOR is None and self.path.startswith("/backend-api/")   # Codex logged in with a ChatGPT subscription
        anthropic = (VENDOR["wire"] == "anthropic") if VENDOR is not None else (not chatgpt and is_anthropic(self.path, self.headers))
        azure = AZURE and VENDOR is None and not chatgpt and not anthropic
        name = VENDOR["key"] if VENDOR is not None else (
            "CODEX_ACCESS_TOKEN" if chatgpt else ("CLAUDE_CODE_OAUTH_TOKEN" if anthropic else
                                                  (AZURE_KEY_VAR if azure else "OPENROUTER_API_KEY")))
        key = os.environ.get(name, "") if name else ""
        if SEAT_AUTH:
            key = "seat"                                      # the seat's own login is forwarded (auth=seat)
        if VENDOR is not None:
            pass                                               # sent as screened (no OpenRouter repair, no Azure names)
        elif body and azure:
            body = azure_model(body)
        elif body and chatgpt and CHATGPT_MODEL:               # after the model lock admitted the agent's name
            body = chatgpt_pin(body, pre)
        elif body and not anthropic and not chatgpt:
            body = repair(body, self.path)
        model_call = is_model_call(self.command, self.path)
        rec = {"t0": round(time.time(), 3), "client": self.client_address[0], "method": self.command,
               "path": self.path.split("?")[0], "route": ROUTE if VENDOR is not None else ("chatgpt" if chatgpt else ("anthropic" if anthropic else (AZURE_ROUTE if azure else "openrouter"))),
               "user_agent": self.headers.get("User-Agent", ""), "model_call": model_call,
               "session": {h: self.headers.get(h) for h in SESSION_HEADERS if self.headers.get(h)}, **pre}
        try:
            rec["model"] = (json.loads(body) or {}).get("model") if body else None
        except (ValueError, AttributeError):
            rec["model"] = None
        rec["model"] = rec["model"] or path_model(self.upath)
        with LOCK:
            USAGE["requests"] += 1
            rec["seq"] = USAGE["requests"]
            rec["epoch"] = USAGE["epoch"]
            if model_call:
                USAGE["in_flight"] += 1
            publish()  # publish in-flight and request count before the carrying response can trigger a tool
        try:
            if not key or (azure and not AZURE_BASE):
                rec["status"] = 500
                rec["error"] = "missing_upstream_credentials"
                return self._json(500, {"error": {"message": f"think_proxy: {name} (and {AZURE_ENDPOINT_VAR}) not set in the sidecar"}})
            self._forward_upstream(body, chatgpt, anthropic, key, rec, azure)
        except Exception as exc:
            rec["error"] = type(exc).__name__
            rec["completed"] = False
            self.close_connection = True
        finally:
            with LOCK:
                if model_call:
                    USAGE["in_flight"] -= 1
                    if rec.get("status") == 200 and rec.get("completed"):
                        USAGE["model_calls_completed"] += 1
                        USAGE["last_completed_at"] = time.time()
                        USAGE["last_response_seq"] = rec["seq"]
                        if rec.get("has_act"):
                            USAGE["act_calls_completed"] += 1
                            USAGE["last_act_call_at"] = time.time()
                            USAGE["last_act_response_seq"] = rec["seq"]
                            USAGE["last_act_started_at"] = rec["t0"]
                    else:
                        USAGE["failed_model_calls"] += 1
                    publish()
            rec["t1"] = round(time.time(), 6)
            rec["epoch"] = USAGE["epoch"]
            log_call(rec)
            if RAW is not None:
                log_raw({**rec, "_query": raw_query(self.path)}, self.headers.items(), received, body,
                        getattr(self, "raw_resp", None))

    def _context_refusal(self, received, est: int, basis: str) -> None:
        """A request past the route's context limit: the vendor-style "context too long" answer (ctx_error), recorded
        as a refusal with its estimate; nothing is forwarded."""
        now = round(time.time(), 3)
        guard = {"tokens": est, "limit": CTX_LIMIT, "basis": basis, "items": self.ctx["items"],
                 "media": self.ctx["media"]}
        rec = {"t0": now, "client": self.client_address[0], "method": self.command,
               "path": self.path.split("?")[0][:200], "user_agent": self.headers.get("User-Agent", ""),
               "route": ROUTE, "model_call": False, "status": 400,
               "blocked": f"context_guard: about {est} input tokens > {CTX_LIMIT}", "context_guard": guard,
               "context_tokens_est": est, "t1": now}
        with LOCK:
            USAGE["context_guard_trips"] = USAGE.get("context_guard_trips", 0) + 1
            USAGE["context_guard_last"] = {"at": now, **guard}
            rec["epoch"] = USAGE["epoch"]
            publish()
        log_call(rec)
        reply = ctx_error(CTX_DIALECT, est, CTX_LIMIT)
        if RAW is not None:
            log_raw({**rec, "_query": raw_query(self.path)}, self.headers.items(), received, None,
                    {"headers": [], "content_type": "application/json", "raw": json.dumps(reply).encode()})
        return self._json(400, reply)

    def _forward_upstream(self, body, chatgpt: bool, anthropic: bool, key: str, rec: dict, azure: bool = False) -> None:
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        if azure:                                              # Azure AI Foundry: api-key header, no bearer
            headers["api-key"] = key
        elif SEAT_AUTH:                                        # the seat's own credential, unchanged
            for h in ("Authorization", "x-api-key", "x-goog-api-key"):
                if self.headers.get(h):
                    headers[h] = self.headers.get(h)
        elif VENDOR is not None and VENDOR["auth"] != "bearer":  # DeepSeek: x-api-key; Gemini: x-goog-api-key
            headers[VENDOR["auth"]] = key
        else:
            headers["Authorization"] = f"Bearer {key}"      # the agent's placeholder credential is dropped above
        headers["Accept-Encoding"] = "identity"
        if anthropic and VENDOR is None:                       # subscription (OAuth) auth needs its beta flag
            betas = [b.strip() for b in headers.pop("anthropic-beta", headers.pop("Anthropic-Beta", "")).split(",") if b.strip()]
            if "oauth-2025-04-20" not in betas:
                betas.append("oauth-2025-04-20")
            headers["anthropic-beta"] = ",".join(betas)
        if chatgpt:                                            # the subscription's account, not the agent's placeholder
            headers["chatgpt-account-id"] = os.environ.get("CODEX_ACCOUNT_ID", "")
        base = VENDOR_UPSTREAM if VENDOR is not None else (
            CHATGPT_UPSTREAM if chatgpt else (ANTHROPIC_UPSTREAM if anthropic else UPSTREAM))
        url = base.rstrip("/") + getattr(self, "upath", self.path)                    # /v1/responses -> OpenRouter, /v1/messages -> Anthropic
        if azure:                                              # /v1/responses -> <resource>/openai/v1/responses
            url = AZURE_BASE + "/openai" + (self.path if self.path.startswith("/v1") else "/v1" + self.path)
        req = urllib.request.Request(url, data=body, method=self.command, headers=headers)
        resp = None
        if azure and AZURE_POOL and self.command == "POST" and body:
            try:
                resp = self._azure_failover(url, body, headers, rec)
            except Exception as exc:  # noqa: BLE001
                rec["status"] = 502; rec["error"] = repr(exc)[:200]
                return self._json(502, {"error": {"message": f"think_proxy upstream failure: {exc!r}"}})
        try:
            for attempt in (range(len(RATE_LIMIT_WAITS_S) + 1) if resp is None else ()):
                try:
                    resp = OPENER.open(req, timeout=UPSTREAM_TIMEOUT_S); break
                except urllib.error.HTTPError as err:
                    resp = err
                    if err.code != 429 or attempt >= len(RATE_LIMIT_WAITS_S):
                        break
                    with LOCK:
                        USAGE["rate_limit_retries"] += 1
                        publish()
                    rec.setdefault("retries", []).append({"status": 429, "at": time.time(),
                                                           "wait_s": RATE_LIMIT_WAITS_S[attempt]})
                    err.close()
                    time.sleep(RATE_LIMIT_WAITS_S[attempt])
        except Exception as exc:  # noqa: BLE001
            rec["status"] = 502; rec["error"] = repr(exc)[:200]
            return self._json(502, {"error": {"message": f"think_proxy upstream failure: {exc!r}"}})
        rec["status"] = resp.status
        if chatgpt:                                            # subscription usage (x-codex-primary-used-percent, ...)
            limits = {k.lower(): v for k, v in resp.headers.items() if k.lower().startswith("x-codex-")}
            if limits:
                rec["codex_limits"] = limits
                with LOCK:
                    USAGE["codex_limits"] = limits
                    publish()
        self.send_response(resp.status)
        ctype = resp.headers.get("Content-Type", "")
        for k, v in resp.headers.items():
            if k.lower() not in HOP_BY_HOP:
                self.send_header(k, v)
        self.send_header("Connection", "close"); self.end_headers()
        audit = ResponseAudit(self.path, anthropic, gemini=VENDOR is not None and VENDOR["wire"] in ("gemini", "cloudcode"))
        streamed = "event-stream" in ctype
        whole = bytearray()
        raw = None
        if RAW is not None:                                    # the raw log: the whole response as relayed
            raw = bytearray()
            self.raw_resp = {"headers": list(resp.headers.items()), "content_type": ctype, "raw": raw,
                             "streamed": streamed}
        errhead = bytearray()
        read = getattr(resp, "read1", resp.read)
        rec["completed"] = False
        try:
            while True:
                chunk = read(4096)  # never wait for a full 4 KB while SSE bytes are already available
                if not chunk:
                    break
                rec.setdefault("upstream_first_byte_at", time.time())
                if raw is not None:
                    raw.extend(chunk)
                if resp.status >= 400 and len(errhead) < 4096:       # an error body, streamed or not (cloudcode_quota)
                    errhead.extend(chunk[:4096 - len(errhead)])
                self.wfile.write(chunk); self.wfile.flush()
                rec.setdefault("downstream_first_byte_at", time.time())
                if streamed:
                    audit.feed(chunk)
                else:
                    whole.extend(chunk)
                    if whole.lstrip().startswith((b"event:", b"data:")):
                        streamed = True
                        audit.feed(bytes(whole))
                        whole.clear()
                if audit.terminal:
                    rec["upstream_terminal_at"] = time.time()
                    break
            if streamed:
                audit.finish()
                if raw is not None:
                    self.raw_resp["streamed"] = True
            else:
                try:
                    audit.body(json.loads(whole))
                except (ValueError, TypeError):
                    audit.failed = True
            rec["completed"] = bool(resp.status == 200 and audit.success and not audit.failed)
            if VENDOR is not None and VENDOR["wire"] == "cloudcode" and (not streamed or resp.status >= 400):
                cloudcode_quota(self.path, resp.status, bytes(errhead if resp.status >= 400 else whole), rec)
        finally:
            resp.close()
            rec["output_tokens"] = account(audit.usage) if audit.usage else 0
            if getattr(self, "ctx", None) is not None and resp.status == 200 and audit.usage:
                ctx_learn(self.ctx, audit.usage)                 # the next estimate's base (context guard)
            rec["excerpt"] = audit.excerpt.text()
            rec["response_id"] = audit.response_id
            rec["tool_calls"] = audit.tools
            rec["has_act"] = bool(rec.get("completed") and audit.has_act())
            rec["stream_error"] = audit.failed or not audit.success
            self.close_connection = True


    def _azure_failover(self, url, body, headers, rec):
        '''Send to the current deployment; on a transient failure before any byte was relayed (HTTP 408/429/5xx, a
        timeout or dropped connection, an in-stream rate-limit / server failure or an empty stream), try the next one.
        The last deployment's answer, or its exception, goes to the agent as it is.'''
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return None
        if data.get("model") not in AZURE_POOL:
            if not AZURE_PINNED:
                return None                                # not a pooled model: the ordinary path
            rec["model_alias"] = data.get("model")         # pinned route: served by the pool's deployment
        n = len(AZURE_POOL)
        resp = None
        for rnd in range(len(AZURE_POOL_WAITS_S) + 1):
            again = rnd < len(AZURE_POOL_WAITS_S)          # another round follows if this whole round fails
            start = AZURE_CURRENT[0]
            ok = False
            for i in range(n):
                idx = (start + i) % n
                data["model"] = AZURE_POOL[idx]
                payload = json.dumps(data).encode()
                h = dict(headers); h["Content-Length"] = str(len(payload))
                req = urllib.request.Request(url, data=payload, method="POST", headers=h)
                last = i == n - 1 and not again            # the answer that goes to the agent, whatever it is
                try:
                    resp = OPENER.open(req, timeout=UPSTREAM_TIMEOUT_S)
                except urllib.error.HTTPError as err:
                    resp = err
                    if err.code in AZURE_FAILOVER_STATUS and not last:
                        err.close()
                        self._azure_switch(rec, idx, f"HTTP {err.code}")
                        continue
                    ok = True
                    break
                except Exception as exc:  # noqa: BLE001
                    fault = upstream_fault(exc)
                    if fault is None or last:
                        raise
                    self._azure_switch(rec, idx, fault)
                    continue
                if data.get("stream") and not last:
                    try:
                        head, failed = azure_peek(resp)    # nothing has been relayed to the agent yet
                    except Exception as exc:  # noqa: BLE001
                        failed = upstream_fault(exc)
                        if failed is None:
                            resp.close()
                            raise
                    if failed:
                        resp.close()
                        self._azure_switch(rec, idx, failed)
                        continue
                    resp = PrefixedResponse(resp, head)
                ok = True
                break
            if ok or not again:
                break
            wait = AZURE_POOL_WAITS_S[rnd]                 # every deployment failed: wait, then the pool again
            rec.setdefault("azure_pool_waits", []).append({"round": rnd + 1, "wait_s": wait, "at": time.time()})
            with LOCK:
                USAGE["azure_pool_waits"] = USAGE.get("azure_pool_waits", 0) + 1
                publish()
            AZURE_CURRENT[0] = start
            time.sleep(wait)
        AZURE_CURRENT[0] = AZURE_POOL.index(data["model"])
        rec["azure_deployment"] = data["model"]
        return resp

    def _azure_switch(self, rec, idx, reason):
        rec.setdefault("azure_failovers", []).append({"from": AZURE_POOL[idx], "reason": reason, "at": time.time()})
        with LOCK:
            USAGE["azure_failovers"] = USAGE.get("azure_failovers", 0) + 1
            publish()


class ResponseAudit:
    """Parse SSE boundaries independently of network chunks; count only a successful terminal event."""
    def __init__(self, path, anthropic=False, gemini=False):
        self.path, self.anthropic, self.gemini = path, anthropic, gemini
        self.buf = b""
        self.data = []
        self.success = self.failed = self.terminal = False
        self.usage = {}
        self.response_id = None
        self.excerpt = Excerpt()
        self.tools = []
        self.chat_choices = {}
        self.chat_tools = {}
        self.anthropic_tools = {}
        self.anthropic_stop = None

    def has_act(self):
        # Intent is read only from emitted tool arguments, never ordinary assistant text.
        # This is an operational gate, not authentication of which harness made the request.
        return self.success and not self.failed and any(
            ACT_RE.search(json.dumps(tool.get("arguments") or tool.get("input") or tool.get("action")
                                     or (tool.get("function") or {}).get("arguments") or "",
                                     ensure_ascii=False)) for tool in self.tools)

    def gemini_chunk(self, obj):
        """One Gemini GenerateContentResponse (a stream chunk or the whole body): text, function calls, usage, finish.
        The Code Assist API wraps it: {"response": {...}, "traceId": ...}."""
        if isinstance(obj.get("response"), dict) and "candidates" not in obj:
            obj = obj["response"]
        for cand in obj.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                if part.get("thought"):
                    continue
                if part.get("functionCall"):
                    fc = part["functionCall"]
                    self.tools.append({"type": "function", "function": {"name": fc.get("name", ""),
                                                                        "arguments": json.dumps(fc.get("args") or {})}})
                    self.excerpt.add(f"[tool {fc.get('name')}] {json.dumps(fc.get('args'))} ")
                elif part.get("text"):
                    self.excerpt.add(part["text"])
            reason = cand.get("finishReason")
            if reason:
                self.success = reason == "STOP"
                self.failed |= reason != "STOP"
        um = obj.get("usageMetadata")
        if isinstance(um, dict):                             # cumulative per response: the last one counts
            thoughts = int(um.get("thoughtsTokenCount", 0) or 0)
            self.usage = {"input_tokens": int(um.get("promptTokenCount", 0) or 0),
                          "output_tokens": int(um.get("candidatesTokenCount", 0) or 0) + thoughts,
                          "input_tokens_details": {"cached_tokens": int(um.get("cachedContentTokenCount", 0) or 0)},
                          "output_tokens_details": {"reasoning_tokens": thoughts}}
        self.response_id = obj.get("responseId", self.response_id)
        if obj.get("error"):
            self.failed = True

    def body(self, obj):
        if self.gemini and isinstance(obj, (dict, list)):    # generateContent, or a JSON array of chunks
            for o in (obj if isinstance(obj, list) else [obj]):
                if isinstance(o, dict):
                    self.gemini_chunk(o)
            self.terminal = True
            return
        if not isinstance(obj, dict):
            self.failed = True
            return
        self.response_id = obj.get("id", self.response_id)
        self.usage.update(obj.get("usage") or {})
        self.excerpt.feed_body(obj)
        if "output" in obj:
            self.tools = [it for it in obj["output"] if it.get("type") in ("function_call", "custom_tool_call", "local_shell_call")]
        self.tools += [it for it in obj.get("content", []) if it.get("type") == "tool_use"]
        self.tools += [it for ch in obj.get("choices", []) for it in (ch.get("message") or {}).get("tool_calls", [])]
        self.tools += [{"function": ch["message"]["function_call"]} for ch in obj.get("choices", [])
                       if (ch.get("message") or {}).get("function_call")]
        if self.anthropic:
            self.success = obj.get("stop_reason") in ("end_turn", "tool_use", "stop_sequence") and obj.get("type") == "message"
        elif "/chat/completions" in self.path:
            self.success = bool(obj.get("choices")) and all(c.get("finish_reason") in ("stop", "tool_calls", "function_call") for c in obj["choices"])
        else:
            self.success = obj.get("status") == "completed"
        self.failed |= bool(obj.get("error"))
        self.terminal = True

    def event(self, data):
        if data == b"[DONE]":
            self.terminal = True
            self.success |= ("/chat/completions" in self.path and bool(self.chat_choices)
                             and all(self.chat_choices.values()))
            self.tools += list(self.chat_tools.values())
            return
        try:
            ev = json.loads(data)
        except ValueError:
            self.failed = True
            return
        if not isinstance(ev, dict):
            self.failed = True
            return
        if self.gemini:                                      # Gemini SSE: the stream ends when the upstream closes
            self.gemini_chunk(ev)
            return
        t = ev.get("type", "")
        self.excerpt.feed_event(ev)
        if t == "message_start":
            message = ev.get("message") or {}
            self.response_id = message.get("id")
            self.usage.update(message.get("usage") or {})
        elif t == "message_delta":
            self.usage.update(ev.get("usage") or {})
            self.anthropic_stop = (ev.get("delta") or {}).get("stop_reason", self.anthropic_stop)
        elif t == "content_block_start":
            cb = ev.get("content_block") or {}
            if cb.get("type") == "tool_use":
                self.anthropic_tools[ev.get("index", 0)] = dict(cb)
        elif t == "content_block_delta":
            tool = self.anthropic_tools.get(ev.get("index", 0))
            delta = ev.get("delta") or {}
            if tool is not None and delta.get("type") == "input_json_delta":
                tool["_json"] = tool.get("_json", "") + delta.get("partial_json", "")
        elif t == "message_stop":
            self.terminal = True
            self.success = self.anthropic_stop in ("end_turn", "tool_use", "stop_sequence")
            for tool in self.anthropic_tools.values():
                if "_json" in tool:
                    try:
                        tool["input"] = json.loads(tool.pop("_json"))
                    except ValueError:
                        self.failed = True
                self.tools.append(tool)
        elif t in ("response.completed", "response.done"):
            response = ev.get("response") or {}
            self.body(response)
        elif t in ("error", "response.failed", "response.incomplete") or ev.get("error"):
            self.failed = self.terminal = True
            self.usage.update((ev.get("response") or {}).get("usage") or {})
        elif t == "response.output_item.done":
            it = ev.get("item") or {}
            if it.get("type") in ("function_call", "custom_tool_call", "local_shell_call"):
                self.tools.append(it)
        if ev.get("object", "").startswith("chat.completion"):
            self.response_id = ev.get("id", self.response_id)
            self.usage.update(ev.get("usage") or {})
            for choice in ev.get("choices", []):
                ci = choice.get("index", 0)
                self.chat_choices.setdefault(ci, False)
                reason = choice.get("finish_reason")
                if reason is not None:
                    self.chat_choices[ci] = reason in ("stop", "tool_calls", "function_call")
                    self.failed |= not self.chat_choices[ci]
                delta = choice.get("delta") or {}
                self.excerpt.add(delta.get("content"))
                calls = delta.get("tool_calls") or []
                if delta.get("function_call"):
                    calls = calls + [{"index": 0, "function": delta["function_call"]}]
                for fragment in calls:
                    tool = self.chat_tools.setdefault((ci, fragment.get("index", 0)),
                                                       {"type": "function", "function": {"name": "", "arguments": ""}})
                    if fragment.get("id"):
                        tool["id"] = fragment["id"]
                    for field in ("name", "arguments"):
                        tool["function"][field] += (fragment.get("function") or {}).get(field, "")
                    self.excerpt.add(json.dumps(fragment))

    def feed(self, chunk):
        self.buf += chunk
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            self.line(line.rstrip(b"\r"))

    def line(self, line):
        if not line:
            if self.data:
                self.event(b"\n".join(self.data))
                self.data = []
        elif line.startswith(b"data:"):
            self.data.append(line[5:].lstrip(b" "))

    def finish(self):
        if self.buf:
            self.line(self.buf.rstrip(b"\r"))
            self.buf = b""
        self.line(b"")



def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18090
    if VENDOR is not None and not VENDOR_UPSTREAM:           # a self-hosted route nobody configured: never start
        sys.stderr.write(f"think_proxy: route {ROUTE} has no upstream: set ${SELFHOST_ENV} (ROUTE=URL,...) or "
                         f"THINK_{ROUTE.upper()}_UPSTREAM\n")
        return 2
    publish()
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    srv.daemon_threads = True
    sys.stderr.write(f"think_proxy: listening on :{port} -> {UPSTREAM}; usage -> {USAGE_FILE}\n")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
