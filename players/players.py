#!/usr/bin/env python3
"""The players list (players/players.toml): load it and check it. Standard library only (python >= 3.11; the run
scripts' subcommands also work on python 3.10, with a reader of the TOML subset players.toml and adapters.toml use).

    python3 players/players.py check              # exit 1 on any problem
    python3 players/players.py list               # id, model, harness, version
    python3 players/players.py think-model ID     # the seat's model lock THINK_MODEL_<seat> (empty for built-ins)
    python3 players/players.py chatgpt-model ID   # the ChatGPT-backend model a subscription seat is pinned to
                                                  # (THINK_CHATGPT_MODEL_<seat>; empty: no pin)
    python3 players/players.py seat-args ID SEAT  # Harbor's --seat / --seat-kwarg arguments of the player on SEAT (its
                                                  # agent class, model and agent_kwargs, disallowed_tools included):
                                                  # the one source of every run script's seat arguments (fw-v1)
    python3 players/players.py adapter ID [--shells]   # the player's harness adapter (players/adapters.toml; empty for
                                                  # a built-in player); --shells: its shell_markers comma-joined, the
                                                  # runner's RO_AGENT_SHELLS_<seat> (core/client.py reads it in the seat)
    python3 players/players.py entry ID           # the AgentEntry as JSON with its entry_sha256 (MatchRun)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10 (the run scripts' hosts): load_simple() reads what they need
    tomllib = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HARNESSES = ("claude-code", "codex", "kimi-code", "grok-build", "deepseek-harness", "antigravity", "muse-code",
             "zcode", "minish", "testseat", "builtin")   # minish: the minimal shell agent (a test
# harness); testseat: the re-wake's platform test seat (players/harnesses/stub_wake.py, no model)
ADAPTERS = HERE / "adapters.toml"      # per harness: shell_markers, adapters (core 0.3.0; the core names no harness)
# The tools a seat must never have (resources and metering: no web search, no web fetch, and nothing that wakes
# a headless session later or from outside: a session that ends is a seat that ends), per harness, and how its adapter
# takes the list (agent_kwargs). validate() checks every player against it, so every run script's seats carry the ban.
REQUIRED_DISABLED = {"claude-code": ("WebSearch", "WebFetch", "ScheduleWakeup", "CronCreate", "CronDelete", "CronList",
                                     "RemoteTrigger"),
                     "codex": ("web_search",),
                     # the native harnesses (HARNESS7): their adapters turn the web tools off by themselves; these
                     # are the tools that would wake the session later or call the vendor's own services
                     "kimi-code": ("WebSearch", "FetchURL", "CronCreate", "CronDelete", "CronList"),
                     "grok-build": ("web_search", "web_fetch", "image_gen", "image_edit", "image_to_video",
                                    "reference_to_video", "send_feedback", "scheduler_create", "scheduler_delete",
                                    "scheduler_list"),
                     "deepseek-harness": ("web_search", "web_fetch"),
                     "antigravity": ("read_url", "execute_url", "search_web"),
                     "muse-code": ("web_search", "web_fetch"),
                     "zcode": ("WebSearch", "WebFetch", "CronCreate", "CronDelete", "CronList", "CronUpdate",
                               "CronPauseSelf", "OffPeakCreate", "OffPeakList", "ReplyToChannel")}
PLAYS = ("program",)                   # direct (no-code) play: branch archive/direct-play
REQUIRED = ("id", "model", "harness", "agent_import_path", "play", "config_version")
BUILTIN_PATHS = ("oracle", "nop")
# The credential variables a seat's metering proxy (metering/think_proxy.py) reads for each route of model calls (the
# framework's seat route: players.toml `route`, else the provider's API): one of them empty and the proxy answers every
# model call with 500 "<VAR> ... not set in the sidecar". The framework's pre-start check requires each of them
# (framework/backends/model_seats.py required_credentials); a player's other account_env names are optional
# (CLAUDE_CODE_OAUTH_TOKEN_2: the second subscription the legacy run scripts select; *_DEPLOYMENTS: the Azure pool).
GATEWAY_CREDENTIALS = {
    "anthropic": ("CLAUDE_CODE_OAUTH_TOKEN",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "azure": ("AZURE_AI_ENDPOINT", "AZURE_AI_API_KEY"),
    "azure_sol": ("AZURE_SOL_ENDPOINT", "AZURE_SOL_API_KEY"),
    "chatgpt": ("CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID"),
    # the native-harness vendor routes (think_proxy.py VENDOR_ROUTES; the user's own key, players/credentials.py)
    "moonshot": ("MOONSHOT_API_KEY",), "xai": ("XAI_API_KEY",), "deepseek": ("DEEPSEEK_API_KEY",),
    "meta": ("META_API_KEY",), "gemini": ("GEMINI_API_KEY",),
    # subscriptions whose login the seat holds (auth=seat): the proxy needs no key
    "cloudcode": (), "kimi_code": (),
    # the self-hosted models: one shared key, Bearer, each route to its own host:port
    "selfhost_glm": ("SELFHOST_API_KEY",), "selfhost_deepseek": ("SELFHOST_API_KEY",),
    "none": (),
}
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|sk-ant-|ghp_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{20,}|/home/|/data/|/Users/)")


def load(path: Path = HERE / "players.toml") -> list[dict]:
    if tomllib is None:
        return load_simple(path)
    return tomllib.loads(path.read_text())["player"]


def load_simple(path: Path = HERE / "players.toml") -> list[dict]:
    """Without tomllib (python 3.10, the run scripts' hosts): the [[player]] tables, read with simple_toml (a CI test
    keeps this equal to tomllib's reading of players.toml)."""
    return simple_toml(path.read_text()).get("player", [])


_STR = r'"((?:[^"\\]|\\.)*)"'
_KEY = re.compile(r'^([A-Za-z0-9_-]+|"[^"]*")\s*=\s*(.*)$')


def _strings(text: str) -> list[str]:
    return [json.loads(f'"{x}"') for x in re.findall(_STR, text)]


def _value(raw: str):
    """A value of the TOML subset: a basic string, a list of strings (one line or several), an inline table of string,
    integer or boolean values (stub-wake's wake_max_wakes = 4), a boolean or an integer."""
    raw = raw.strip()
    if raw.startswith('"'):
        return _strings(raw)[0]
    if raw.startswith("["):
        return _strings(raw)
    if raw.startswith("{"):
        out = {}
        for k, v, other in re.findall(r'([A-Za-z0-9_]+)\s*=\s*(?:' + _STR + r'|(-?[0-9]+|true|false)\b)', raw):
            out[k] = json.loads(f'"{v}"') if not other else (other == "true" if other in ("true", "false") else int(other))
        return out
    if raw in ("true", "false"):
        return raw == "true"
    return int(raw)


def simple_toml(text: str) -> dict:
    """The TOML subset of players.toml and adapters.toml, for python 3.10: [table] and [[array]] headers (one level),
    key = value with values as _value reads them (a list may span lines), # comments outside strings."""
    out: dict = {}
    cur = out
    pending, buf = None, ""
    for line in text.splitlines():
        code = _strip_comment(line)
        if pending is not None:
            buf += " " + code.strip()
            if "]" in code:
                cur[pending] = _value(buf)
                pending = None
            continue
        st = code.strip()
        if not st:
            continue
        if st.startswith("[["):
            name = st.strip("[] ")
            out.setdefault(name, []).append({})
            cur = out[name][-1]
        elif st.startswith("["):
            cur = out.setdefault(st.strip("[] ").strip('"'), {})
        elif (m := _KEY.match(st)):
            key, val = m.group(1).strip('"'), m.group(2).strip()
            if val.startswith("[") and "]" not in val:
                pending, buf = key, val
            else:
                cur[key] = _value(val)
    return out


def _strip_comment(line: str) -> str:
    """The line without its # comment (a # inside a string stays)."""
    inside, out = False, []
    for i, c in enumerate(line):
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            inside = not inside
        if c == "#" and not inside:
            break
        out.append(c)
    return "".join(out)


def adapters(path: Path = ADAPTERS) -> dict:
    """players/adapters.toml: {harness: {"shell_markers": [...], "adapters": [...]}}."""
    text = path.read_text()
    return tomllib.loads(text) if tomllib is not None else simple_toml(text)


def adapter_of(p: dict) -> str:
    """A player's harness adapter (its adapters.toml table): the harness; "" for a built-in player (no harness)."""
    return "" if p.get("harness") == "builtin" else str(p.get("harness", ""))


def shell_markers(harness: str | None = None, path: Path = ADAPTERS) -> list[str]:
    """The process-name prefixes of a harness's own shell (adapters.toml shell_markers); harness None: the union over
    every adapter (the tools that recognise any harness's processes: offline_eval, snapshot_watch, pkg1_audit)."""
    ad = adapters(path)
    if harness is None:
        return sorted({m for v in ad.values() for m in v.get("shell_markers", [])})
    if harness not in ad:
        raise KeyError(f"no adapter {harness!r} in {path.name}")
    return list(ad[harness].get("shell_markers", []))


def seat_args(p: dict, seat: str) -> list[str]:
    """Harbor's --seat / --seat-kwarg arguments of player p on `seat`: `--seat SEAT=<agent_import_path>@<model>` and
    one `--seat-kwarg SEAT:k=v` per agent_kwargs entry (in players.toml order), or `--seat SEAT=oracle|nop` for a
    built-in player. No value may hold whitespace (the run scripts split the words)."""
    if p.get("harness") == "builtin":
        out = ["--seat", f"{seat}={p['agent_import_path']}"]
    else:
        out = ["--seat", f"{seat}={p['agent_import_path']}@{p['model']}"]
        for k, v in (p.get("agent_kwargs") or {}).items():
            out += ["--seat-kwarg", f"{seat}:{k}={v}"]
        if p.get("vendor"):                      # whose account: the user's own file (players/credentials.py)
            for k, v in vendor_kwargs(p).items():
                out += ["--seat-kwarg", f"{seat}:{k}={v}"]
    bad = [x for x in out if re.search(r"\s", x)]
    if bad:
        raise ValueError(f"{p.get('id')}: seat arguments with whitespace: {bad}")
    return out


def vendor_plan(p: dict):
    """The user's auth plan for a native-harness player (players/credentials.py; names and paths only)."""
    try:
        from players import credentials
    except ImportError:                          # run as a script from players/
        import credentials
    return credentials.plan(p["vendor"])


def vendor_kwargs(p: dict) -> dict:
    try:
        from players import credentials
    except ImportError:
        import credentials
    return credentials.seat_kwargs(vendor_plan(p))


def vendor_route(p: dict) -> str:
    """THINK_OPENAI_ROUTE_<seat> of a native-harness player: the user's route with the player's effort cap and the
    harness's auxiliary models (players.toml `effort`, `side_models`)."""
    try:
        from players import credentials
    except ImportError:
        import credentials
    return credentials.route_spec(vendor_plan(p), p.get("effort"), p.get("side_models"))


def entry(p: dict) -> dict:
    """The AgentEntry of a player as a MatchRun records it: id, model, harness, harness_version, config_version,
    adapter, and entry_sha256 = sha256 of the players.toml entry as canonical JSON (sorted keys)."""
    canon = json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {"id": p.get("id"), "model": p.get("model") or None, "harness": p.get("harness"),
            "harness_version": p.get("harness_version"), "config_version": p.get("config_version"),
            "adapter": adapter_of(p) or None, "entry_sha256": hashlib.sha256(canon.encode()).hexdigest()}


def bare_model(name) -> str:
    """As the metering proxy compares models: 'openrouter/openai/gpt-x:online' -> 'gpt-x'."""
    return str(name or "").rsplit("/", 1)[-1].split(":", 1)[0].strip().lower()


def think_model(p: dict) -> str:
    """The model lock of a seat this player plays (THINK_MODEL_<seat>, players/metering/think_proxy.py): the model the
    harness names on the wire (provider prefixes dropped), plus the Azure deployment when its name differs (the pinned
    route serves that deployment either way). Empty for a built-in player (no model). User decision 2026-10-08 (P21, point 2):
    every run script sets it for every model seat; the proxy's first-model lock is only the safety net."""
    if p.get("harness") in ("builtin", "testseat"):  # no model (testseat: the re-wake test seat, players/harnesses/stub_wake.py)
        return ""
    if not p.get("model") or p.get("model") == "*":
        raise ValueError(f"{p.get('id')}: no fixed model to lock (model {p.get('model')!r})")
    names = [bare_model(p["model"])] + ([bare_model(p["deployment"])] if p.get("deployment") else [])
    return ",".join(dict.fromkeys(n for n in names if n))


def chatgpt_model(p: dict) -> str:
    """The model a ChatGPT subscription player's seat is pinned to (THINK_CHATGPT_MODEL_<seat>, think_proxy): its
    `deployment` (bare) for route "chatgpt"; empty otherwise (no pin)."""
    return bare_model(p.get("deployment")) if p.get("route") == "chatgpt" and p.get("deployment") else ""


def module_file(import_path: str) -> Path | None:
    mod = import_path.split(":", 1)[0]
    if not mod.startswith("players."):
        return None
    p = ROOT.joinpath(*mod.split("."))
    return p.with_suffix(".py") if p.with_suffix(".py").is_file() else (p / "__init__.py" if p.is_dir() else None)


def validate(players: list[dict] | None = None, text: str | None = None) -> list[str]:
    players = load() if players is None else players
    text = (HERE / "players.toml").read_text() if text is None else text
    errs, seen = [], set()
    for i, p in enumerate(players):
        who = p.get("id", f"#{i}")
        errs += [f"{who}: missing field {f}" for f in REQUIRED if f not in p]
        if who in seen:
            errs.append(f"{who}: duplicate id")
        seen.add(who)
        if p.get("harness") not in HARNESSES:
            errs.append(f"{who}: harness must be one of {HARNESSES}")
        if not set(p.get("play", [])) <= set(PLAYS) or not p.get("play"):
            errs.append(f"{who}: play must be a non-empty subset of {PLAYS}")
        ip = p.get("agent_import_path", "")
        if p.get("harness") == "builtin":
            if ip not in BUILTIN_PATHS:
                errs.append(f"{who}: a built-in player's agent_import_path is one of {BUILTIN_PATHS}")
        else:
            if ":" not in ip or module_file(ip) is None:
                errs.append(f"{who}: agent_import_path {ip!r} is not module:Class under players/")
            elif f"class {ip.split(':')[1]}" not in module_file(ip).read_text():
                errs.append(f"{who}: {ip!r}: no class {ip.split(':')[1]} in {module_file(ip).relative_to(ROOT)}")
            if not p.get("harness_version"):
                errs.append(f"{who}: harness_version is required (pinned) for a model player")
        if p.get("harness") != "builtin" and p.get("model") not in (None, "", "*") \
                and not think_model(p):                # the run scripts lock every model seat to it
            errs.append(f"{who}: empty model lock (THINK_MODEL)")
        for name in p.get("account_env", []):
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
                errs.append(f"{who}: account_env holds variable names only, got {name!r}")
        need = REQUIRED_DISABLED.get(p.get("harness"), ())
        missing = [x for x in need if x not in (p.get("disabled_tools") or [])]
        if missing:
            errs.append(f"{who}: disabled_tools lacks {missing} (every {p.get('harness')} seat disables them)")
        kw = p.get("agent_kwargs") or {}
        if p.get("harness") == "claude-code":    # the adapter's disallowed_tools = disabled_tools (the seat's ban)
            got = [x for x in str(kw.get("disallowed_tools", "")).split(",") if x]
            if sorted(got) != sorted(p.get("disabled_tools") or []):
                errs.append(f"{who}: agent_kwargs disallowed_tools {got} must equal disabled_tools "
                            f"{p.get('disabled_tools')} (the run scripts pass agent_kwargs: players.py seat-args)")
        if p.get("harness") == "codex" and "web_search" in (p.get("disabled_tools") or []) \
                and kw.get("web_search") != "disabled":
            errs.append(f"{who}: disabled_tools has web_search but agent_kwargs web_search is not \"disabled\"")
        if p.get("harness") != "builtin" and ADAPTERS.is_file() and p.get("harness") not in adapters():
            errs.append(f"{who}: harness {p.get('harness')!r} has no adapter in players/adapters.toml")
        try:
            seat_args(p, "A")
        except (KeyError, ValueError) as e:
            errs.append(f"{who}: seat arguments: {e}")
        if p.get("route") == "chatgpt" and p.get("account_scope") != "seat":
            errs.append(f"{who}: a ChatGPT subscription player (route chatgpt) needs account_scope = \"seat\"")
        if p.get("persistent_start") not in (None, "resume_session", "new_session_with_memory"):
            errs.append(f"{who}: persistent_start (the resume policy) is resume_session or new_session_with_memory")
        if p.get("account_scope", "task") not in ("task", "seat"):
            errs.append(f"{who}: account_scope must be \"seat\" (or absent), got {p.get('account_scope')!r}")
    seat_only = {v for p in players if p.get("account_scope") == "seat" for v in p.get("account_env", [])}
    for p in players:                        # a seat-scoped variable is never also passed to every proxy
        shared = seat_only & set(p.get("account_env", [])) if p.get("account_scope", "task") != "seat" else set()
        if shared:
            errs.append(f"{p.get('id')}: account_env {sorted(shared)} is seat-scoped by another player "
                        "(account_scope = \"seat\")")
    if SECRET.search(text):
        errs.append("players.toml contains something that looks like a secret or a host path")
    return errs


def main(argv: list[str]) -> int:
    if argv[:1] == ["list"]:
        for p in load():
            print(f"{p['id']:12} {p['model']:36} {p['harness']:12} {p.get('harness_version', '-')}")
        return 0
    if argv[:1] == ["think-model"] and len(argv) == 2:
        found = [p for p in load() if p.get("id") == argv[1]]
        if not found:
            print(f"think-model: no player {argv[1]!r} in players.toml", file=sys.stderr)
            return 1
        try:
            print(think_model(found[0]))
        except ValueError as e:
            print(f"think-model: {e}", file=sys.stderr)
            return 1
        return 0
    if argv[:1] == ["chatgpt-model"] and len(argv) == 2:
        found = [p for p in load() if p.get("id") == argv[1]]
        if not found:
            print(f"chatgpt-model: no player {argv[1]!r} in players.toml", file=sys.stderr)
            return 1
        print(chatgpt_model(found[0]))
        return 0
    if argv[:1] == ["seat-args"] and len(argv) == 3:
        found = [p for p in load() if p.get("id") == argv[1]]
        if not found or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", argv[2]):
            print(f"seat-args: no player {argv[1]!r} in players.toml (or a bad seat {argv[2]!r})", file=sys.stderr)
            return 1
        print(" ".join(seat_args(found[0], argv[2])))
        return 0
    if argv[:1] == ["adapter"] and len(argv) in (2, 3) and argv[2:] in ([], ["--shells"]):
        found = [p for p in load() if p.get("id") == argv[1]]
        if not found:
            print(f"adapter: no player {argv[1]!r} in players.toml", file=sys.stderr)
            return 1
        name = adapter_of(found[0])
        if argv[2:] == ["--shells"]:
            try:
                print(",".join(shell_markers(name)) if name else "")
            except (OSError, KeyError) as e:
                print(f"adapter: {e}", file=sys.stderr)
                return 1
        else:
            print(name)
        return 0
    if argv[:1] == ["entry"] and len(argv) == 2:
        found = [p for p in load() if p.get("id") == argv[1]]
        if not found:
            print(f"entry: no player {argv[1]!r} in players.toml", file=sys.stderr)
            return 1
        print(json.dumps(entry(found[0]), sort_keys=True))
        return 0
    if argv[:1] == ["check"]:
        if tomllib is None:
            print("players check needs python >= 3.11 (tomllib)", file=sys.stderr)
            return 2
        errs = validate()
        for e in errs:
            print("FAIL [players]", e)
        print(f"players: {len(load())} player(s), {len(errs)} problem(s)")
        return 1 if errs else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
