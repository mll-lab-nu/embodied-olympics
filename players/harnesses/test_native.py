"""Tests of the native-harness adapters (HARNESS7) and the per-user credential plan, with a FAKE environment (no
container, no install, no model API): each adapter gives its CLI the seat's proxy and a placeholder only, turns the web
tools off, asks for its player's effort, resumes on its own session; a subscription in the seat copies only the
user's login files (owner-only) and points the CLI at the proxy; players/credentials.py reads names and paths only.

    <python with harbor> players/harnesses/test_native.py      (e.g. Harbor's uv tool python)
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from players import credentials  # noqa: E402
from players.harnesses import native_think  # noqa: E402

PROXY = "http://sim:18090"
SEAT_HOME = "/home/seat"          # the fake seat's $HOME (FakeEnv: what `printf %s "$HOME"` prints)
REAL_LOOKING = ("sk-", "xai-", "AIza", "ya29.", "eyJ")


class R:
    def __init__(self, stdout=""):
        self.stdout, self.stderr, self.return_code = stdout, "", 0


class FakeEnv:
    """Records what an adapter runs and uploads."""
    default_user = "seat"

    def __init__(self):
        self.cmds: list[tuple[str, dict]] = []
        self.uploads: list[tuple[str, str]] = []

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        self.cmds.append((command, dict(env or {})))
        if 'printf %s "$HOME' in command:
            return R(SEAT_HOME + ("/.kimi-code" if ".kimi-code" in command else ""))
        return R("")

    async def upload_file(self, src, dst):
        self.uploads.append((str(src), dst))

    async def upload_dir(self, src, dst):
        self.uploads.append((str(src), dst))

    def text(self) -> str:
        return "\n".join(c + " " + " ".join(f"{k}={v}" for k, v in e.items()) for c, e in self.cmds)


def make(cls, model, **kw):
    a = cls(logs_dir=Path(tempfile.mkdtemp()), model_name=model, think_proxy_url=f"{PROXY}/v1", **kw)
    a._guard_target = None                                   # no guard in a fake environment: the proxy itself
    return a


def run(agent, env, prompt="play the match"):
    asyncio.run(agent._run_harness(prompt, env, None))
    return env.text()


def no_secret(text: str):
    assert native_think.PLACEHOLDER in text or "CLOUD_CODE_URL" in text or "KIMI_CODE_BASE_URL" in text, text[:500]
    for s in REAL_LOOKING:
        assert s not in text.replace("rcb-think-proxy-placeholder", ""), (s, text[:400])


def test_kimi_api_key():
    from players.harnesses.kimi_think import KimiThink
    a = make(KimiThink, "moonshot/kimi-k3.1-pro", reasoning_effort="high", disallowed_tools="WebSearch,FetchURL")
    t = run(a, FakeEnv())
    no_secret(t)
    assert f"KIMI_MODEL_BASE_URL={PROXY}/v1" in t and "KIMI_MODEL_NAME=kimi-k3.1-pro" in t, t
    assert "KIMI_MODEL_THINKING_EFFORT=high" in t and '"WebSearch", "FetchURL", "CronCreate"' in t
    assert "--output-format stream-json" in t and "--continue" not in t
    a._resume = True
    assert "--continue" in run(a, FakeEnv())


def test_kimi_keeps_installed():
    """An apptainer seat (installed seat image, no network) keeps the Kimi Code it was installed with; only a seat
    without the pinned version runs Harbor's network install (nvm + npm)."""
    from players.harnesses.kimi_think import KimiThink

    class VersionEnv(FakeEnv):
        def __init__(self, version_out):
            super().__init__()
            self.version_out = version_out

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if "kimi --version" in command and "npm install" not in command:
                self.cmds.append((command, dict(env or {})))
                return R(self.version_out)
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    for out, net in (("2.4.1\n", False), ("kimi 2.4.1\n", False), ("v2.4.1", False), ("2.4.0\n", True),
                     ("2.4.10\n", True), ("", True)):
        a = make(KimiThink, "moonshot/kimi-31-pro-nuvora", version="2.4.1", reasoning_effort="high")
        env = VersionEnv(out)
        asyncio.run(a.install(env))
        t = env.text()
        assert ("raw.githubusercontent.com/nvm-sh" in t) == net, (out, t[:300])
        assert ("npm install --global" in t) == net and ("@moonshot-ai/kimi-code@2.4.1" in t) == net, (out, t[:300])


def test_kimi_release_row():
    """players.toml `kimi`: the Moonshot API model kimi-31-pro-nuvora at effort high on the route `moonshot`, its key
    at the proxy only (the seat gets the placeholder), the harness pinned."""
    from players import players as pl
    from players.harnesses.kimi_think import KimiThink
    row = next(p for p in pl.load() if p["id"] == "kimi")
    assert row["model"] == "moonshot/kimi-31-pro-nuvora" and row["harness_version"] == "2.4.1", row
    assert row["agent_kwargs"]["version"] == "2.4.1" and row["agent_kwargs"]["reasoning_effort"] == "high", row
    assert pl.think_model(row) == "kimi-31-pro-nuvora", pl.think_model(row)
    os.environ["EO_CREDENTIALS"] = "/nonexistent/credentials.toml"
    assert pl.vendor_route(row) == "moonshot;effort=high", pl.vendor_route(row)
    a = make(KimiThink, row["model"], **row["agent_kwargs"])
    t = run(a, FakeEnv())
    no_secret(t)
    assert "KIMI_MODEL_NAME=kimi-31-pro-nuvora" in t and "KIMI_MODEL_THINKING_EFFORT=high" in t, t
    assert "MOONSHOT_API_KEY" not in t


def test_grok_api_key():
    from players.harnesses.grok_think import GrokThink
    a = make(GrokThink, "xai/grok-4.7", reasoning_effort="medium")
    t = run(a, FakeEnv())
    no_secret(t)
    assert f'base_url = "{PROXY}/v1"' in t and 'model = "grok-4.7"' in t and 'reasoning_effort = "medium"' in t, t
    assert "--disable-web-search" in t and "--disallowed-tools image_gen" in t and "--model seat" in t
    assert f"GROK_XAI_API_BASE_URL={PROXY}/v1" in "\n".join(f"{k}={v}" for k, v in a._extra_env.items())
    a._resume = True
    assert "--continue" in run(a, FakeEnv())


def test_deepseek_harness():
    from players.harnesses.dsh_think import DshThink
    a = make(DshThink, "deepseek/deepseek-flash", reasoning_effort="high")
    t = run(a, FakeEnv())
    no_secret(t)
    assert f"DEEPSEEK_BASE_URL={PROXY}" in t and "DSH_TELEMETRY_DISABLED=1" in t
    assert "id: tool-web\n  disabled: true" in t and "reasoningEffort: high" in t
    assert "--profile headless --json" in t and "sid=; " in t
    a._resume = True
    assert "sid=$(cat $HOME/.dsh-seat-session" in run(a, FakeEnv())


def test_deepseek_harness_keeps_installed():
    """REH1106 11-05: an apptainer seat (installed seat image, no network) keeps the DSH it was installed with; only
    a seat without the pinned version runs the network install (nvm + npm)."""
    from players.harnesses.dsh_think import DshThink

    class VersionEnv(FakeEnv):
        def __init__(self, version_out):
            super().__init__()
            self.version_out = version_out

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if "dsh --version" in command and "npm install" not in command:
                self.cmds.append((command, dict(env or {})))
                return R(self.version_out)
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    for out, net in (("0.2.1-rc.5\n", False), ("dsh 0.2.1-rc.5\n", False), ("v0.2.1-rc.5", False),
                     ("0.2.1-rc.4\n", True), ("0.2.1-rc.55\n", True), ("", True)):
        a = make(DshThink, "selfhost/deepseek-v4.1-flash", version="0.2.1-rc.5", reasoning_effort="high")
        env = VersionEnv(out)
        asyncio.run(a.install(env))
        t = env.text()
        assert ("raw.githubusercontent.com/nvm-sh" in t) == net, (out, t[:300])
        assert ("npm install --global" in t) == net, (out, t[:300])


def test_zcode():
    """ZCode on the self-hosted GLM: the seat's proxy as an anthropic-messages provider with the placeholder key, the
    player's effort, the window that makes it compact at 700k, the banned tools off, and its own session on a resume."""
    import json as _json
    from players.harnesses.zcode_think import REQUIRED_OFF, ZCodeThink
    a = make(ZCodeThink, "selfhost/glm-5.3-flash", version="3.17.2", reasoning_effort="high",
             context_window="1048576", auto_compact_window="700000")
    env = FakeEnv()
    t = run(a, env)
    no_secret(t)
    cfg = next(c for c, _ in env.cmds if "provider_config.json" in c)
    body = _json.loads(cfg.split("printf %s '", 1)[1].split("' >", 1)[0])
    rule = body["config"]["providerConfigRules"]["providerRules"][0]["config"]
    assert rule["api"] == {"type": "anthropic-messages", "baseUrl": PROXY}, rule
    assert rule["access"]["apiKey"] == native_think.PLACEHOLDER and rule["personalModelIds"] == ["glm-5.3-flash"]
    sel = body["config"]["defaultModelSelection"]
    assert sel["modelId"] == "glm-5.3-flash" and sel["options"] == {"reasoningLevel": "high"}, sel
    win = body["config"]["modelConfigRules"]["providerModelRules"][0]["config"]["properties"]["contextWindow"]
    assert win == 734000 and win - 21000 - 13000 == 700000
    assert '"mcp": false' in t and '"plugins": {\n  "enabled": false' in t
    line = next(c for c, _ in env.cmds if "zcode --prompt" in c)
    assert "--mode yolo" in line and "--output-format=stream-json" in line and "sid=; " in line, line
    for name in REQUIRED_OFF + ("AskUserQuestion", "ExitPlanMode"):
        assert name in line.split("--disallowed-tools", 1)[1].split("--output-format", 1)[0], name
    assert "grep -o -m1 '\"sessionId\":\"sess_" in line, line      # the id kept before the run ends
    a._resume = True
    assert "sid=$(cat $HOME/.zcode-seat-session" in run(a, FakeEnv())
    try:                                                     # 1,040,000 + 34,000 > the server's window
        make(ZCodeThink, "selfhost/glm-5.3-flash", version="3.17.2", context_window="1048576",
             auto_compact_window="1040000")
        raise AssertionError("a compaction point beyond the window accepted")
    except ValueError:
        pass


def test_zcode_keeps_installed():
    """An installed seat image (no network) keeps its ZCode; a seat without the pinned app runs the network install:
    the official AppImage, its sha256 checked, Node 24 (nvm)."""
    from players.harnesses.zcode_think import APPIMAGE_SHA256, ZCodeThink

    class VersionEnv(FakeEnv):
        def __init__(self, out):
            super().__init__()
            self.out = out

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if "/.installed 2>/dev/null && zcode --version" in command:
                self.cmds.append((command, dict(env or {})))
                return R(self.out)
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    for out, net in (("3.17.2\n0.17.1\n", False), ("3.17.2\n", True), ("3.17.1\n0.17.0\n", True), ("", True)):
        a = make(ZCodeThink, "selfhost/glm-5.3-flash", version="3.17.2", reasoning_effort="high")
        env = VersionEnv(out)
        asyncio.run(a.install(env))
        t = env.text()
        assert ("--appimage-extract" in t) == net, (out, t[:300])
        if net:
            assert APPIMAGE_SHA256["3.17.2"] in t and "sha256sum -c" in t and "nvm install 24.14.0" in t
            assert "cdn-zcode.z.ai/zcode/electron/releases/3.17.2/linux-x64/ZCode-3.17.2-linux-x64.AppImage" in t
    try:
        asyncio.run(make(ZCodeThink, "selfhost/glm-5.3-flash", version="9.9.9").install(VersionEnv("")))
        raise AssertionError("an unpinned version installed")
    except ValueError:
        pass


def test_antigravity_api_key():
    from players.harnesses.antigravity_think import AntigravityThink
    a = make(AntigravityThink, "google/gemini-4-argon", reasoning_effort="medium")
    t = run(a, FakeEnv())
    no_secret(t)
    assert f"GOOGLE_GEMINI_BASE_URL={PROXY}" in t and '"modelProvider": "gemini"' in t
    assert "read_url(*)" in t and "execute_url(*)" in t and '"useG1Credits": false' in t
    assert "--model gemini-4-argon" in t and "--effort medium" in t and "--continue" not in t


def test_antigravity_harness_mark():
    """GEMNUDGE 11-05: agy's command line carries a harness mark of the re-wake (wake.py STOP: the budget stop of a
    woken session; wake_watch.py programs(): the wake prompt's "your programs running", which lists command lines
    holding /app/output, as agy's task text does), on a fresh run and on a resumed one (the wake)."""
    from players.harnesses import wake, wake_watch
    from players.harnesses.antigravity_think import AntigravityThink
    a = make(AntigravityThink, "google/gemini-4-argon", reasoning_effort="high")
    for resume in (False, True):
        a._resume = resume
        line = a._command("Write /app/output/controller.toml for the program you fielded last.")
        assert any(m in line for m in wake.HARNESS_MARKS), line
        assert any(m in line for m in wake_watch.HARNESS_MARKS), line
        assert "/app/output" in line and ("--continue" in line) == resume
    a._resume = False


def test_antigravity_subscription_in_seat():
    from players.harnesses.antigravity_think import AntigravityThink
    login = Path(tempfile.mkdtemp())
    tok = login / ".gemini/antigravity-cli/antigravity-oauth-token"
    tok.parent.mkdir(parents=True)
    tok.write_text("fake-login-for-test")
    a = make(AntigravityThink, "google/gemini-4-argon", reasoning_effort="medium", auth_mode="subscription",
             login_dir=str(login), login_files=".gemini/antigravity-cli/antigravity-oauth-token,.gemini/missing")
    env = FakeEnv()
    asyncio.run(a.install_login(env))
    assert env.uploads == [(str(tok), f"{SEAT_HOME}/.gemini/antigravity-cli/antigravity-oauth-token")], env.uploads
    assert any("chmod -R go-rwx" in c for c, _ in env.cmds)
    t = run(a, FakeEnv())
    assert f"CLOUD_CODE_URL={PROXY}" in t and f"HTTPS_PROXY={PROXY}" in t
    assert "GEMINI_API_KEY" not in t and "modelProvider" not in t and "fake-login-for-test" not in t


def test_muse():
    from players.harnesses.muse_think import MuseThink
    a = make(MuseThink, "meta/muse-wonder-1.0", reasoning_effort="medium", version="1.4.14-R7309.1")
    t = run(a, FakeEnv())
    no_secret(t)
    assert f"endpoint_transport.base_url='\"{PROXY}/v1\"'" in t and "--disable-web-tools" in t, t
    assert "--reasoning-effort medium" in t and "--model muse-wonder-1.0" in t and "telemetry.enabled=false" in t
    a._resume = True
    assert "sid=$(cat $HOME/.muse-seat-session" in run(a, FakeEnv())


def test_credentials_plan():
    os.environ["EO_CREDENTIALS"] = "/nonexistent/credentials.toml"
    p = credentials.plan("moonshot")                       # no user file: the vendor's API key, at the proxy
    assert (p.mode, p.route, p.env, p.at) == ("api_key", "moonshot", ["MOONSHOT_API_KEY"], "proxy")
    assert credentials.route_spec(p, "high") == "moonshot;effort=high"
    login = Path(tempfile.mkdtemp())
    cfg = {"google": {"mode": "subscription", "login_dir": str(login)}, "xai": {"mode": "subscription"}}
    try:
        credentials.plan("google", cfg)
        raise AssertionError("a login dir without the login must be refused")
    except ValueError as e:
        assert "log in first" in str(e)
    tok = login / ".gemini/antigravity-cli/antigravity-oauth-token"
    tok.parent.mkdir(parents=True)
    tok.write_text("x")
    g = credentials.plan("google", cfg)
    assert (g.route, g.at, g.env) == ("cloudcode", "seat", [])
    assert credentials.route_spec(g, "medium", ["gemini-3.1-flash-lite-preview"]) == \
        "cloudcode;effort=medium;side=gemini-3.1-flash-lite-preview;auth=seat"
    assert credentials.seat_kwargs(g)["auth_mode"] == "subscription"
    try:
        credentials.plan("xai", cfg)
        raise AssertionError("grok-build has no subscription mode yet")
    except ValueError as e:
        assert "no subscription mode" in str(e)
    assert credentials.plan("meta", {"meta": {"mode": "api_key", "env": "MY_MUSE_KEY"}}).env == ["MY_MUSE_KEY"]


def test_players_rows_bind_no_account():
    from players import players as pl
    rows = {p["id"]: p for p in pl.load() if p.get("vendor")}
    assert set(rows) == {"kimi", "grok", "deepseek", "gemini", "muse"}, set(rows)
    for p in rows.values():
        text = repr(p)
        assert "login_dir" not in text and "CODEX_ACCOUNT" not in text and "_2" not in "".join(p["account_env"])
        assert p["effort"] == "high", p
    os.environ["EO_CREDENTIALS"] = "/nonexistent/credentials.toml"
    args = pl.seat_args(rows["gemini"], "A")
    assert "A:auth_mode=api_key" in args and not any("login_dir" in x for x in args), args
    assert pl.vendor_route(rows["gemini"]) == ("gemini;effort=high;side=gemini-3.1-flash-lite-preview|gemini-3.5-flash-lite"
                                               "|gemini-3.8-flash|gemini-3.8-flash-tiered")
    assert pl.think_model(rows["deepseek"]) == "deepseek-flash"


def test_every_player_asks_for_high_effort():
    """reasoning effort high for every model player, never max; Claude Code takes it as --effort."""
    from players import players as pl
    for p in pl.load():
        if p.get("harness") in ("builtin", "testseat"):
            continue
        assert (p.get("agent_kwargs") or {}).get("reasoning_effort") == "high", p["id"]
        assert p.get("effort", "high") == "high", p["id"]
    from players.harnesses.claude_think import ClaudeThink
    opus = next(p for p in pl.load() if p["id"] == "opus")
    a = ClaudeThink(logs_dir=Path(tempfile.mkdtemp()), model_name=opus["model"], think_proxy_url=f"{PROXY}/v1",
                    **opus["agent_kwargs"])
    assert a.options.reasoning_effort == "high", a.options


def test_selfhost_context_and_compaction():
    """The self-hosted entrants (and GLM's Claude Code fallback row) know the real 1,048,576-token window and compact
    by 700k."""
    from players import players as pl
    from players.harnesses.claude_think import ClaudeThink
    from players.harnesses.dsh_think import overlay_yaml
    from players.harnesses.zcode_think import ZCodeThink
    rows = {p["id"]: p for p in pl.load()}
    z = rows["glm-flash-sh"]
    assert z["harness"] == "zcode" and z["route"] == "selfhost_glm", z
    zc = make(ZCodeThink, z["model"], **z["agent_kwargs"])
    assert zc._window == 734000 and zc._effort == "high", zc._window
    glm, ds = rows["glm-flash-sh-cc"], rows["deepseek-flash-sh"]
    assert glm["harness"] == "claude-code" and glm["route"] == "selfhost_glm", glm
    a = ClaudeThink(logs_dir=Path(tempfile.mkdtemp()), model_name=glm["model"], think_proxy_url=f"{PROXY}/v1",
                    **glm["agent_kwargs"])
    env = a._resolve_auth_env()
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "1048576" and env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "700000", env
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env and env["ANTHROPIC_AUTH_TOKEN"] == native_think.PLACEHOLDER, env
    kw = ds["agent_kwargs"]
    y = overlay_yaml("high", "deepseek-v4.1-flash", int(kw["context_window"]), int(kw["auto_compact_window"]))
    assert "defaultContextWindow: 1048576" in y and "thresholdRatio: 0.667572021484375" in y, y
    assert 0.667572021484375 * 1048576 == 700000
    try:
        overlay_yaml("high", "m", 1048576, 800000)            # above W - max_tokens - headroom: DSH would reject
        raise AssertionError("compact_at above the pressure budget accepted")
    except ValueError:
        pass
    opus = rows["opus"]                                       # the Anthropic entrant is unchanged
    b = ClaudeThink(logs_dir=Path(tempfile.mkdtemp()), model_name=opus["model"], think_proxy_url=f"{PROXY}/v1",
                    **opus["agent_kwargs"])
    e2 = b._resolve_auth_env()
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in e2 and "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in e2
    assert "CLAUDE_CODE_OAUTH_TOKEN" in e2 and "ANTHROPIC_AUTH_TOKEN" not in e2


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    ok = 0
    for t in tests:
        try:
            t()
            ok += 1
            print(f"ok   {t.__name__}")
        except Exception:  # noqa: BLE001
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{ok}/{len(tests)} passed")
    return 0 if ok == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
