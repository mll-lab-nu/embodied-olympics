#!/usr/bin/env python3
"""The credential names, written once: the table in players/README.md and .env.example both come from the v1 compose
contract (tools/generate.py COMPOSE_CREDENTIALS, SEAT_ONLY_CREDENTIALS), the rows of players/players.toml and the
vendors' default variables (players/credentials.py VENDORS).

    python3 tools/ci/check-credentials-doc.py            check: both files say what the sources say (exit 1 otherwise)
    python3 tools/ci/check-credentials-doc.py --write    rewrite the table and .env.example from the sources

The table sits between the two marker lines in players/README.md; .env.example is written whole. Names only: no
value is ever read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

README = ROOT / "players" / "README.md"
ENV_EXAMPLE = ROOT / ".env.example"
BEGIN = "<!-- credential-names:begin (tools/ci/check-credentials-doc.py --write) -->"
END = "<!-- credential-names:end -->"

# What each name holds (one line); every name of the contract needs one, and no other name may appear.
MEANING = {
    "CLAUDE_CODE_OAUTH_TOKEN": "Claude subscription token (`claude setup-token`)",
    "CLAUDE_CODE_OAUTH_TOKEN_2": "a second Claude subscription token, used when the first is at its limit",
    "CODEX_ACCESS_TOKEN": "ChatGPT subscription access token for Codex (`codex login`)",
    "CODEX_ACCOUNT_ID": "the ChatGPT account id that goes with CODEX_ACCESS_TOKEN",
    "GEMINI_API_KEY": "Gemini API key (Google's api_key mode; the subscription mode uses a login directory instead)",
    "MOONSHOT_API_KEY": "Moonshot (Kimi) API key",
    "SELFHOST_API_KEY": "API key of your own OpenAI-compatible model server (the self-hosted DeepSeek and GLM rows)",
    "DEEPSEEK_API_KEY": "DeepSeek API key (DeepSeek Harness's api_key mode)",
    "OPENROUTER_API_KEY": "OpenRouter API key (Codex's api_key mode)",
    "AZURE_AI_ENDPOINT": "Azure AI Foundry endpoint (route azure)",
    "AZURE_AI_API_KEY": "Azure AI Foundry key (route azure)",
    "AZURE_DEPLOYMENTS": "comma-separated Azure deployments to fail over between (route azure)",
    "AZURE_SOL_ENDPOINT": "a second Azure resource's endpoint (route azure_sol)",
    "AZURE_SOL_API_KEY": "the second Azure resource's key (route azure_sol)",
    "AZURE_SOL_DEPLOYMENTS": "the second Azure resource's pinned deployments (route azure_sol)",
    "META_API_KEY": "Meta API key",
    "XAI_API_KEY": "xAI API key",
}


# The vendor-access cell where the computed one (every VENDORS mode listing the name) would mislead.
VENDOR_NOTE = {
    "CLAUDE_CODE_OAUTH_TOKEN": "anthropic subscription only (both modes of `credentials.py` read this name; the proxy "
                               "sends it as an OAuth bearer token, so an Anthropic API key does not work here)",
}


def sources():
    import tomllib  # noqa: PLC0415

    import generate  # noqa: PLC0415
    from players import credentials  # noqa: PLC0415
    rows = tomllib.loads((ROOT / "players" / "players.toml").read_text()).get("player", [])
    users = {}
    for r in rows:
        for v in r.get("account_env", []):
            users.setdefault(v, []).append(r["id"])
    vendor = {}
    for name, spec in credentials.VENDORS.items():
        for mode in credentials.MODES:
            for v in (spec.get(mode) or {}).get("env", []):
                vendor.setdefault(v, []).append(f"{name} {mode}")
    return list(generate.COMPOSE_CREDENTIALS), set(generate.SEAT_ONLY_CREDENTIALS), users, vendor


def table(names, seat_only, users, vendor) -> str:
    out = ["| Name | Holds | Rows of `players.toml` that use it | Vendor access (`credentials.py`) | In the Task's compose file |",
           "|---|---|---|---|---|"]
    for n in names:
        rows = ", ".join(f"`{u}`" for u in users.get(n, [])) or "none in this release"
        vend = VENDOR_NOTE.get(n) or ", ".join(vendor.get(n, [])) or "-"
        to = "per seat (`<NAME>_<seat>`)" if n in seat_only else "shared"
        out.append(f"| `{n}` | {MEANING[n]} | {rows} | {vend} | {to} |")
    return "\n".join(out)


def env_example(names, seat_only, users, vendor) -> str:
    head = [
        "# Model credentials: the variable NAMES of the v1 compose contract (tools/generate.py COMPOSE_CREDENTIALS).",
        "# Written by tools/ci/check-credentials-doc.py --write; the same list, with who uses each name, is the table in",
        "# players/README.md (\"Credential names\").",
        "#",
        "# Copy this file OUTSIDE the repository, e.g. ~/.config/eo/eo.env (mode 600), fill in the names your entries use",
        "# and leave the rest empty. Pass it with --env-file, or one name per seat with --credential SEAT:NAME=FILE",
        "# (docs/QUICKSTART.md, section 0). The runner refuses a credentials file that its group or other users can read,",
        "# or one inside the repository. The seats never see a value: each name goes to a metering proxy only.",
        "",
    ]
    body = []
    for n in names:
        rows = ", ".join(users.get(n, [])) or "no row of this release"
        scope = "per seat" if n in seat_only else "shared"
        body.append(f"# {MEANING[n]}; used by: {rows}; compose file: {scope}")
        body.append(f"{n}=")
    return "\n".join(head + body) + "\n"


def readme_with(table_md: str) -> str:
    text = README.read_text()
    if BEGIN not in text or END not in text:
        raise SystemExit(f"{README.relative_to(ROOT)}: the marker lines are missing ({BEGIN} ... {END})")
    pre, rest = text.split(BEGIN, 1)
    _, post = rest.split(END, 1)
    return f"{pre}{BEGIN}\n{table_md}\n{END}{post}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    names, seat_only, users, vendor = sources()
    bad = []
    missing = [n for n in names if n not in MEANING]
    extra = [n for n in MEANING if n not in names]
    if missing or extra:
        print(f"credential names: MEANING and COMPOSE_CREDENTIALS differ (missing {missing}, extra {extra})")
        return 1
    want_readme = readme_with(table(names, seat_only, users, vendor))
    want_env = env_example(names, seat_only, users, vendor)
    if a.write:
        README.write_text(want_readme)
        ENV_EXAMPLE.write_text(want_env)
        print(f"credential names: wrote players/README.md table and .env.example ({len(names)} names)")
        return 0
    if README.read_text() != want_readme:
        bad.append("players/README.md (the \"Credential names\" table)")
    if not ENV_EXAMPLE.is_file() or ENV_EXAMPLE.read_text() != want_env:
        bad.append(".env.example")
    if bad:
        print(f"credential names: {', '.join(bad)} differ from the sources; run python3 tools/ci/check-credentials-doc.py"
              " --write")
        return 1
    print(f"credential names: {len(names)} names, players/README.md and .env.example agree with the sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
