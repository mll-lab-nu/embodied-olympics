#!/usr/bin/env python3
"""The players list (players/players.toml): load it and check it. Standard library only (python >= 3.11).

    python3 players/players.py check        # exit 1 on any problem
    python3 players/players.py list         # id, model, harness, version
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HARNESSES = ("claude-code", "codex", "direct-loop", "builtin")
PLAYS = ("program", "direct")
REQUIRED = ("id", "model", "harness", "agent_import_path", "play", "config_version")
BUILTIN_PATHS = ("oracle", "nop")
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|sk-ant-|ghp_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{20,}|/home/|/data/|/Users/)")


def load(path: Path = HERE / "players.toml") -> list[dict]:
    return tomllib.loads(path.read_text())["player"]


def module_file(import_path: str) -> Path | None:
    mod = import_path.split(":", 1)[0]
    if not mod.startswith(("players.", "harbor_agents.")):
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
                errs.append(f"{who}: agent_import_path {ip!r} is not module:Class under players/ or harbor_agents/")
            elif f"class {ip.split(':')[1]}" not in module_file(ip).read_text():
                errs.append(f"{who}: {ip!r}: no class {ip.split(':')[1]} in {module_file(ip).relative_to(ROOT)}")
            if not p.get("harness_version"):
                errs.append(f"{who}: harness_version is required (pinned) for a model player")
            if "direct" in p.get("play", []) and not p.get("direct_config"):
                errs.append(f"{who}: direct play needs direct_config (the structural no-code guarantee)")
        for name in p.get("account_env", []):
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
                errs.append(f"{who}: account_env holds variable names only, got {name!r}")
    if SECRET.search(text):
        errs.append("players.toml contains something that looks like a secret or a host path")
    return errs


def main(argv: list[str]) -> int:
    if argv[:1] == ["list"]:
        for p in load():
            print(f"{p['id']:12} {p['model']:36} {p['harness']:12} {p.get('harness_version', '-')}")
        return 0
    if argv[:1] == ["check"]:
        errs = validate()
        for e in errs:
            print("FAIL [players]", e)
        print(f"players: {len(load())} player(s), {len(errs)} problem(s)")
        return 1 if errs else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
