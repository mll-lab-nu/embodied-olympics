#!/usr/bin/env python3
"""Log in to a vendor's own coding agent for YOUR seats (players/credentials.py), in a dedicated HOME.

    python3 tools/eo_login.py <vendor> [--dir ~/.<vendor>-eo] [--run]

Prints (and with --run, runs in this terminal) the vendor's own login with HOME=<dir> and no D-Bus session, so the
login lands in files under <dir> (never your OS keyring, never your everyday login), owner-only (umask 077), and then
the table to put in ~/.config/eo/credentials.toml. Interactive logins (a URL to open and a code to paste back) need a
real terminal: run it in your own shell or tmux, not through an agent. Nothing here reads, prints or copies a secret.
Vendors and modes: players/credentials.py VENDORS; template: players/credentials.example.toml.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from players.credentials import VENDORS, user_file  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vendor", choices=sorted(VENDORS))
    ap.add_argument("--dir", help="the dedicated login HOME (default ~/.<vendor>-eo)")
    ap.add_argument("--run", action="store_true", help="run the login now (interactive)")
    a = ap.parse_args(argv)
    v = VENDORS[a.vendor]
    sub = v.get("subscription")
    if not sub:
        print(f"{a.vendor}: {v['harness']} has no subscription mode; use an API key:\n\n"
              f"[{a.vendor}]\nmode = \"api_key\"\nenv = \"{v['api_key']['env'][0]}\"   # the variable NAME in your .env\n"
              f"\n(in {user_file()})")
        return 0
    if sub.get("at") != "seat":
        print(f"{a.vendor}: the subscription token is carried by the seat's proxy (env). Get it with:\n  {sub['login']}\n"
              f"then store it in your .env under {', '.join(sub['env'])} and add to {user_file()}:\n\n"
              f"[{a.vendor}]\nmode = \"subscription\"\nenv = {sub['env']!r}")
        return 0
    d = Path(a.dir or f"~/.{a.vendor}-eo").expanduser()
    cmd = f"umask 077; mkdir -p {shlex.quote(str(d))}; HOME={shlex.quote(str(d))} {sub['login']}"
    print(f"{a.vendor}: log in to {v['harness']} with YOUR account in a dedicated HOME ({d}):\n  env -u DBUS_SESSION_BUS_ADDRESS "
          f"sh -c {shlex.quote(cmd)}\nThe CLI must be on PATH (or give its full path). Then add to {user_file()}:\n\n"
          f"[{a.vendor}]\nmode = \"subscription\"\nlogin_dir = \"{d}\"\n")
    if a.run:
        env = {k: x for k, x in os.environ.items() if k != "DBUS_SESSION_BUS_ADDRESS"}
        return subprocess.call(["sh", "-c", cmd], env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
