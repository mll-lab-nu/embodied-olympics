"""The platform test seat's "harness" inside the seat (stub_wake.py): no model. Run as
`eo-stub stub_agent.py --eo-stub-harness MODE STATE [PROMPT_FILE]` (eo-stub: a link to the seat's python3, the seat's
agent shell marker, so its `game ready` counts as the agent's own); MODE:

    start   deploy the reference program (/solution/solve.sh, in a session of its own), wait for the kick-off, exit;
            with STUB_STAY=1 stay in session instead: answer every review window itself until the match is over
    wake    resume "the same session" (STATE: a JSON file of the turns so far), read the wake prompt, answer it: a
            review window -> a short `game ready`; the post-match request -> /app/output/controller.toml; then exit.
            STUB_SLOW_WAKE=N: the N-th wake hangs (the wake's budget must stop it)

Every turn is appended to STATE (`turns`: mode, prompt head, what it did, the world's step and phase), so the record
shows the session carried across wakes. Standard library and the seat's `game` command only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

OUT = os.environ.get("STUB_OUTPUT", "/app/output")          # (overridable for the offline test)
SOL = os.environ.get("STUB_SOLUTION", "/solution")
REF = f"{OUT}/ref"            # the reference program, fielded from the workspace like an agent's own program (the
# post-match restart check restores the workspace, not /solution)
RUN = f"{REF}/run.sh"
PROGRAM = (f"rm -rf {REF} && cp -r {SOL} {REF} && printf '%s\\n' '#!/bin/bash' "
           "'python3 -m ro_client --session > /dev/null 2>&1 || true' 'cd \"$(dirname \"$0\")\" && exec python3 oracle_play.py' "
           f"> {RUN} && chmod +x {RUN} && setsid nohup bash {RUN} > {OUT}/program.log 2>&1 < /dev/null &")


def controller() -> str:
    """controller.toml for the reference program this seat fielded: every file under /solution is a dependency."""
    deps = sorted(os.path.join(d, f) for d, _, fs in os.walk(REF) for f in fs
                  if not f.endswith(".pyc") and "__pycache__" not in d)
    return ("# the reference program this test seat fielded (written by the platform test seat)\n"
            f'entry = "bash {RUN}"\ncwd = "{REF}"\n'
            f"deps = {json.dumps(deps)}\n")


def game(*args, timeout=120) -> dict:
    try:
        out = subprocess.run(["game", *args], capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": repr(exc)}
    i = out.find("{")
    try:
        d, _ = json.JSONDecoder().raw_decode(out[i:]) if i >= 0 else ({}, 0)
    except ValueError:
        return {"error": out[-300:]}
    return d if isinstance(d, dict) else {}


def state() -> dict:
    d = game("status")
    return d.get("now", d) if isinstance(d.get("now"), dict) else d


def load(path) -> dict:
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {"session": f"stub-{int(time.time())}", "turns": []}


def save(path, st) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, path)


def review(n: int, why: str) -> dict:
    return game("ready", f"stub review {n}: {why}", "no change: the reference program keeps playing")


def main(argv) -> int:
    argv = [a for a in argv if a != "--eo-stub-harness"]      # the marker the wake's stop looks for
    mode, path = argv[0], argv[1]
    st = load(path)
    turn = {"mode": mode, "at": round(time.time(), 3)}
    if mode == "start":
        os.makedirs(OUT, exist_ok=True)
        subprocess.run(PROGRAM, shell=True)
        turn["did"] = f"deployed the reference program from {REF}"
        while True:                                   # the kick-off: the reference program starts the match
            n = state()
            if n.get("phase") in ("running", "review", "over") or n.get("done"):
                break
            time.sleep(2)
        turn["phase"], turn["step"] = n.get("phase"), n.get("step")
        if os.environ.get("STUB_STAY") == "1":        # stay in session: every review from this session
            k = 0
            while True:
                n = state()
                if n.get("done") or n.get("phase") in ("over", "finished"):
                    break
                ready = n.get("ready") if isinstance(n.get("ready"), dict) else {}
                if n.get("phase") == "review" and any(v is False for v in ready.values()):
                    k += 1
                    r = review(k, f"in session at step {n.get('step')}")
                    st.setdefault("in_session_reviews", []).append({"step": n.get("step"), "reply": str(r)[:200]})
                time.sleep(1)
            if (n.get("post_match") or {}).get("text"):
                open(f"{OUT}/controller.toml", "w").write(controller())
                turn["post_match"] = "controller.toml written in session"
            turn["did"] = f"stayed in session, {k} reviews"
    else:
        prompt = open(argv[2]).read() if len(argv) > 2 else ""
        st["wakes"] = int(st.get("wakes") or 0) + 1
        turn.update(n=st["wakes"], prompt=prompt[:300], prompt_chars=len(prompt))
        if str(st["wakes"]) == os.environ.get("STUB_SLOW_WAKE", ""):
            turn["did"] = "hang (the budget test)"
            st["turns"].append(turn)
            save(path, st)
            time.sleep(3600)
        n = state()
        if "controller.toml" in prompt or n.get("phase") in ("over", "finished"):
            open(f"{OUT}/controller.toml", "w").write(controller())
            turn["did"] = "post-match: controller.toml written"
        else:
            r = review(st["wakes"], f"woken at step {n.get('step')}, {len(st['turns'])} earlier turns in this session")
            turn["did"] = "review sent"
            turn["reply"] = str(r)[:200]
        turn["phase"], turn["step"] = n.get("phase"), n.get("step")
    st["turns"].append(turn)
    save(path, st)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
