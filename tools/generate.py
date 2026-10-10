#!/usr/bin/env python3
"""The v0.2 generator (docs/framework_zh.md §6, §7): a sport's declarations (sports/<sport>/sport.toml [[tasks]])
x the core -> self-contained Harbor task directories. Only this writes generated task directories.

    python3 tools/generate.py [SPORT ...]          write the tasks of every sport with status "sport"
    python3 tools/generate.py check [SPORT ...]    exit 1 if a written task differs from what would be written
    python3 tools/generate.py --out DIR SPORT      write into DIR (the checks' build directory)

Where: tasks/<id>/ for a sport with publish = true, build/tasks/<id>/ (gitignored) for publish = false (the
example sport). Sports with status "wrapper" are not generated here (the legacy generator, scripts/olympiad/,
still owns their tasks). Task id: <sport>-<format>-<play>[-lowlevel]-standard ("-lowlevel" only when the sport also
has a high level). No sport name appears in this file; python >= 3.11, stdlib only.

A task directory:
  task.toml, instruction.md, README.md           rendered from sport.toml (rules, deviations, tiebreaks, timing)
  environment/docker-compose.yaml                the sim service (core/launch.py) + one container per seat
  environment/sim/                               tools/sportlib.assemble_sim: core/, renderers/, metering/, sport/
  environment/Dockerfile, [seat/]Dockerfile      the player image: standard client pins + the generic `game`
  tests/                                         core/grading.py, the sport's grade.py, contract.json, nocode audit
  solution/                                      the sport's reference player over HTTP (core/client.py)

Optional declarations (absent = nothing changes in the written task):
  [seat] / [seat.<action level>]  the player image's extras, for every task / that action level's tasks only:
                                  pip = ["pkg==version", ...] (installed with the client pins as constraints, then
                                  `pip check`), files = {"/image/path" = "path in sports/<sport>/"}, run = ["shell
                                  command run at build time", ...], note = "one sentence for the prompt"
  [body] name, hand, controllers  a robot of the robot library (bodies/README.md) with its attachment and the control
                                  libraries the sport imports: the simulator directory gets them with configuration.json
                                  (tools/sportlib.copy_body); task.toml names the robot and the configuration id
  [arm] body                      the real robot arm the sport's arms are held to (bodies/<body>/body.toml, enforced by
                                  bodies/limits.py): the simulator directory gets them (tools/sportlib.copy_arm_limits)
                                  and task.toml / README name the body as the robot; [arm] files = shared bodies/
                                  modules the simulator imports too (e.g. ["trajopt.py"])
  [legs] body                     a limits-only legged robot (bodies/__init__.py LEGS; the sport's scene carries the
                                  model): its body.toml and the limit / servo path (tools/sportlib.copy_leg_limits)
  [[tasks]] slowdown              realtime: the task's default slowdown (else [timing] slowdown)
  [[tasks]] agent_timeout_s       the agent's time budget (default 7200; direct play 10800)
  [timing] replay_timeout_s,      the sim's limits after the match: the fresh-process replay (default 600 s), then the
           video_timeout_s        spectator video (default 300 s); the verifier's collect waits for both
  [actions.direct.<level>]        direct play: rows = [["game command", "HTTP call", "what it does"], ...] listed
                                  instead of `game act JSON` and the shortcuts (the commands the `game` MCP tool takes)
  [modes.high] / [modes.low]      the two modes (skilleval/README.md): a high task's prompt names the skill API; a low
                                  task's prompt gets the engineering task (implement the skill API: deliverable,
                                  toolkit, practice requests, the post-match evaluation) and its task.toml the
                                  deliverable and the evaluation command
Direct play (play = "direct", direct-native/1.2): the seat image gets players/nocode/game_mcp.py as
/usr/local/bin/game-mcp; the sim runs players/nocode/direct_gate.py in front of each seat's metering proxy (the seat's
think_proxy_url is the gate, port 18290 + i; the proxy then accepts only local clients) and logs the gate's blocks
(/data/direct_gate_<seat>.jsonl, an artifact); the prompt's "Write a program" becomes "Play directly"; the verifier's
no-code audit (players/nocode/nocode_audit.py) is in tests/ for every task.
"""
from __future__ import annotations

import filecmp
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sportlib  # noqa: E402

REPO = sportlib.REPO
PINS = REPO / "scripts" / "eai_standard" / "client-requirements.txt"
PY_IMAGE = ("docker.io/library/python:3.12.14-slim@sha256:"
            "f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f")
PROTOCOLS = {"realtime": "eai-standard-realtime/1.0", "turn": "eai-standard-turn/1.0"}
PER_SEAT = ("THINK_OPENAI_ROUTE", "THINK_MODEL")      # THINK_MODEL_<seat>: the seat's model lock (think_proxy)


def credentials() -> list[str]:
    """The credential variable NAMES the sim container passes to its metering proxies: every player's account_env
    (players/players.toml); the values stay in the runner's environment."""
    import tomllib
    plist = tomllib.loads((REPO / "players" / "players.toml").read_text()).get("player", [])
    return sorted({v for p in plist for v in p.get("account_env", [])})


GATE_PORT = 18290                                  # direct play: seat i's gate (the proxy stays on 18090 + i)
DIRECT_TIMEOUT_S = 10800


def is_direct(t) -> bool:
    return t.get("play", "program") == "direct"


def agent_timeout(t) -> int:
    return int(t.get("agent_timeout_s", DIRECT_TIMEOUT_S if is_direct(t) else 7200))


def seat_extras(d, t) -> dict:
    """[seat] (every task) + [seat.<action level>] (that level's tasks): pip pins, files, build commands, a note."""
    top = d.get("seat") or {}
    lv = top.get(t.get("action_level", "high")) or {}
    return {"pip": list(top.get("pip", [])) + list(lv.get("pip", [])),
            "files": {**(top.get("files") or {}), **(lv.get("files") or {})},
            "run": list(top.get("run", [])) + list(lv.get("run", [])),
            "note": " ".join(x for x in (top.get("note"), lv.get("note")) if x)}


def robot_configuration(d) -> str:
    """task.toml's robot_configuration line for a sport declaring [body] (bodies/assembly.py), else nothing"""
    cid = sportlib.configuration_id(d)
    return f'\nrobot_configuration = "{cid}"' if cid else ""


def skill_lines(d, t) -> str:
    """task.toml lines of a low task of a two-mode sport: the deliverable and how it is evaluated after the match."""
    lo = (d.get("modes") or {}).get("low")
    if t.get("action_level", "high") != "low" or not isinstance(lo, dict):
        return ""
    return (f'\nskill_deliverable = "{lo["deliverable"]["path"]}"\nskill_evaluation = "python3 tools/skill_eval.py '
            f'{d["sport"]["name"]} <the trial\'s artifact app/output/skill>"')


def robot_name(d) -> str:
    """the robot named in task.toml / README: the shared body ([body] name), the arm ([arm] body) or the legs ([legs]
    body), else none"""
    return (d.get("body") or {}).get("name") or (d.get("arm") or {}).get("body") or (d.get("legs") or {}).get("body") \
        or "none"


def task_id(d, t) -> str:
    """The task directory name: [[tasks]] id when given (a migrated sport keeps its legacy task name), else derived."""
    if t.get("id"):
        return t["id"]
    low = t.get("action_level", "high") == "low" and "high" in d.get("modes", {}).get("action_levels", ["high"])
    return f"{d['sport']['name']}-{t['format']}-{t.get('play', 'program')}{'-lowlevel' if low else ''}-standard"


def tasks_of(sport: str) -> list[tuple[str, dict]]:
    d = sportlib.decl(sport)
    return [(task_id(d, t), t) for t in d.get("tasks", [])]


def out_root(sport: str) -> Path:
    return REPO / ("tasks" if sportlib.decl(sport)["sport"].get("publish") else "build/tasks")


# ------------------------------------------------------------------------------------------------ text
def shortcuts_of(d, t) -> dict:
    """The `game` shortcuts of the task's action level: sport.toml [actions.cli.<level>] {action: [fields]}."""
    return d.get("actions", {}).get("cli", {}).get(t.get("action_level", "high"), {})


def solo_seat(d, fmt) -> bool:
    """One seat in the format (alone or against a scripted opponent): decided by the seats, not by the format's name,
    so a single-player format may keep a legacy task name such as `match`."""
    return len(d["formats"][fmt]["seats"]) == 1


def rules_text(d, fmt) -> str:
    sp, f = d.get("spec", {}), d["formats"][fmt]
    lines = [f"- {d['sport']['summary']}."]
    for k, v in sp.items():
        lines.append(f"- `{k}`: {json.dumps(v) if not isinstance(v, str) else v}")
    if solo_seat(d, fmt) and not f.get("opponent", False):
        line = f.get("success", {})
        bound = ("at least", line["score_at_least"]) if "score_at_least" in line else ("at most", line.get("score_at_most"))
        lines.append(f"- You play alone: success = a valid, complete match with a score of {bound[0]} {bound[1]}.")
    elif d.get("tiebreaks", {}).get("text"):
        lines.append(f"- Winner: {d['tiebreaks']['text']}. There are no draws.")
    for dv in d.get("deviations", []):
        if dv.get("affects_result", True):
            lines.append(f"- Deviation {dv['id']} (rulebook {dv['rule']}): {dv['text']}")
    return "\n".join(lines)


def instruction(d, t, tid) -> str:
    fmt, proto = t["format"], d["sport"]["protocol"]
    clock = d.get("timing", {}).get("clock_s", 3600)
    cli = shortcuts_of(d, t)
    shortcuts = "\n".join(f"| `game {k} {' '.join(x.upper() for x in v)}` | `POST /act {{\"type\":\"{k}\", ...}}` | "
                          f"one action (`game spec` lists the fields and ranges) |" for k, v in cli.items())
    f = d["formats"][fmt]
    vs = ("against an opponent model in the same world (seat `A` or `B`)" if not solo_seat(d, fmt) else
          "against a scripted opponent (you are seat `A`)" if f.get("opponent", False) else "alone")
    timing = (f"Nothing moves while you think: the world waits for the player whose turn it is. Each player has a "
              f"chess clock of {clock // 60} minutes of real time, running only on its own turn (thinking, tool "
              f"calls, your programs and your reviews all count). **If your clock runs out, you lose.**"
              if proto == "turn" else
              "The world runs in real time at 1/S of real speed (S = `timing.slowdown` in `game spec`); your thinking "
              "costs game time. At the end of every unit the world freezes for the reviews.")
    review = ('After each of your actions (except one that ends the match), send `game ready "WHY" "PLAN"` (a short review) '
              'before the game goes on.' if proto == "turn" else
              'Whenever the world freezes for a review (after every unit: a point, a shot, a heat; see `game spec`), send '
              '`game ready "WHY" "PLAN"` (a short review) before the next unit starts.')
    session_end = ("The match is graded when your session ends: stay until it is over. **If your session ends before "
                   "the match is over, you lose the match** (a valid result, success 0), also if you never sent "
                   "`game start`."
                   if solo_seat(d, fmt) else "The match is graded when your session ends: stay until it is over. **If "
                   "you never send `game start`, your side loses the match** (unless no side started), also when the "
                   "sessions end before the start window closes.")
    direct = is_direct(t)
    ex = seat_extras(d, t)
    container = "Python 3.12 with numpy, SciPy and Pillow" + (f"; also {', '.join(ex['pip'])}" if ex["pip"] else "") \
        + (f". {ex['note']}" if ex["note"] else "")
    play_section = (DIRECT_SECTION if direct else PROGRAM_SECTION).format(container=container) + modes_section(d, t)
    head = ("Use the `game` command (the HTTP calls it makes are listed for reference only):" if direct else
            "Use the `game` command, or the same calls as HTTP with JSON at `http://sim:8000/<SEAT>/` (your seat is "
            "`$SEAT`):")
    rows = d.get("actions", {}).get("direct", {}).get(t.get("action_level", "high")) if direct else None
    act_rows = ("\n".join(f"| `{c}` | `{h}` | {w} |" for c, h, w in rows) if rows else
                "| `game act JSON` | `POST /act JSON` | one action |\n" + shortcuts)
    ri = d.get("observation", {}).get("reply_images")
    reply_images = (f"The reply to an action also carries images of its result, in the format of `game observe` "
                    f"(`observation.image_png_b64` and `observation.tiles`; `game` saves them in `/app/output/views/`): "
                    f"{ri}.\n\n" if ri else "")
    wait_row = ('| `game wait DT` | `POST /wait {"dt": DT}` | let DT game seconds pass (0 < DT <= 1) |'
                if proto == "realtime" else
                '| `game wait` | `POST /wait {"timeout_s": 60}` | block until it is your turn (or the match is over) |')
    return f"""# {d['sport']['title']}: {'direct' if direct else 'program'} play ({fmt})

You play {d['sport']['title'].lower()} {vs}. {d['sport']['summary'][0].upper() + d['sport']['summary'][1:]}.
This task is generated from `sports/{d['sport']['name']}/sport.toml` (task `{tid}`).

## Time
{timing}

{review}
{session_end}

{play_section}

## Interface
{head}

| `game` command | HTTP | |
| --- | --- | --- |
| `game spec` | `GET /spec` | the actions (types, fields, ranges), the cameras with their intrinsics, the rule constants |
| `game status` | `GET /status` | the current state, no image |
| `game start` | `POST /start {{}}` | you are ready; the match begins when every seat has started |
{wait_row}
| `game observe` | `POST /observe {{}}` | the state and the camera images (one PNG of tiles: `observation.tiles`) |
{act_rows}
| `game ready "WHY" "PLAN"` | `POST /ready {{"why":"...","plan":"..."}}` | your review after each of your actions |

{reply_images}Errors: 400 = an invalid action (nothing happens), 409 = not now (not your turn, or a review is due), 429 = one
action in flight, or more than 20 requests per second or 4 open requests from your seat (empty body: retry more slowly).

## Rules
{rules_text(d, fmt)}

## Geometry and physics
Everything you need is in `game spec`: the world frame, the release point, the cameras (pose, field of view, size,
`focal_px`, `principal_point_px`; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / depth) and the
execution scatter. The physics engine is {d['sport']['physics']}.
"""


def modes_section(d, t) -> str:
    """The two modes (sport.toml [modes.high] / [modes.low]); "" for a sport that does not declare them."""
    md = d.get("modes") or {}
    hi, lo, level = md.get("high"), md.get("low"), t.get("action_level", "high")
    if level == "high" and isinstance(hi, dict):
        names = ", ".join(f"`{s}`" for s in hi["skills"])
        return (f"\n\nYour actions are the sport's skill API ({names}): the platform executes each one; `game spec` "
                "(`skill_contract`) says exactly what it delivers.")
    if level != "low" or not isinstance(lo, dict):
        return ""
    dl, cs = lo["deliverable"], lo["cases"]
    fn = Path(dl["path"]).stem
    tl = ", ".join(f"{k} {v} s" for k, v in dl.get("time_limits_s", {}).items())
    opt = "; optional: " + "; ".join(f"`{x}`" for x in dl["optional"]) if dl.get("optional") else ""
    return f"""

## Your engineering task (low level)
At this level you are the robotics engineer: the platform does not give you the skill {', '.join(f'`{s}`' for s in lo['implements'])} (the high
level's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `{dl['path']}` (plus any files it needs in `{str(Path(dl['path']).parent)}/`) with
  `{dl['signature']}`{opt}. It may use {dl['allowed']}. It must be deterministic; time limits per call: {tl}.
- Toolkit: `{lo['toolkit_path']}` lists everything you are given ({', '.join(lo['tools'])}); not given: {', '.join(lo['forbidden'])}.
- Practice requests: `{cs['practice_path']}` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `{str(Path(dl['path']).parent)}/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `{fn}`). The match itself is graded as before; improve
  your skill and your strategy after every review."""


PROGRAM_SECTION = """## Write a program
You may write a program that observes, measures in the images, computes your next action and sends it, without a
new model response for each action. You stay in the loop: watch its log, and stop, fix and restart it whenever
needed. Only you send `game start` and `game ready`.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
- One action at a time: an action sent before the previous one has returned is refused (HTTP 429).
- Your container: {container}; no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`."""
# direct play (direct-native/1.2): the legacy direct prompt's section (scripts/olympiad/program_prompt.py DIRECT)
DIRECT_SECTION = """## Play directly
In this task you play without a program: you look at the camera images and choose every action yourself. Your only
tools are the `game` commands below, one per tool call with literal arguments, and opening the image files that
`game observe` saves. Writing, starting or running any program or script, any other shell command, pipes,
redirections, variables or command substitution forfeit the match: every tool call is recorded and checked.
Every `game act` must come from a new response of yours (a second act without a new completed response is refused,
HTTP 429). Only you send `game start` and `game ready`; actions are refused while the world is frozen. The world runs
slower than in program play so that you can look and decide between calls.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
- One action at a time: an action sent before the previous one has returned is refused (HTTP 429).
- `game observe` saves the camera images in `/app/output/views/`; keep your notes in your own messages.
- If your harness runs tool calls as code cells, every cell must be exactly this, with your one `game` command as the
  string; any other cell is blocked before it runs:
  ```
  const r = await tools.mcp__game__game({{command: "game observe"}});
  for (const c of r.content) {{ if (c.type === "image") image(c); else text(c.text); }}
  ```"""


def readme(d, t, tid) -> str:
    rb = d.get("rulebook", {})
    devs = "\n".join(f"| {x['id']} | {x['rule']} | {x['text']} |" for x in d.get("deviations", [])) or "| - | - | - |"
    fmt = d["formats"][t["format"]]
    return f"""# {tid}

| | |
|---|---|
| Benchmark | RoboOlympics (v0.2 framework, `sports/{d['sport']['name']}/`) |
| Mode | standard (`{PROTOCOLS[d['sport']['protocol']]}`) |
| Twin | — (standard only) |
| Simulator / robot | `{d['sport']['physics']}` / `{robot_name(d)}` |
| Family / instance | `{d['sport']['name']}_{t['format']}` |
| Oracle | `full` — solution/: the sport's reference player (camera images and /spec only) |
| Agent time budget | {agent_timeout(t)} s; tokens: protocol default (PROTOCOL §5) |
| Base image | `{d['sport']['image']}` |
| Rules | [{rb.get('name', '-')}]({rb.get('url', '')}) version {rb.get('version', '-')} |

## Task
{d['sport']['summary'][0].upper() + d['sport']['summary'][1:]}; format `{t['format']}` (seats {', '.join(fmt['seats'])}),
action level `{t.get('action_level', 'high')}`, {t.get('play', 'program')} play. Generated by `tools/generate.py` from
`sports/{d['sport']['name']}/sport.toml`; do not edit by hand.

Deviations from the rulebook:

| id | rule | deviation |
|---|---|---|
{devs}

## Difficulty
Set at run time: the seed (`RO_SEED`; it draws the match's random conditions){' and the first player (`FIRST_PLAYER`; play both orders)' if not solo_seat(d, t['format']) else ''}.

## Reference solution
`solution/solve.sh` runs the sport's reference player (`solution/{d.get('players', {}).get('module', 'builtin_players')}.py`) through the core's client
(`solution/ro_client.py`): camera images and `/spec` only.

## Verification
The `sim` service (the v0.2 core, `environment/sim/core/`) records the match (`episode.jsonl`) and a fresh process
replays it (state hash); the verifier (`tests/grade.py` = `core/grading.py`, no network) writes the common reward
fields (`success`, `valid_trial`, `deterministic`, `<seat>_won`, ...) and the sport's fields (`tests/sport_grade.py`).
"""


# ------------------------------------------------------------------------------------------------ files
def sim_env(d, t) -> dict:
    """The sim service's environment of a task (compose values; ${VAR:-default} = chosen at run time)."""
    seats, sides = d["formats"][t["format"]]["seats"], d["formats"][t["format"]].get("sides")
    single = len(seats) == 1
    hosts = "A=player" if single else ",".join(f"{s}=seat_{s.lower()}" for s in seats)
    seed = "${RCB_SEED:-1}" if single else "${DUEL_SEED:-1}"
    replay, video = sportlib.post_match_timeouts(d)
    env = {"RCB_DATA": "/data", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "RO_PLUGIN": "/srv/sport/plugin.py", "RO_SPORT": d["sport"]["name"],
           "RO_FORMAT": t["format"], "RO_SEATS": ",".join(seats), "RO_SEED": seed,
           **({"RO_SIDES": ",".join(f"{s}={x}" for s, x in sides.items())} if sides else {}),
           **({"RO_TEAM_CHANNEL": "${RO_TEAM_CHANNEL:-on}"} if d.get("team_channel") else {}),
           "RO_FIRST": "${FIRST_PLAYER:-A}", "RO_LEVEL": "${RCB_LEVEL:-}",
           **({"RO_SLOWDOWN": "${RCB_SLOWDOWN:-" + str(t.get("slowdown", d.get("timing", {}).get("slowdown", 20))) + "}"}
              if d["sport"]["protocol"] == "realtime" else {}),
           "RO_RENDERER": "${RO_RENDERER:-" + d.get("observation", {}).get("renderer", "mujoco") + "}",
           "RCB_ACTION_LEVEL": t.get("action_level", "high"), "RCB_PLAY": t.get("play", "program"),
           "RCB_ACT_RULE": "program" if t.get("play", "program") == "program" else "per_response",
           "CLOCK_S": str(d.get("timing", {}).get("clock_s", 3600)),
           "START_TIMEOUT_S": str(d.get("timing", {}).get("start_timeout_s", 1800)),
           "READY_TIMEOUT_S": str(d.get("timing", {}).get("ready_timeout_s", 300)), "THINK_RETRY_WAITS_S": "",
           "SEAT_HOSTS": hosts, "RCB_RENDER_VIDEO": "${RCB_RENDER_VIDEO:-1}", "RCB_BROADCAST": "${RCB_BROADCAST:-1}",
           "RO_REPLAY_TIMEOUT_S": str(replay), "RCB_VIDEO_TIMEOUT_S": str(video),
           "RO_VIDEO_RENDERER": "${RO_VIDEO_RENDERER:-}",
           **({"LP_NUM_THREADS": str(int(d["observation"]["render_threads"]))}     # llvmpipe threads per render
              if d.get("observation", {}).get("render_threads") else {})}         # process (osmesa)
    creds = credentials()
    for s in seats:
        env[f"PLAYER_MODE_{s}"] = f"${{PLAYER_MODE_{s}:-${{RCB_PLAYER_MODE:-model}}}}"
        env[f"RO_SEAT_SELECT_{s}"] = f"${{RO_SEAT_SELECT_{s}:-}}"      # "VAR=SOURCE,..." (e.g. a second account)
        for k in PER_SEAT + tuple(creds):          # any of them may be set per seat as <VAR>_<SEAT>
            env[f"RO_SEAT_ENV_{k}_{s}"] = f"${{{k}_{s}:-}}"
        if is_direct(t):                           # direct play: only the seat's gate (local) reaches its proxy
            env[f"RO_SEAT_ENV_THINK_CLIENT_HOST_{s}"] = "localhost"
    for k in creds:
        env[k] = f"${{{k}:-}}"
    env["THINK_OPENAI_ROUTE"] = "${THINK_OPENAI_ROUTE:-openrouter}"
    return env


def sim_cpus(d) -> int:
    """The sim container's CPUs: sport.toml [observation] sim_cpus (a sport whose players' images need more, e.g. fine
    visual meshes drawn on the CPU), else 4."""
    return int(d.get("observation", {}).get("sim_cpus", 4))


def compose(d, t) -> str:
    fmt = d["formats"][t["format"]]
    seats = fmt["seats"]
    single = len(seats) == 1
    env = {k: json.dumps(v) for k, v in sim_env(d, t).items()}
    nets = ["default"] + (["play"] if single else [f"net_{s.lower()}" for s in seats])
    lines = ["# Generated by tools/generate.py from the sport's sport.toml (do not edit). The sim sidecar runs the",
             "# v0.2 core (one metering proxy per seat on 18090 + i; the model credentials live only here); each seat",
             "# shares a network only with sim (internal: no internet), plus egress while Harbor installs its agent.",
             "# Anti-cheat (audit 2026-10-08): the seat networks run with an isolated gateway (no route to the host's",
             "# services), seats and sim drop NET_RAW (no raw sockets, no SO_MARK) and sim does not forward packets.",
             "services:", "  main:", "    depends_on: [sim]"]
    if single:
        lines.append("    volumes: [agent_output:/app/output]")
    command = "python3 /srv/core/launch.py"
    if is_direct(t):                               # direct-native/1.2: a gate in front of each seat's metering proxy
        gates = " & ".join(f"python3 /srv/metering/direct_gate.py {GATE_PORT + i} http://127.0.0.1:{18090 + i} "
                           f"/data/direct_gate_{s}.jsonl {'player' if single else 'seat_' + s.lower()}"
                           for i, s in enumerate(seats))
        command = json.dumps(["sh", "-c", f"{gates} & exec python3 /srv/core/launch.py"])
    lines += ["  sim:", f"    image: {d['sport']['image']}", "    volumes:", "      - ./sim:/srv:ro",
              "    working_dir: /srv", f"    command: {command}", f"    cpus: {sim_cpus(d)}", "    mem_limit: 8g",
              "    pids_limit: 256", "    cap_drop: [NET_RAW]", "    sysctls:", '      net.ipv4.ip_forward: "0"',
              f"    networks: [{', '.join(nets)}]", "    environment:"]
    lines += [f"      {k}: {v}" for k, v in env.items()]
    for s in seats:
        name = "player" if single else f"seat_{s.lower()}"
        lines += [f"  {name}:", "    build:", f"      context: {'.' if single else './seat'}", "    depends_on: [sim]",
                  '    command: ["sh", "-c", "sleep infinity"]', "    cpus: 2", "    mem_limit: 4g", "    pids_limit: 128",
                  "    cap_drop: [NET_RAW]"]
        if single:
            lines += ["    volumes: [agent_output:/app/output]", "    networks: [play, egress]"]
        else:
            lines += [f"    networks: [net_{s.lower()}, egress_{s.lower()}]"]
        lines += ["    environment:", f"      SEAT: {s}"]
    lines.append("networks:")
    isolated = ["    driver_opts:", "      com.docker.network.bridge.gateway_mode_ipv4: isolated"]
    if single:
        lines += ["  play:", "    internal: true", *isolated, "  egress: {}", "volumes:", "  agent_output: {}"]
    else:
        lines += [line for s in seats for line in (f"  net_{s.lower()}:", "    internal: true", *isolated)]
        lines += [f"  egress_{s.lower()}: {{}}" for s in seats]
    return "\n".join(lines) + "\n"


def task_toml(d, t, tid) -> str:
    seats = d["formats"][t["format"]]["seats"]
    single = len(seats) == 1
    arts = ['"/app/output/"'] + [f'{{ source = "/data/{f}", service = "sim" }}' for f in
                                 ("final.json", "episode.jsonl", "replay_check.json", "replay.mp4", "video.json",
                                  "broadcast.jsonl")]
    for s in seats:
        arts += [f'{{ source = "/data/think_usage_{s}.json", service = "sim" }}',
                 f'{{ source = "/data/think_calls_{s}.jsonl", service = "sim" }}']
        if is_direct(t):
            arts.append(f'{{ source = "/data/direct_gate_{s}.jsonl", service = "sim" }}')
    port = GATE_PORT if is_direct(t) else 18090
    seat_rows = "".join(
        f'\n[[seats]]\nname = "{s}"\nservice = "{"player" if single else "seat_" + s.lower()}"\n'
        f'agent_kwargs = {{ think_proxy_url = "http://sim:{port + i}/v1" }}\n'
        f'setup_networks = ["{"egress" if single else "egress_" + s.lower()}"]\n' for i, s in enumerate(seats))
    replay, video = sportlib.post_match_timeouts(d)  # the collect waits for the sim (90 x 2 s), the replay, the video
    collect = ("for i in $(seq 1 90); do [ -f /data/server.pid ] && break; sleep 2; done; kill -USR1 $(cat "
               f"/data/server.pid); for i in $(seq 1 {replay}); do grep -q '\\\"graded_ready\\\": true' "
               "/data/final.json 2>/dev/null && break; sleep 1; done; [ x$RCB_RENDER_VIDEO = x1 ] && for i in "
               f"$(seq 1 {video}); do [ -f /data/video.json ] && break; sleep 1; done; cat /data/final.json "
               "| head -c 2000")
    desc = (f"{d['sport']['title']}, {'DIRECT (NO-CODE) PLAY' if is_direct(t) else 'PROGRAM PLAY'}, {t['format']}, action level {t.get('action_level', 'high')} "
            f"({PROTOCOLS[d['sport']['protocol']]}): {d['sport']['summary']}. Generated from sports/"
            f"{d['sport']['name']}/sport.toml by tools/generate.py on the v0.2 core.")
    return f"""schema_version = "1.3"
artifacts = [
  {(','.join(chr(10) + '  ' + a for a in arts)).strip()},
]

[task]
name = "robot-coding-bench/{tid}"
description = {json.dumps(desc)}
authors = [{{ name = "RoboOlympics" }}]
keywords = ["program-play", "{d['sport']['name']}", "sports", "{d['sport']['protocol']}", "vision", "roboolympics-v0.2"]

[metadata]
revision = "{d['sport']['revision']}"
author_name = "RoboOlympics"
category = "{d['sport'].get('category', 'robotics-sports-arena')}"
task_type = "trajectory"
simulator = "{d['sport']['physics']}"
robot = "{robot_name(d)}"{robot_configuration(d)}
family = "{d['sport']['name']}_{t['format']}"
mode = "standard"
protocol = "{PROTOCOLS[d['sport']['protocol']]}"
play = "{t.get('play', 'program')}"
action_level = "{t.get('action_level', 'high')}"
oracle = "full"
oracle_evidence = "solution/: the sport's reference player (camera images and /spec only); tools/check runs it live and it wins the default configuration"
parameters = "{'RCB_SEED' if single else 'DUEL_SEED, FIRST_PLAYER'}, RO_RENDERER (the players' image renderer)"
expert_time_estimate_hours = 0.5{skill_lines(d, t)}
{seat_rows}
[verifier]
timeout_sec = 900.0
environment_mode = "separate"
network_mode = "no-network"

[[verifier.collect]]
service = "sim"
command = "{collect}"
timeout_sec = {180 + replay + video}

[agent]
timeout_sec = {agent_timeout(t)}.0

[environment]
build_timeout_sec = 1200.0
cpus = 1
memory_mb = 1024
"""


def seat_layers(src: Path, d, t, player: Path) -> str:
    """The player image's extra layers ([seat], [seat.<level>], direct play's game MCP tool); "" if there are none."""
    ex, out = seat_extras(d, t), []
    if is_direct(t):
        shutil.copy2(REPO / "players" / "nocode" / "game_mcp.py", player / "game_mcp.py")
        out.append("# direct play (direct-native/1.2): the `game` MCP tool (players/nocode/game_mcp.py)\n"
                   "COPY game_mcp.py /usr/local/bin/game-mcp\nRUN chmod +x /usr/local/bin/game-mcp\n")
    for dst, rel in sorted(ex["files"].items()):
        ctx = Path("seat_files") / dst.lstrip("/")
        (player / ctx).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (src / rel).is_dir() else shutil.copy2)(src / rel, player / ctx)
        out.append(f"COPY {ctx.as_posix()} {dst}\n")
    if ex["pip"]:
        out.append(f"RUN pip install --no-cache-dir -c /opt/client-requirements.txt {' '.join(ex['pip'])} && pip check\n")
    out += [f"RUN {cmd}\n" for cmd in ex["run"]]
    if out and not is_direct(t) or len(out) > 1:
        out.insert(1 if is_direct(t) else 0, f"# sport.toml [seat] / [seat.{t.get('action_level', 'high')}]: the "
                   "player image's extras for this task\n")
    return "".join(out)


def _conventions():
    """scripts/task_conventions.py (README, task.toml and tests/test.sh in the protocol v1.0 layout)."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / "task_conventions.py"
    spec = importlib.util.spec_from_file_location("task_conventions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_task(sport: str, tid: str, t: dict, root: Path) -> Path:
    d = sportlib.decl(sport)
    src = sportlib.SPORTS / sport
    out = root / tid
    if out.exists():
        shutil.rmtree(out)
    env = out / "environment"
    sportlib.assemble_sim(sport, env / "sim")
    seats = d["formats"][t["format"]]["seats"]
    single = len(seats) == 1
    player = env if single else env / "seat"
    player.mkdir(parents=True, exist_ok=True)
    cli = shortcuts_of(d, t)
    game = (REPO / "core" / "game.py").read_text()
    game = game.replace("@@COMMANDS@@", json.dumps({k: [k, *v] for k, v in cli.items()}))
    game = game.replace("@@SHORTCUTS@@", "\n".join(f"  game {k} {' '.join(x.upper() for x in v)}" for k, v in
                                                   cli.items()) or "  (none)")
    (player / "game").write_text(game)
    (player / "game").chmod(0o755)
    shutil.copy2(PINS, player / "client-requirements.txt")
    (player / "Dockerfile").write_text(
        "# The player's container: no simulator, only Python with the standard client pins and the generic `game`\n"
        "# command of the core (core/game.py, the sport's shortcuts filled in by tools/generate.py).\n"
        f"FROM {PY_IMAGE}\nCOPY client-requirements.txt /opt/client-requirements.txt\n"
        "RUN pip install --no-cache-dir -r /opt/client-requirements.txt\nCOPY game /usr/local/bin/game\n"
        "RUN chmod +x /usr/local/bin/game && mkdir -p /app/output\n" + seat_layers(src, d, t, player) +
        f"ENV SEAT={seats[0]}\nWORKDIR /app\n")
    if is_direct(t):                               # the gate in front of the metering proxies (compose command)
        shutil.copy2(REPO / "players" / "nocode" / "direct_gate.py", env / "sim" / "metering" / "direct_gate.py")
    if not single:
        (env / "Dockerfile").write_text("# `main` idles in this multi-seat task: the players run in the seat "
                                        f"containers (docker-compose.yaml).\nFROM {PY_IMAGE}\nWORKDIR /app\n")
    (env / "docker-compose.yaml").write_text(compose(d, t))
    tests = out / "tests"
    tests.mkdir(parents=True)
    shutil.copy2(REPO / "core" / "grading.py", tests / "grade.py")
    shutil.copy2(src / d["sport"].get("grade", "grade.py"), tests / "sport_grade.py")
    shutil.copy2(REPO / "players" / "nocode" / "nocode_audit.py", tests / "nocode_audit.py")
    contract = {"sport": d["sport"]["name"], "protocol": d["sport"]["protocol"], "task": tid,
                "formats": d["formats"], "official": d.get("official", {"seeds": [1, 2, 3], "first_any": True})}
    (tests / "contract.json").write_text(json.dumps(contract, indent=1, sort_keys=True) + "\n")
    (tests / "test.sh").write_text("#!/bin/bash\n# Verifier (separate sandbox): the sim sidecar's artifacts were "
                                   "uploaded to /data by Harbor.\nmkdir -p /logs/verifier\nrm -rf /logs/verifier/*\n"
                                   "python /tests/grade.py 2> /logs/verifier/grade.log\n")
    (tests / "test.sh").chmod(0o755)
    (tests / "Dockerfile").write_text(
        "# Separate verifier sandbox: grades the sim service's artifacts; needs nothing but Python.\n"
        f"FROM {PY_IMAGE}\nCOPY test.sh /tests/test.sh\nCOPY grade.py /tests/grade.py\n"
        "COPY sport_grade.py /tests/sport_grade.py\nCOPY contract.json /tests/contract.json\n"
        "COPY nocode_audit.py /tests/nocode_audit.py\nRUN chmod +x /tests/test.sh\n")
    sol = out / "solution"
    sol.mkdir()
    ref = d.get("players", {}).get("reference_class", "builtin_players:Reference")
    mod = ref.split(":")[0]
    shutil.copy2(src / f"{mod}.py", sol / f"{mod}.py")
    shutil.copy2(REPO / "core" / "client.py", sol / "ro_client.py")
    (sol / "oracle_play.py").write_text(
        f'"""Harbor oracle on any seat: the sport\'s reference player ({ref}, camera images and /spec only) over\n'
        'HTTP through the core\'s client loop (ro_client.py = core/client.py)."""\nimport ro_client\n\n'
        f'ro_client.main(["{ref}"])\n')
    (sol / "solve.sh").write_text("#!/bin/bash\n# Oracle on any seat: the sport's reference player.\nset -e\n"
                                  "mkdir -p /app/output\npython3 -c \"import numpy, PIL\" 2>/dev/null || pip install -q "
                                  "--no-cache-dir -r /opt/client-requirements.txt\ncd /solution && python3 "
                                  "oracle_play.py\n")
    (sol / "solve.sh").chmod(0o755)
    (out / "task.toml").write_text(task_toml(d, t, tid))
    (out / "instruction.md").write_text(instruction(d, t, tid))
    (out / "README.md").write_text(readme(d, t, tid))
    _conventions().normalize(out)          # protocol v1.0 conventions, as every generator does (CI checks them)
    return out


def generated_sports(names):
    return [s for s in (names or sportlib.names()) if sportlib.decl(s)["sport"].get("status", "sport") == "sport"]


def same_tree(a: Path, b: Path) -> list[str]:
    cmp = filecmp.dircmp(a, b, ignore=["__pycache__"])
    diffs = [str(a / x) for x in cmp.left_only + cmp.right_only + cmp.funny_files]
    diffs += [str(a / x) for x in cmp.common_files if not filecmp.cmp(a / x, b / x, shallow=False)]
    for sub in cmp.common_dirs:
        diffs += same_tree(a / sub, b / sub)
    return diffs


def main(argv):
    out = None
    if argv[:1] == ["--out"]:
        out, argv = Path(argv[1]), argv[2:]
    if argv[:1] == ["check"]:
        bad = 0
        with tempfile.TemporaryDirectory() as tmp:
            for s in generated_sports(argv[1:]):
                root = out_root(s)
                if root.name == "tasks" and root.parent.name == "build":
                    continue                       # unpublished (the example): nothing committed to compare
                for tid, t in tasks_of(s):
                    new = write_task(s, tid, t, Path(tmp))
                    diff = same_tree(root / tid, new) if (root / tid).is_dir() else ["missing"]
                    if diff:
                        bad = 1
                        print(f"DIFF {tid}: {diff[:5]}")
        print("v0.2 generator: tasks match" if not bad else "v0.2 generator: run tools/generate.py")
        return bad
    for s in generated_sports(argv):
        for tid, t in tasks_of(s):
            print("wrote", write_task(s, tid, t, out or out_root(s)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
