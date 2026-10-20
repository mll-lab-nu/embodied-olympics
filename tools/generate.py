#!/usr/bin/env python3
"""The generator (gen-1, fw-v1; docs/framework_zh.md §6, §7): a sport's declarations (sports/<sport>/sport.toml
[[tasks]]) x the core -> self-contained Harbor task directories, each with its TaskSpec. Only this writes generated
task directories.

    python3 tools/generate.py [SPORT ...]          write the tasks of every sport with status "sport"
    python3 tools/generate.py check [SPORT ...]    exit 1 if a written task differs from what would be written; a task
                                                   listed in tasks/STALE (one id per line, # comments) only reports
    python3 tools/generate.py --out DIR SPORT      write into DIR (the checks' build directory)
    python3 tools/generate.py [--out DIR] --task TID[,TID...] SPORT    only these tasks
    python3 tools/generate.py --out DIR --task TID --variant KEY=VALUE [--variant ...] SPORT
                                                   an experiment arm: task TID with these TaskSpec options, written as
                                                   TID__<key>-<value>[__...] (keys sorted; variant_of = TID, arm = the
                                                   options); e.g. --variant practice.access=preparation ->
                                                   TID__access-preparation. Variants are never committed.
                                                   --devworld-access V / --practice-package V: the same as --variant
                                                   practice.access=V / practice.package=V

TaskSpec (review-notes/handoff/fw_code_design_zh.md "接口"): environment/sim/taskspec.json (= tests/taskspec.json),
read by core/taskspec.py, the one place the core reads a task's options from; task.toml [metadata.taskspec] has its id,
sha256 and options. The options (core/taskspec.py DEFAULTS, CHOICES): practice.package, practice.access,
timing.slowdown, timing.t0, timing.match_cap, review.source, final_program, act.limits, api.outage_rule; precedence
--variant > the task entry's options = {...} > sport.toml [options] > the defaults. In TOML the options are written
with their dotted key quoted ("practice.package" = "open") or by these names: practice_package, devworld_access
(practice_access), slowdown, t0, match_cap, review_source, final_program, act_limits, api_outage_rule. The legacy keys
read the same: [devworld] access / package (sport), a task entry's devworld_access / practice_package / slowdown, and
[timing] slowdown (sport). An option that does not apply to the task keeps its default: practice.* without a practice
world, timing.slowdown (None) in a turn-based sport.

Where: tasks/<id>/ for a sport with publish = true, build/tasks/<id>/ (gitignored) for publish = false (the
example sport). Task id: <sport>-<format>-<play>[-lowlevel]-standard ("-lowlevel" only when the sport also
has a high level). No sport name appears in this file; python >= 3.11, stdlib only.

A task directory:
  task.toml, instruction.md, README.md           rendered from sport.toml (rules, deviations, tiebreaks, timing)
  environment/docker-compose.yaml                the sim service (core/launch.py) + one container per seat
  environment/sim/                               tools/sportlib.assemble_sim: core/, renderers/, metering/, sport/
  environment/Dockerfile, [seat/]Dockerfile      the player image: standard client pins + the generic `game`
  tests/                                         the Judge (framework/judge as eo_judge/, entry grade.py), the
                                                 sport's grade.py, contract.json, nocode audit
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
  [[tasks]] agent_timeout_s       the agent's time budget (default 7200)
  [timing] replay_timeout_s,      the sim's limits after the match: the fresh-process replay (default 600 s), then the
           video_timeout_s        spectator video (default 300 s); the verifier's collect waits for both
  [official.hidden_seeds]         sha256 + counts per cell (format x level) of the sport's hidden official seed set (core 0.2.14,
                                  core/seeds.py, tools/seeds.py): contract.json gets them with the public commitments
                                  (sports/<sport>/seed_commitments.json, checked against the sha256); the sim service
                                  takes the seed's salt from RCB_SEED_SALT
  [score]                         the continuous score (core 0.2.14, core/score.py): contract.json and the README
  [modes.high] / [modes.low]      the two modes (skilleval/README.md): a high task's prompt names the skill API; a low
                                  task's prompt gets the engineering task (implement the skill API: deliverable,
                                  toolkit, practice requests, the post-match evaluation) and its task.toml the
                                  deliverable and the evaluation command
  [modes.low] official            the official engineer task (the user's decision of 2026-10-18): "open" = open robot
                                  control: the agent's program drives the robot through the low action level at any
                                  time (no prescribed skill); every action goes through /act: no on-board controller,
                                  no skill container ([modes.low.inloop] is ignored; the user's decision of
                                  2026-10-19); the prompt gets the open section; the deliverable is OPTIONAL and the
                                  post-match hidden-request test an optional diagnostic, not scored; task.toml
                                  engineer_task = "open", skill_deliverable_required = false. The oracle is
                                  [modes.low] oracle_class (default [players] reference_class) with our reference
                                  skill in solution/skill (a library it may use); optional open_note: a prompt line.
                                  "skill" (default): the skill-contract task of the legacy framework
  legacy (skill contract)         a low task whose [modes.low] official is "skill" is generated by the legacy
                                  framework (tools/legacy/skill_gen.py: the skill API to implement, the post-match
                                  evaluation, and with [modes.low.inloop] the skill in the loop: one skill container
                                  per seat); its task.toml says legacy = true. The new path never calls it
                                  (ci_checks/check-legacy-isolation.sh)
  [options]                       the sport's TaskSpec option defaults (above); a [[tasks]] entry's options = {...}
Play mode: program play only (play = "program"). Direct (no-code) play was removed from main on 2026-10-10 and kept on
branch archive/direct-play; the verifier's no-code audit (players/nocode/nocode_audit.py) is still in tests/ for every
task (the Judge applies it only to play = "direct").
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sportlib  # noqa: E402
from legacy import skill_gen  # noqa: E402  (the skill-contract low tasks only: tools/legacy/skill_gen.py)

REPO = sportlib.REPO
PINS = REPO / "scripts" / "eai_standard" / "client-requirements.txt"
PY_IMAGE = ("docker.io/library/python:3.12.14-slim@sha256:"
            "f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f")
PROTOCOLS = {"realtime": "eai-standard-realtime/1.0", "turn": "eai-standard-turn/1.0"}
PER_SEAT = ("THINK_OPENAI_ROUTE", "THINK_MODEL",       # THINK_MODEL_<seat>: the seat's model lock (think_proxy)
            "THINK_CHATGPT_MODEL")                    # the ChatGPT-backend model a subscription seat is pinned to
GENERATOR = "gen-1"           # TaskSpec `generator`: bump when the form of a generated task changes (fw-v1: gen-1)
STALE = REPO / "tasks" / "STALE"      # committed tasks not regenerated with this generator (generate.py check reports)


def credentials() -> list[str]:
    """The credential variable NAMES the sim container passes to its metering proxies: every player's account_env
    (players/players.toml); the values stay in the runner's environment."""
    import tomllib
    plist = tomllib.loads((REPO / "players" / "players.toml").read_text()).get("player", [])
    return sorted({v for p in plist for v in p.get("account_env", [])})


def seat_only_credentials() -> set[str]:
    """The credential NAMES of players with account_scope = "seat" (e.g. a ChatGPT subscription): the sim container
    passes them per seat only (RO_SEAT_ENV_<VAR>_<seat> from <VAR>_<seat>), never unsuffixed, so in a multi-seat task
    no other seat's metering proxy has them."""
    import tomllib
    plist = tomllib.loads((REPO / "players" / "players.toml").read_text()).get("player", [])
    return {v for p in plist if p.get("account_scope") == "seat" for v in p.get("account_env", [])}


def agent_timeout(t) -> int:
    return int(t.get("agent_timeout_s", 7200))


def seat_extras(d, t) -> dict:
    """[seat] (every task) + [seat.<action level>] (that level's tasks): pip pins, files, build commands, a note."""
    top = d.get("seat") or {}
    lv = top.get(t.get("action_level", "high")) or {}
    files = {**(top.get("files") or {}), **(lv.get("files") or {})}
    return {"pip": list(top.get("pip", [])) + list(lv.get("pip", [])),
            "files": files,
            "run": list(top.get("run", [])) + list(lv.get("run", [])),
            "note": " ".join(x for x in (top.get("note"), lv.get("note")) if x)}


def robot_configuration(d) -> str:
    """task.toml's robot_configuration line for a sport declaring [body] (bodies/assembly.py), else nothing"""
    cid = sportlib.configuration_id(d)
    return f'\nrobot_configuration = "{cid}"' if cid else ""


def open_control(d, t=None) -> bool:
    """[modes.low] official = "open": the official engineer task is open robot control (the user's decision of
    2026-10-18; no skill contract in the match). With t: only for that task's low level."""
    lo = (d.get("modes") or {}).get("low")
    if t is not None and t.get("action_level", "high") != "low":
        return False
    return isinstance(lo, dict) and lo.get("official", "skill") == "open"


def skill_lines(d, t) -> str:
    """task.toml lines of a low task of a two-mode sport: the deliverable and how it is evaluated after the match
    (open control: only the engineer task's kind, nothing is delivered)."""
    lo = (d.get("modes") or {}).get("low")
    if t.get("action_level", "high") != "low" or not isinstance(lo, dict):
        return ""
    if open_control(d, t):                         # open control: the deliverable is optional, its test a diagnostic
        return (f'\nengineer_task = "open"\nskill_deliverable = "{lo["deliverable"]["path"]}"\n'
                f'skill_deliverable_required = false'
                f'\nskill_evaluation = "optional diagnostic (reported separately, not scored): python3 tools/'
                f'skill_eval.py {d["sport"]["name"]} <the trial\'s artifact app/output/skill>"')
    return skill_gen.task_lines(d, t) + "\nlegacy = true"     # the skill contract: the legacy framework


def legacy(d, t) -> bool:
    """A skill-contract low task ([modes.low] official = "skill"): generated by the legacy framework
    (tools/legacy/skill_gen.py; task.toml legacy = true)."""
    return skill_gen.legacy(d, t)


def inloop(d, t) -> dict | None:
    """The skill in the loop ([modes.low.inloop]) of a legacy task, else None (open control and the high level never
    have an on-board controller: every action goes through /act)."""
    return skill_gen.inloop(d, t) if legacy(d, t) else None


def track(d, t) -> str:
    """TaskSpec `track`: "engineer" for the low level of a sport with both levels (its id ends in -lowlevel-standard),
    else "athlete" (the high level, or the one action level of a single-level sport)."""
    low = t.get("action_level", "high") == "low" and "high" in (d.get("modes") or {}).get("action_levels", ["high"])
    return "engineer" if low else "athlete"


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


def one_side(d, fmt) -> bool:
    """Every seat on one side (alone, against a scripted opponent, or several seats of one team against it)."""
    f = d["formats"][fmt]
    return len(set((f.get("sides") or {s: s for s in f["seats"]}).values())) == 1


def many_sides(d, fmt) -> bool:
    """More than two sides (a race: one car or drone per seat, every seat its own side; FWRACE 10-20): a side that
    misses a deadline is retired (a DNF, Match.retire) and the others play on, so the prompt says so."""
    f = d["formats"][fmt]
    return len(set((f.get("sides") or {s: s for s in f["seats"]}).values())) > 2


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


def reaction_delay_text(d) -> str:
    """The declared reaction delay (sport.toml [timing] reaction_delay_steps, core 0.2.18) for the prompt; nothing
    when the sport declares none."""
    D = (d.get("timing") or {}).get("reaction_delay_steps", 0)
    if not D:
        return ""
    return (f" Reaction delay: an action takes effect no earlier than {D} control step{'s' if D != 1 else ''} after "
            f"the step of the latest world state you were sent (`now.step` of any reply; "
            f"`timing.reaction_delay_steps` in `game spec`), the same for every player; if your program needs longer, "
            f"its own time counts instead. The act's reply says when it took effect (`took_effect.step`).")


def minutes(s, key: str = "") -> str:
    """A time limit in seconds as the prompt states it, with its `game spec` key if any: "30 minutes (1800 s, KEY)"."""
    s, m = float(s), float(s) / 60
    if s >= 60 and m == int(m):
        return f"{m:g} minute{'s' if m != 1 else ''} ({s:g} s{', ' + key if key else ''})"
    return f"{s:g} s" + (f" ({key})" if key else "")


def start_note(d, window_s) -> str:
    """What to do before `game start` (the user's decision of 2026-10-19, replacing "start in time even if your
    program is not finished"): real time: the world runs as soon as every seat has started; turn-based: the clock."""
    if d["sport"]["protocol"] == "turn":
        return ("Your chess clock runs only on your turn: preparing before `game start` costs no clock time, but the "
                "start window above still applies.")
    return ("In real-time tasks the world starts running as soon as all seats have started. Get your control program "
            f"running first, then start. The preparation window is {float(window_s) / 60:g} minutes; check "
            "`prepare_left_s` (`game spec`: `phases.left`; the replies of `game start` and `game wait` carry it in "
            "`deadlines`).")   # FWTEST 10-19: real-time /status is the `now` state only (no deadlines)


SESSION_NOTE = ("Your session is your seat: if your session ends, your seat ends and unfinished matches count as "
                "abandoned. While a match is running, keep the session alive and wait with sleep or `game wait`.")


def deadlines(d, fmt, t=None) -> str:
    """The match's deadlines, each a loss when missed, with the values the sim service runs with (sport.toml [timing]
    start_timeout_s, ready_timeout_s, clock_s, with sim_env's defaults): the start window (no_show), the review limit
    of a realtime sport (ready_timeout) or the chess clock of a turn sport (clock), and the session's end."""
    tm, proto, solo = d.get("timing", {}), d["sport"]["protocol"], one_side(d, fmt)
    lose = "you are out: your entry is retired (a DNF, last place) and the others play on" if many_sides(d, fmt) \
        else "you lose the match"
    opens = ("when the match service starts" if solo else
             "when the first seat sends `game start` (the match begins when every seat has started)")
    lines = [f"- **Start window: send `game start` within "
             f"{minutes(tm.get('start_timeout_s', 1800), '`start.window_s` in `game spec`')}; the window opens {opens}. If you have not started when it closes, {lose} "
             "(`no_show`).** " + start_note(d, tm.get('start_timeout_s', 1800))]
    if "prepare_timeout_s" in tm:                  # D2 two-phase timing (PILOTS: line B changed only this branch)
        env = timing_env(d, t or {})
        match = env.get("MATCH_TIMEOUT_S")
        since = ("of the match's opening (the same moment for every seat: when every seat's session had started, just "
                 "before you got this task)" if t is not None and task_options(d, t)["timing.t0"] == "barrier" else
                 "of the match service start (the same moment for every seat, when you got this task)")
        lines = [f"- **Preparation: send `game start` within "
                 f"{minutes(tm['prepare_timeout_s'], '`start.window_s` in `game spec`')} {since}. If you have not "
                 f"started when it closes, {lose} (`no_show`).** `game start` returns at once; the match "
                 "begins as soon as every "
                 "seat has started (`game status`, or `game wait`, which returns when play begins). "
                 + start_note(d, tm['prepare_timeout_s'])]
        if match:
            lines.append(f"- **Match time: {minutes(match, '`phases.match.timeout_s` in `game spec`')} of real "
                         "time from the match start. If the match is not over by then it ends as when the sessions "
                         "end" + (": you lose the match (`abandoned`).**" if solo else
                                  ": unfinished, no winner.**"))
    if proto == "turn":
        lines.append(f"- **Chess clock: "
                     f"{minutes(tm.get('clock_s', 3600), '`clock.total_s` in `game spec`')} for the whole match, running on your turn only: your thinking, your programs and the review after each "
                     "of your actions (`game ready`) all count. If your clock runs out, you lose the match "
                     "(`clock`).** There is no separate review time limit, but the game waits for your review while "
                     "your clock runs: send `game ready` promptly after each action.")
    else:
        lines.append(f"- **Review time limit: in every review (the world frozen after a unit) send "
                     f"`game ready \"WHY\" \"PLAN\"` within {minutes(tm.get('ready_timeout_s', 300))} of the freeze. "
                     f"If you have not, {lose} (`ready_timeout`).** You may change your program during a "
                     "review, but only what fits in the time limit, with `game ready` sent before it ends: the review "
                     "is not development time. Watch for the freeze (`game status`: `phase` is `review`) so that you "
                     "never miss one while you work on something else.")
    if "prepare_timeout_s" in tm:                  # D2 (line B): ready semantics and the program-failure rule (N18)
        lines.append("- " + ("Your chess clock starts with play, never in the preparation; on your turn it runs "
                             "whatever you do, also while you use the development world." if proto == "turn" else
                             "`game ready` returns at once; the world runs again as soon as every seat due has sent "
                             "it (`game status`: `world`; `game wait` returns when it runs).") +
                     " If your program crashes, goes silent or answers late, nothing is played for you: see "
                     "`failure_rule` in `game spec`.")
    lines.append("- **Session end: the match is graded when your session ends: stay until it is over. If your session "
                 "ends before the match is over, " + ("nobody drives your entry any more and it is retired at the "
                                                      "next review (`ready_timeout`)" if many_sides(d, fmt) else
                                                      "you lose the match") +
                 ("** (a valid result, success 0), also if you never sent `game start`." if solo else
                  ".** If you never send `game start`, your side loses the match (unless no side started), also when the "
                  "sessions end before the start window closes.") + " " + SESSION_NOTE)
    head = "puts you out of the match" if many_sides(d, fmt) else "loses the match"
    return f"**Deadlines: each one you miss {head}.**\n\n" + "\n".join(lines)


def instruction(d, t, tid) -> str:
    fmt, proto = t["format"], d["sport"]["protocol"]
    clock = d.get("timing", {}).get("clock_s", 3600)
    cli = shortcuts_of(d, t)
    shortcuts = "\n".join(f"| `game {k} {' '.join(x.upper() for x in v)}` | `POST /act {{\"type\":\"{k}\", ...}}` | "
                          f"one action (`game spec` lists the fields and ranges) |" for k, v in cli.items())
    f = d["formats"][fmt]
    seats = ", ".join(f"`{x}`" for x in f["seats"])
    opp = f.get("opponent_name", "a scripted opponent")   # optional [formats.X] opponent_name (default unchanged)
    vs = (f"against {opp} (you are seat `A`)" if solo_seat(d, fmt) and f.get("opponent", False) else
          "alone" if solo_seat(d, fmt) else
          f"with your teammates against a scripted opponent (one seat per player: {seats}; your seat is `$SEAT`)"
          if one_side(d, fmt) and f.get("opponent", False) else
          f"against {len(f['seats']) - 1} other models in the same world, one entry each (seats {seats}; your seat "
          "is `$SEAT`)" if many_sides(d, fmt) else
          "against an opponent model in the same world (seat `A` or `B`)")
    timing = (f"Nothing moves while you think: the world waits for the player whose turn it is. Each player has a "
              f"chess clock of {clock // 60} minutes of real time, running only on its own turn (thinking, tool "
              f"calls, your programs and your reviews all count). **If your clock runs out, you lose.**"
              if proto == "turn" else
              "The world runs in real time at 1/S of real speed (S = `timing.slowdown` in `game spec`); your thinking "
              "costs game time. At the end of every unit the world freezes for the reviews." + reaction_delay_text(d))
    review = ('After each of your actions (except one that ends the match), send `game ready "WHY" "PLAN"` (a short review) '
              'before the game goes on.' if proto == "turn" else
              'Whenever the world freezes for a review (after every unit: a point, a shot, a heat; see `game spec`), send '
              '`game ready "WHY" "PLAN"` (a short review) before the next unit starts.')
    if task_options(d, t)["review.source"] == "shell":
        review += (" Write the review yourself and send it from your own shell: a `game ready` sent by a program (or a "
                   "request without the identity headers that `game` adds) is refused (403) and the review deadline "
                   "keeps running.")
    else:                                          # review.source = seat: any process of the seat, the source recorded
        review += (" Write the review yourself; the match accepts it from any process of your seat and records which "
                   "one sent it (your own shell or a program).")
    ex = seat_extras(d, t)
    container = "Python 3.12 with numpy, SciPy and Pillow" + (f"; also {', '.join(ex['pip'])}" if ex["pip"] else "") \
        + (f". {ex['note']}" if ex["note"] else "")
    prog = PROGRAM_SECTION.format(container=container, one_action=one_action_text(d))
    if pkg_open(d, t):                             # package 1: the match's rule only (the practice is open, below)
        prog = prog.replace("- Use only the camera images, the service's replies and this document; no simulator internals "
                            "or hidden state.", "- In the match your program uses only the match's observation (camera "
                            "images, the service's replies) and this document: there is no channel to the match's "
                            "internals or hidden state. Your practice is fully open (see Practice).")
        assert "no simulator internals" not in prog
    play_section = prog + modes_section(d, t) + final_program_section(d, t) + devworld_section(d, t)
    head = ("Use the `game` command, or the same calls as HTTP with JSON at `http://sim:8000/<SEAT>/` (your seat is "
            "`$SEAT`):")
    act_rows = "| `game act JSON` | `POST /act JSON` | one action |" + ("\n" + shortcuts if shortcuts else "")
    ri = d.get("observation", {}).get("reply_images")
    reply_images = (f"The reply to an action also carries images of its result, in the format of `game observe` "
                    f"(`observation.image_png_b64` and `observation.tiles`; `game` saves them in `/app/output/views/`): "
                    f"{ri}.\n\n" if ri else "")
    tc = d.get("team_channel")
    side_of = f.get("sides") or {}
    team_fmt = bool(tc) and any(list(side_of.values()).count(x) > 1 for x in set(side_of.values()))
    team_rows = ("\n| `game say \"TEXT\"` | `POST /say {\"text\":\"...\"}` | a message to your teammates (at most "
                 f"{tc.get('max_bytes', 120)} bytes, one every {tc.get('min_interval_s', 1.0):g} game seconds, "
                 f"{tc.get('max_messages', 200)} per match; the other side never sees it) |\n"
                 "| `game team [SINCE]` | `POST /team {\"since\": SINCE}` | your teammates' messages after seq SINCE "
                 "(default 0) |" if team_fmt else "")
    team_note = ("Team messages: `observe` and `status` also show `team_messages` (from, seq, k, text) and `team_seq` (the "
                 "newest seq). Reading never consumes them: every client of your seat (you, your program, a monitor) "
                 "sees the same messages; send `team_since` (the largest seq you have: in the `observe` / `wait` body, "
                 "or `GET /status?team_since=N`) to get only newer ones, else you get those of the last "
                 f"{float(tc.get('recent_s', 2.0)):g} game seconds.\n\n" if team_fmt else "")
    wait_row = ('| `game wait DT` | `POST /wait {"dt": DT}` | let DT game seconds pass (0 < DT <= 1) |'
                if proto == "realtime" else
                '| `game wait` | `POST /wait {"timeout_s": 60}` | block until it is your turn (or the match is over) |')
    return f"""# {d['sport']['title']}: program play ({fmt})

You play {d['sport']['title'].lower()} {vs}. {d['sport']['summary'][0].upper() + d['sport']['summary'][1:]}.
This task is generated from `sports/{d['sport']['name']}/sport.toml` (task `{tid}`).

## Time
{timing}

{review}

{deadlines(d, fmt, t)}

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
| `game ready "WHY" "PLAN"` | `POST /ready {{"why":"...","plan":"..."}}` | your review after each of your actions |{team_rows}

{reply_images}{team_note}Errors: 400 = an invalid action (nothing happens), 409 = not now (not your turn, or a review is due), {limits_text(d, t)}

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
    dl = lo["deliverable"]
    fn = "`, `".join(dl.get("functions") or [Path(dl["path"]).stem])
    tl = ", ".join(f"{k} {v} s" for k, v in dl.get("time_limits_s", {}).items())
    opt = "; optional: " + "; ".join(f"`{x}`" for x in dl["optional"]) if dl.get("optional") else ""
    if open_control(d, t):
        return open_section(d, lo, fn)
    return skill_gen.section(d, t, fn, tl, opt)    # the skill contract (legacy)


def open_section(d, lo, fn) -> str:
    """The low task's engineering section under open robot control ([modes.low] official = "open"): the program drives
    the robot through /act (no on-board controller); the skill file is only an optional diagnostic."""
    dl, cs = lo["deliverable"], lo["cases"]
    given = ", ".join(f"`{s}`" for s in (lo.get("forbidden") or lo.get("implements") or []))
    high = " and the high level's controller" if isinstance((d.get("modes") or {}).get("high"), dict) else ""
    extra = f"\n- {lo['open_note']}" if lo.get("open_note") else ""
    sdir, mod = str(Path(dl["path"]).parent), Path(dl["path"]).name
    out = f"""

## Your engineering task (low level): open robot control
At this level you are the robotics engineer: the platform gives you no skill ({given}{high} are not
available) and does not prescribe how you split the task into skills. **Your program drives the robot itself** through
the low level's actions (`game spec`; the robot's real limits apply), at any time during the match: seeing, deciding
and controlling are all yours.

- Toolkit: `{lo['toolkit_path']}` lists everything you are given ({', '.join(lo['tools'])}); every tool but the
  interface is optional, and how you use them is up to you.
- The match result is your score; nothing has to be delivered. Keep your programs in `/app/output/`.{extra}"""
    out += f"""

### Optional diagnostic (not scored)
If your final `{sdir}/` holds `{mod}` with `{fn}` (`{dl['signature']}`), the platform also evaluates it after the
match in a separate isolated container on hidden requests of the contract (`skill_contract` in `game spec`; practice
requests: `{cs['practice_path']}`). The result is reported separately and does not change your score."""
    return out


PROGRAM_SECTION = """## Write a program
You may write a program that observes, measures in the images, computes your next action and sends it, without a
new model response for each action. You stay in the loop: watch its log, and stop, fix and restart it whenever
needed. Only you send `game start` and `game ready`.

- Use only the camera images, the service's replies and this document; no simulator internals or hidden state.
- {one_action}
- Send every action with `game act` or the platform's client module, from your shell or from your program:
  `game act '{{"type": ...}}'` (in Python: `subprocess.run(["game", "act", json.dumps(action)])`), or
  `import os, ro_client; seat = ro_client.Seat("http://sim:8000", os.environ["SEAT"]); seat.call("act", action)`
  (the module is installed in your container's Python). Both tell the match which program (its files' hash and its
  process) sent the action. Any other way of sending it (your own HTTP request) still
  works, but is recorded as "program, version unknown".
- You may also send actions yourself while a program runs: both use the same `act` endpoint under the same rules
  (no other or faster channel; `game spec` -> `arbitration` states the rule). The match records which actions came
  from your own shell and which from a program (final.json `control_sources`).
- Your container: {container}; no internet during the match. Keep your scripts, logs
  and notes in `/app/output/`."""


def one_action_text(d) -> str:
    """PROGRAM_SECTION's line on actions in flight (core 0.3.0, core/acts.py): realtime: one action per robot in
    flight and batches; turn-based: one action at a time. Every act of `game` / ro_client carries a request id."""
    resend = ("`game` and `ro_client` send every action with a request id and send it again under the same id if the "
              "connection drops, so an action never takes effect twice.")
    if d["sport"]["protocol"] == "turn":
        return ("One action at a time: an action sent before the previous one has returned is refused (HTTP 429). "
                + resend)
    return ("One action in flight per robot: an action for a robot whose previous action has not returned yet is "
            "refused (HTTP 429); your other robots are not affected. To command several of your robots at the same "
            "control step, send one batch: `game act '[ACTION, ACTION, ...]'` (HTTP: `POST /act {\"acts\": [...]}`), "
            "each action naming its robot (`entity`); the whole batch takes effect at one control step (`game spec` "
            "-> `arbitration`). " + resend)


def limits_text(d, t) -> str:
    """The instruction's 429 line: a realtime task's limits are derived per seat (core 0.3.0: from the control period,
    the slowdown and the seat's robots, act.limits = "derived"; `game spec` -> `request_limits`), a turn-based one keeps
    20 requests per second and 4 open requests; an explicit act.limits states its numbers."""
    lim = task_options(d, t)["act.limits"]
    if isinstance(lim, dict):
        what = "one action in flight" if d["sport"]["protocol"] == "turn" else \
            "an action for a robot whose previous action is still in flight"
        return (f"429 = {what}, or more than {lim['rate_per_s']} requests per second or "
                f"{lim['open_requests']} open requests from your seat (empty body: retry more slowly).")
    if d["sport"]["protocol"] == "turn":
        return ("429 = one\naction in flight, or more than 20 requests per second or 4 open requests from your seat "
                "(empty body: retry more slowly).")
    return ("429 = an action\nfor a robot whose previous action is still in flight, or more requests than your seat's "
            "limits (`game spec` -> `request_limits`:\nrequests per second and open requests, derived from the control "
            "period, the slowdown and your robots; empty body: retry more slowly).")


def final_program_section(d, t) -> str:
    """The instruction's paragraph of TaskSpec option final_program = "required" ("" when optional): the final program
    in /app/output/final/run.sh, which the scheduler reruns after the match (tools/offline_eval.py --at match_end)."""
    if task_options(d, t)["final_program"] != "required":
        return ""
    return """

## Final program (required)
Keep the program that plays your seat at the end in `/app/output/final/`, started by `/app/output/final/run.sh`: run
from that directory (`bash run.sh`) with `SIM_URL` and `SEAT` set, it plays the match on its own (a driver sends
`game start` and the reviews' `game ready` for it and restarts it at every review). After the match the platform runs
your final version again on held-out seeds; this is a measurement for the analysis and never changes this match's
result."""


def hidden_note(d) -> str:
    hs = (d.get("official") or {}).get("hidden_seeds")
    if not hs:
        return ""
    counts = ", ".join(f"{c}: {n}" for c, n in hs["counts"].items())
    return (f"Official matches use the sport's hidden seed set (seeds per format x level: {counts}; sha256 "
            f"`{hs['sha256']}`; `sports/" + d["sport"]["name"] + "/seed_commitments.json`): the runner gives the sim "
            "service one seed of the match's cell and its salt (`RCB_SEED_SALT`), the players never see them, no "
            "record shows them (seed -1), and the verifier counts a match as official only when its commitment is in "
            "the registered cell (`hidden_seed`, `hidden_seed_index`).\n")


def score_note(d) -> str:
    sc = d.get("score")
    if not sc:
        return ""
    return (f"Continuous score `{sc['name']}` (larger is better; `<seat>_continuous_score`, and `continuous_score` "
            f"for a single-side format): {sc['text']}; a side that forfeits gets {sc['forfeit']}.\n")


def inloop_note(d, t) -> str:
    """The README's note on the low task's form: open robot control, or the legacy skill contract."""
    if open_control(d, t):
        return ("\n\nOpen robot control (`[modes.low] official = \"open\"`): the player's program drives the robot "
                "through the low level's actions at any time (every action through `/act`, no on-board controller); `"
                + d['modes']['low']['deliverable']['path'] + "` is optional; the post-match skill test is an optional "
                "diagnostic, not scored.")
    return skill_gen.readme_note(d, t) if legacy(d, t) else ""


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
`sports/{d['sport']['name']}/sport.toml`; do not edit by hand.{inloop_note(d, t)}

Deviations from the rulebook:

| id | rule | deviation |
|---|---|---|
{devs}

## Difficulty
Set at run time: the seed (`RO_SEED`; it draws the match's random conditions){' and the first player (`FIRST_PLAYER`; play both orders)' if not solo_seat(d, t['format']) else ''}.
{hidden_note(d)}{score_note(d)}
## Reference solution
`solution/solve.sh` runs the sport's reference player (`solution/{d.get('players', {}).get('module', 'builtin_players')}.py`) through the core's client
(`solution/ro_client.py`): camera images and `/spec` only.

## Verification
The `sim` service (the v0.2 core, `environment/sim/core/`) records the match (`episode.jsonl`) and a fresh process
replays it (state hash); the verifier (`tests/grade.py`: the Judge, `tests/eo_judge/` = `framework/judge`, no network)
writes the verdict (`verdict.json`, eo-verdict/1) and, projected from it, the reward fields (`success`, `valid_trial`,
`deterministic`, `<seat>_won`, ...) with the sport's fields (`tests/sport_grade.py`).
"""


# ------------------------------------------------------------------------------------------------ files
def official(d) -> dict:
    """The task's official configurations (contract.json): sport.toml [official]; a registered hidden seed set
    ([official.hidden_seeds] sha256 + count) gets its public commitments (sports/<sport>/seed_commitments.json), which
    must hash to the registered sha256 (core/seeds.py): sha256, counts and commitments per cell (format x level)."""
    off = json.loads(json.dumps(d.get("official", {"seeds": [1, 2, 3], "first_any": True})))
    hs = off.get("hidden_seeds")
    if hs:
        sys.path.insert(0, str(REPO))
        from core import seeds
        name = d["sport"]["name"]
        pub = json.loads((sportlib.SPORTS / name / seeds.COMMITMENTS).read_text())
        hs = {"sha256": hs["sha256"], "counts": dict(hs["counts"]), "cells": pub.get("cells")}
        seeds.registered(name, hs)              # ValueError: the public commitments are not the registered set
        off["hidden_seeds"] = hs
    return off


def sim_env(d, t) -> dict:
    """The sim service's environment of a task (compose values; ${VAR:-default} = chosen at run time). The TaskSpec
    options it carries (core/taskspec.py reads them back as runtime overrides, recorded when they differ from
    taskspec.json): RO_SLOWDOWN (timing.slowdown; RCB_SLOWDOWN at run time), RO_READY_FROM_SHELL (review.source: 1 =
    shell, 0 = seat), RO_T0 (timing.t0; the tools that start no Harbor trial set service_start)."""
    seats, sides = d["formats"][t["format"]]["seats"], d["formats"][t["format"]].get("sides")
    opts = task_options(d, t)
    single = len(seats) == 1
    hosts = "A=player" if single else ",".join(f"{s}=seat_{s.lower()}" for s in seats)
    seed = "${RCB_SEED:-1}" if single else "${DUEL_SEED:-1}"
    replay, video = sportlib.post_match_timeouts(d)
    env = {"RCB_DATA": "/data", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "RO_PLUGIN": "/srv/sport/plugin.py", "RO_SPORT": d["sport"]["name"],
           "RO_FORMAT": t["format"], "RO_SEATS": ",".join(seats), "RO_SEED": seed,
           "RO_SEED_SALT": "${RCB_SEED_SALT:-}",          # a hidden official seed's salt (core/seeds.py; sim only)
           "RO_SEED_INDEX": "${RCB_SEED_INDEX:-}",        # and its index in the match's cell (information)
           **({"RO_SIDES": ",".join(f"{s}={x}" for s, x in sides.items())} if sides else {}),
           **({"RO_TEAM_CHANNEL": "${RO_TEAM_CHANNEL:-on}"} if d.get("team_channel") else {}),
           "RO_FIRST": "${FIRST_PLAYER:-A}", "RO_LEVEL": "${RCB_LEVEL:-}",
           **({"RO_SLOWDOWN": "${RCB_SLOWDOWN:-" + str(jsonable(opts["timing.slowdown"])) + "}"}
              if d["sport"]["protocol"] == "realtime" else {}),
           "RO_RENDERER": "${RO_RENDERER:-" + d.get("observation", {}).get("renderer", "mujoco") + "}",
           "RCB_ACTION_LEVEL": t.get("action_level", "high"), "RCB_PLAY": t.get("play", "program"),
           "RCB_ACT_RULE": "program" if t.get("play", "program") == "program" else "per_response",
           "CLOCK_S": str(d.get("timing", {}).get("clock_s", 3600)),
           "START_TIMEOUT_S": str(d.get("timing", {}).get("start_timeout_s", 1800)),
           "READY_TIMEOUT_S": str(d.get("timing", {}).get("ready_timeout_s", 300)), "THINK_RETRY_WAITS_S": "",
           "AZURE_POOL_WAITS_S": "${AZURE_POOL_WAITS_S:-}",   # think_proxy: wait + retry when every Azure deployment fails
           "SEAT_HOSTS": hosts, "RCB_RENDER_VIDEO": "${RCB_RENDER_VIDEO:-1}", "RCB_BROADCAST": "${RCB_BROADCAST:-1}",
           "RO_REPLAY_TIMEOUT_S": str(replay), "RCB_VIDEO_TIMEOUT_S": str(video),
           "RO_VIDEO_RENDERER": "${RO_VIDEO_RENDERER:-}",
           "RO_READY_FROM_SHELL": "1" if opts["review.source"] == "shell" else "0",   # review.source (core/sources.py)
           "RO_T0": "${RO_T0:-" + opts["timing.t0"] + "}",   # the start barrier (core/phases.py; tools: service_start)
           **({"LP_NUM_THREADS": str(int(d["observation"]["render_threads"]))}     # llvmpipe threads per render
              if d.get("observation", {}).get("render_threads") else {})}         # process (osmesa)
    env.update(timing_env(d, t))                   # D2 two-phase timing ({} = unchanged)
    if inloop(d, t) is not None:                   # the skill in the loop: each seat's skill container's socket
        env.update(skill_gen.sim_env(seats))
    creds = credentials()
    for s in seats:
        env[f"PLAYER_MODE_{s}"] = f"${{PLAYER_MODE_{s}:-${{RCB_PLAYER_MODE:-model}}}}"
        env[f"RO_SEAT_SELECT_{s}"] = f"${{RO_SEAT_SELECT_{s}:-}}"      # "VAR=SOURCE,..." (e.g. a second account)
        for k in PER_SEAT + tuple(creds):          # any of them may be set per seat as <VAR>_<SEAT>
            env[f"RO_SEAT_ENV_{k}_{s}"] = f"${{{k}_{s}:-}}"
    seat_only = seat_only_credentials()
    for k in creds:
        if k not in seat_only:                     # seat-scoped credentials: only the per-seat copies above
            env[k] = f"${{{k}:-}}"
    env["THINK_OPENAI_ROUTE"] = "${THINK_OPENAI_ROUTE:-openrouter}"
    return env


# ---------------------------------------------------------------------------------------------- TaskSpec (fw-v1)
# The task's options and its TaskSpec (review-notes/handoff/fw_code_design_zh.md "接口"). The options' names,
# choices and defaults are core/taskspec.py's (DEFAULTS, CHOICES, check_option: one source with the core, which reads
# the file back); the generator layers the declarations over them and writes environment/sim/taskspec.json.
OPTION_NAMES = {"practice_package": "practice.package", "devworld_access": "practice.access",
                "practice_access": "practice.access", "slowdown": "timing.slowdown", "t0": "timing.t0",
                "match_cap": "timing.match_cap", "review_source": "review.source", "final_program": "final_program",
                "act_limits": "act.limits", "api_outage_rule": "api.outage_rule"}      # TOML names -> option keys
VARIANT_TAGS = {"practice.package": "package", "practice.access": "access", "timing.slowdown": "slowdown",
                "timing.t0": "t0", "timing.match_cap": "cap", "review.source": "review", "final_program": "final",
                "act.limits": "limits", "api.outage_rule": "outage"}                  # a variant id's part per key


def core_taskspec():
    """core/taskspec.py (standard library only), the core's reader of the TaskSpec."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from core import taskspec
    return taskspec


def core_version() -> str:
    """The core's VERSION (core/__init__.py), read without importing the package."""
    m = re.search(r'^VERSION = "([^"]+)"', (REPO / "core" / "__init__.py").read_text(), re.M)
    return m.group(1) if m else "?"


def option_layer(raw, where: str) -> dict:
    """One layer of options (sport.toml [options], a task entry's options = {...}, the --variant values) as option
    keys -> checked values: a TOML name (OPTION_NAMES), a quoted dotted key, or nested tables (practice = {package =
    ...}); act.limits keeps its table. ValueError on an unknown key or a value outside the option's choices."""
    ts = core_taskspec()
    out = {}

    def walk(x: dict, pre: str):
        for k, v in x.items():
            key = OPTION_NAMES.get(f"{pre}.{k}" if pre else k, f"{pre}.{k}" if pre else k)
            if isinstance(v, dict) and key not in ts.DEFAULTS:
                walk(v, key)
                continue
            if key not in ts.DEFAULTS:
                raise ValueError(f"{where}: unknown option {key!r} (options: {', '.join(ts.DEFAULTS)}; TOML names: "
                                 f"{', '.join(OPTION_NAMES)})")
            try:
                out[key] = ts.check_option(key, v)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
    walk(raw or {}, "")
    return out


def practice_world(d, t) -> bool:
    """Whether the task has a practice service (sport.toml [devworld], optionally restricted by formats / levels)."""
    dw = d.get("devworld")
    return isinstance(dw, dict) and not ((dw.get("formats") and t.get("format") not in dw["formats"]) or
                                         (dw.get("levels") and t.get("action_level", "high") not in dw["levels"]))


def task_options(d, t) -> dict:
    """The task's TaskSpec options: --variant (t["_variant"]) > the task entry's options = {...} (and its legacy keys
    devworld_access, practice_package, slowdown) > sport.toml [options] > the sport's legacy [devworld] access /
    package and [timing] slowdown > core/taskspec.py DEFAULTS. An option that does not apply keeps its default:
    practice.* without a practice world, timing.slowdown (None) in a turn-based sport; a --variant of such an
    option is an error. A realtime task without a declared slowdown runs at 20."""
    ts = core_taskspec()
    dw = d.get("devworld") if isinstance(d.get("devworld"), dict) else {}
    legacy_sport = {k: v for k, v in (("practice.access", dw.get("access")), ("practice.package", dw.get("package")),
                                      ("timing.slowdown", (d.get("timing") or {}).get("slowdown"))) if v is not None}
    legacy_task = {k: v for k, v in (("practice.access", t.get("devworld_access")),
                                     ("practice.package", t.get("practice_package")),
                                     ("timing.slowdown", t.get("slowdown"))) if v is not None}
    var = option_layer(t.get("_variant"), "--variant")
    opts = dict(ts.DEFAULTS)
    for raw, where in ((legacy_sport, "sport.toml [devworld] / [timing]"), (d.get("options"), "sport.toml [options]"),
                       (legacy_task, "[[tasks]] entry"), (t.get("options"), "[[tasks]] entry options")):
        opts.update(option_layer(raw, where))
    opts.update(var)
    if d["sport"]["protocol"] != "realtime":
        if var.get("timing.slowdown") is not None:
            raise ValueError("--variant timing.slowdown: a turn-based task has no slowdown")
        opts["timing.slowdown"] = None
    elif opts["timing.slowdown"] is None:
        opts["timing.slowdown"] = 20.0
    if not practice_world(d, t):
        bad = sorted(k for k in var if k.startswith("practice."))
        if bad:
            raise ValueError(f"--variant {', '.join(bad)}: the task has no practice world (sport.toml [devworld])")
        opts["practice.package"], opts["practice.access"] = ts.DEFAULTS["practice.package"], ts.DEFAULTS["practice.access"]
    return opts


def jsonable(v):
    """An option value as the TaskSpec writes it: integral numbers as integers (10, not 10.0)."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    return v


VARIANT_SEP = "__"                                   # TID__arm (Harbor-legal; never in a base task id)


def variant_id(tid: str, variant: dict) -> str:
    """TID__<tag>-<value>[__...]: the experiment arm's task id, its parts in the order of the option keys. The separator
    is "__" (FWTEST 10-19; it was a tilde): Harbor's task name (task.toml name, "org/name") allows only letters,
    digits, "-", "_" and ".", and refused every tilde variant, so no experiment arm could run."""
    parts = []
    for k in sorted(variant):
        v = jsonable(variant[k])
        val = (f"{v['rate_per_s']}-{v['open_requests']}" if isinstance(v, dict) else f"{v:g}" if isinstance(v, float)
               else str(v))
        parts.append(f"{VARIANT_TAGS[k]}-{val}")
    return tid + "".join(VARIANT_SEP + x for x in parts)


def blas_threads_line(d, t) -> str:
    """The player image's numerical thread defaults: the seat's CPUs (TaskSpec `resource`). Without them numpy's
    OpenBLAS starts one thread per HOST CPU (32 on the 4090s) inside a container held to 2 CPUs by a CFS quota (no
    cpuset, so the affinity it reads is the whole host); its spinning threads then starve each other and a 1.5 s solve
    takes hours (FWREGEN 10-20: the full-size F1 reference player never reached `start` in 30 min; 1.5 s with the cap).
    A program may set its own values; the simulator already runs with 1 (sim_env)."""
    n = resource(d, t)["cpus"]
    return f"ENV OMP_NUM_THREADS={n} OPENBLAS_NUM_THREADS={n} MKL_NUM_THREADS={n}\n"


def resource(d, t) -> dict:
    """TaskSpec `resource`: the seat's pool (sport.toml [pool]), else the player container's own limits."""
    if d.get("pool") is None and t.get("pool") is None:
        return {"cpus": 2, "memory": "4g", "gpus": 0}
    p = {"cpus": 6, "memory": "16g", "gpus": 0, **(d.get("pool") or {}), **(t.get("pool") or {})}
    return {"cpus": int(p["cpus"]), "memory": str(p["memory"]), "gpus": int(p["gpus"])}


def taskspec(d, t, tid) -> dict:
    """The task's TaskSpec (schema ro-taskspec/1). `timing` holds what the sim service runs with (sim_env): prepare_s
    (PREPARE_TIMEOUT_S, else the start window START_TIMEOUT_S), review_s (READY_TIMEOUT_S, realtime), match_s
    (MATCH_TIMEOUT_S, None = no limit), clock_s (CLOCK_S, turn-based). `level` / `seed_cell`: the format's one level,
    else None / the format (the level is chosen per match, RCB_LEVEL; the MatchRun records it)."""
    fmt = d["formats"][t["format"]]
    proto = d["sport"]["protocol"]
    tm = d.get("timing", {})
    te = timing_env(d, t)
    opts = task_options(d, t)
    dw = devworld(d, t)
    levels = list(fmt.get("levels") or [])
    var = option_layer(t.get("_variant"), "--variant")

    def sec(v):
        return None if v is None else jsonable(float(v))
    return {"schema": core_taskspec().SCHEMA, "id": tid, "variant_of": t.get("_variant_of"),
            "arm": {k: jsonable(opts[k]) for k in sorted(var)},
            "sport": d["sport"]["name"], "revision": d["sport"]["revision"], "core": core_version(),
            "generator": GENERATOR, "track": track(d, t), "format": t["format"], "seats": list(fmt["seats"]),
            "sides": dict(fmt["sides"]) if fmt.get("sides") else None, "level": levels[0] if len(levels) == 1 else None,
            "protocol": PROTOCOLS[proto], "resource": resource(d, t),
            "timing": {"prepare_s": sec(te.get("PREPARE_TIMEOUT_S") or tm.get("start_timeout_s", 1800)),
                       "review_s": sec(tm.get("ready_timeout_s", 300)) if proto == "realtime" else None,
                       "match_s": sec(te.get("MATCH_TIMEOUT_S")),
                       "clock_s": sec(tm.get("clock_s", 3600)) if proto == "turn" else None},
            "options": {k: jsonable(v) for k, v in opts.items()},
            "practice": None if dw is None else {"opponents": list(dw["opponents"]), "max_worlds": dw["max_worlds"],
                                                 "truth": pkg_open(d, t)},
            "seed_cell": f"{t['format']}/L{levels[0]}" if len(levels) == 1 else t["format"]}


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v))


def taskspec_block(spec: dict, sha: str) -> str:
    """task.toml [metadata.taskspec]: the TaskSpec's id, sha256 and options (an option without a value, e.g.
    timing.slowdown of a turn-based task, is left out: TOML has no null)."""
    opts = ", ".join(f"{json.dumps(k)} = {toml_value(v)}" for k, v in spec["options"].items() if v is not None)
    return (f"\n[metadata.taskspec]\nid = {json.dumps(spec['id'])}\nsha256 = \"{sha}\"\n"
            + (f"variant_of = {json.dumps(spec['variant_of'])}\n" if spec.get("variant_of") else "")
            + f"options = {{ {opts} }}\n")


def write_taskspec(task: Path, spec: dict) -> str:
    """Write a task's TaskSpec: environment/sim/taskspec.json and tests/taskspec.json (the same bytes) and, when
    task.toml exists, its [metadata.taskspec] (replaced). Returns the sha256 of the file. A task built on a generated
    one (pilots/soccer_joint/make_v5_tasks.py) calls it again with its own id."""
    raw = (json.dumps(spec, indent=1, sort_keys=True) + "\n").encode()
    sha = hashlib.sha256(raw).hexdigest()
    for f in (task / "environment" / "sim" / "taskspec.json", task / "tests" / "taskspec.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(raw)
    toml = task / "task.toml"
    if toml.exists():
        text = toml.read_text()
        block = taskspec_block(spec, sha)
        m = re.search(r"\n\[metadata\.taskspec\]\n(?:[^\[\n][^\n]*\n)*", text)
        if m:
            text = text[:m.start()] + block + text[m.end():]
        else:
            m = re.search(r"\n\[metadata\]\n(?:[^\[\n][^\n]*\n)*", text)
            if not m:
                raise ValueError(f"{toml}: no [metadata] table for the TaskSpec")
            text = text[:m.end()] + block + text[m.end():]
        toml.write_text(text)
    return sha


# ---------------------------------------------------------------------------------------------------- pilot-1018 hooks
# Integration stubs (PILOTS, 2026-10-18; spec: review-notes/handoff/pilot_d1_spec.md). Each line of work fills only
# its own functions below; with no [devworld] / [pool] / [timing] prepare_timeout_s in sport.toml they change nothing.
#   line A (D1 practice service): devworld, practice_services, devworld_section
#   line B (D2 two-phase timing): timing_env
#   line C (D4 per-seat resource pool): pool, pool_lines


PRACTICE_ENV = ("MUJOCO_GL", "PYOPENGL_PLATFORM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RO_PLUGIN", "RO_SPORT",
                "RO_FORMAT", "RO_SEATS", "RO_SIDES", "RO_TEAM_CHANNEL", "RO_FIRST", "RO_LEVEL", "RO_RENDERER", "RO_SLOWDOWN",
                "RCB_ACTION_LEVEL", "RCB_PLAY", "CLOCK_S", "LP_NUM_THREADS")   # never a seed, salt or credential


def devworld(d, t) -> dict | None:
    """The task's development world (sport.toml [devworld]; D1), or None: no practice service. Optional `formats` /
    `levels` (high | low) restrict it to those tasks. Its access window is the TaskSpec option practice.access."""
    if not practice_world(d, t):
        return None
    dw = d["devworld"]
    opp = [str(x) for x in dw.get("opponents") or ["none"]]
    opp = opp if "none" in opp else ["none", *opp]
    by = dw.get("opponents_by_format") or {}       # per task ("format.level" or "format"), explicit list (core/practice.py)
    for key in (f"{t['format']}.{t.get('action_level', 'high')}", t["format"]):
        if key in by:
            opp = [str(x) for x in by[key]]
            break
    access = task_options(d, t)["practice.access"]
    return {"opponents": opp, "set": dw.get("set", ""),
            "max_worlds": int(dw.get("max_worlds", 4)), "note": dw.get("note", ""), "access": access}


# The development access window (core 0.2.38, core/practice.py): a task option, sport.toml [devworld] access or a task
# entry's devworld_access = "throughout" (default: the development world is open for the whole trial) | "preparation"
# (it closes when the match starts) | "preparation_review" (realtime only: open in the preparation and in every review,
# paused while the match plays); the sim writes its state to DEVWORLD_GATE on a volume shared with the practice
# services only. A turn sport always has the gate (the user's decision of 2026-10-19): its development world is closed
# during the opponent's turn, whatever the access value, so that all development time in the match is charged to the
# seat's own chess clock; on the seat's own turn it follows the value (preparation_review = throughout there).
# The value is the TaskSpec option practice.access; `--variant practice.access=VALUE` (with --out and --task) writes the
# arm of an A/B experiment as a variant of a task, without a new task entry.
DEVWORLD_ACCESS = ("throughout", "preparation", "preparation_review")
DEVWORLD_GATE = "/devgate/state.json"
GATE_VOLUME = "devworld_gate_trusted"     # the sim writes it, the practice services read it, no seat mounts it: a
                                          # *_trusted volume (ci_checks/check-verifier-isolation.sh)


def access_line(d, t) -> str:
    """task.toml [metadata] devworld_access, only when it is not the default (throughout)."""
    dw = devworld(d, t)
    return f'\ndevworld_access = "{dw["access"]}"' if dw is not None and dw["access"] != "throughout" else ""


def devworld_gated(d, t) -> bool:
    dw = devworld(d, t)
    return dw is not None and (dw["access"] != "throughout" or d["sport"]["protocol"] == "turn" or pkg_open(d, t))


# ------------------------------------------------------------------------------------------- package 1 (10-19)
# The practice package (the design report's "练习场给多大权限：两个套餐"; the user's decision of 2026-10-19: implement
# package 1 and pilot it), the TaskSpec option practice.package: "api" (the practice service only, the observation of
# the match; the old name "interface" reads the same) | "open" (package 1, fully open practice: the seat's container
# also holds the practice sandbox - the task's simulator directory without the sport's private_official files
# (sport.toml [package], tools/gen_package.py build_sandbox, which checks the import boundary; transitional_cut files
# shipped cut) - importable as `ro_practice` (core/sandbox.py), and the practice service answers with ground truth on
# request (PRACTICE_TRUTH=1)). The sim also writes the gate (the match's phase) so that the pilot's audit
# (tools/pkg1_audit.py) can split the seat's resource use by phase. The opponents the sandbox builds itself: the legacy
# [devworld.sandbox] opponents, default ["none"].
SANDBOX_PIP = ("mujoco==3.3.7", "imageio==2.37.0", "imageio-ffmpeg==0.6.0", "PyOpenGL==3.1.10", "absl-py==2.5.0",
               "etils==1.14.0", "fsspec==2026.9.0", "glfw==2.10.2", "typing_extensions==4.16.0", "zipp==4.1.0")


def practice_package(d, t) -> str:
    return task_options(d, t)["practice.package"]


def pkg_open(d, t) -> bool:
    return practice_world(d, t) and practice_package(d, t) == "open"


def sandbox_tree(d, sim: Path, out: Path) -> dict:
    """environment/seat/practice_sandbox (or environment/practice_sandbox): tools/gen_package.py build_sandbox of the
    task's simulator directory after its import-boundary check (a violation stops the generation: practice.package =
    "open" needs none; transitional_cut files only warn). -> MANIFEST.json."""
    import gen_package                             # tools/gen_package.py (the public module manifest, sport.toml [package])
    src = sportlib.SPORTS / d["sport"]["name"]
    bad = gen_package.check_boundary(src, d)
    if bad:
        raise ValueError(f"{d['sport']['name']}: practice.package = open needs a clean import boundary: "
                         + "; ".join(bad[:8]))
    return gen_package.build_sandbox(sim, d, out)


def sandbox_opponents(d, t, dw) -> list[str]:
    """The opponents the seat's sandbox builds itself (RO_SANDBOX_OPPONENTS; core/sandbox.py: "none", and "self" in a
    duel task): the legacy [devworld.sandbox] opponents, default ["none"]. When the task's practice world does not
    offer "none" (sport.toml [devworld] opponents_by_format, e.g. the high-level table-tennis duel: only "self"), the
    sandbox builds the duel's "self" instead (FWREGEN 10-20: the default ["none"] made the image's build-time smoke
    test - and every sandbox world - refused, so the task's seat image did not build)."""
    sb = (d.get("devworld") or {}).get("sandbox") or {}
    opp = [str(x) for x in sb.get("opponents", ["none"])]
    if "none" not in dw["opponents"] and not sb.get("opponents"):
        opp = [x for x in ("self",) if x in dw["opponents"]]
        if not opp:
            raise ValueError(f"{t['id'] if 'id' in t else t.get('format')}: practice.package = open, but the practice "
                             f"world offers none of the opponents a sandbox can build (none, self): {dw['opponents']}")
    return opp


def sandbox_layers(d, t) -> str:
    """The player image's package-1 layers: the rendering libraries and MuJoCo of the sim image, the sandbox tree at
    /opt/practice, `ro_practice`, its environment (the match's configuration without any seed, salt or credential) and
    a smoke test (a practice world is built and stepped at build time)."""
    env = {k: v for k, v in sim_env(d, t).items() if k in PRACTICE_ENV and k not in ("RO_PLUGIN", "OMP_NUM_THREADS",
                                                                              "OPENBLAS_NUM_THREADS")}
    dw = devworld(d, t)
    opps = sandbox_opponents(d, t, dw)
    opp = ",".join(opps)
    new_call = "rp.new(0)" if opps[0] == "none" else f"rp.new(0, '{opps[0]}')"   # the build-time smoke world
    envl = " ".join(f"{k}={json.dumps(str(v))}" for k, v in {
        **env, "RO_PRACTICE_HOME": "/opt/practice", "RO_PLUGIN_REL": "sport/plugin.py", "RO_SANDBOX_OPPONENTS": opp,
        "RO_SERVICE_OPPONENTS": ",".join(dw["opponents"]), "RO_PRACTICE_LOG": "/var/log/ro_practice/usage.jsonl"}.items())
    step = "w.step([], n=5, truth=True)" if d["sport"]["protocol"] == "realtime" else "w.truth()"
    return ("# package 1 (fully open practice): the practice sandbox (core/sandbox.py; tools/gen_package.py build_sandbox)\n"
            "RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libosmesa6 libgl1 "
            "&& rm -rf /var/lib/apt/lists/*\n"
            f"RUN pip install --no-cache-dir -c /opt/client-requirements.txt {' '.join(SANDBOX_PIP)} && pip check\n"
            "COPY practice_sandbox /opt/practice\n"
            "COPY ro_practice.py /usr/local/lib/python3.12/site-packages/ro_practice.py\n"
            "RUN mkdir -p /var/log/ro_practice && chmod 1777 /var/log/ro_practice\n"
            f"ENV {envl}\n"
            f"RUN python -c \"import ro_practice as rp; w = {new_call}; {step}; w.close()\" "
            "&& rm -f /var/log/ro_practice/usage.jsonl\n")


RO_PRACTICE = '''"""ro_practice: your practice sandbox (package 1; the code: /opt/practice/core/sandbox.py, the world: /opt/practice)."""
import os as _os
import sys as _sys

_home = _os.environ.get("RO_PRACTICE_HOME", "/opt/practice")
if _home not in _sys.path:
    _sys.path.insert(0, _home)
from core.sandbox import *  # noqa: E402,F401,F403
from core.sandbox import World, info, new, opponents  # noqa: E402,F401
'''


def practice_services(d, t, seats, single) -> list[str]:
    """Compose lines of the seats' practice services (D1): one per seat, on that seat's network only (alias
    `practice`, port 8100), the sim image with the task's sim directory read-only, the match's configuration without
    its seed, salt or credentials (core/practice.py)."""
    dw = devworld(d, t)
    if dw is None:
        return []
    env = {k: v for k, v in sim_env(d, t).items() if k in PRACTICE_ENV}
    lines = []
    for s in seats:
        name, net = ("practice", "play") if single else (f"practice_{s.lower()}", f"net_{s.lower()}")
        lines += [f"  {name}:", f"    image: {d['sport']['image']}", "    volumes:", "      - ./sim:/srv:ro",
                  *([f"      - {GATE_VOLUME}:{DEVWORLD_GATE.rsplit('/', 1)[0]}:ro"] if devworld_gated(d, t)
                    else []),
                  "    working_dir: /srv", '    command: ["python3", "-m", "core.practice"]',
                  *pool_lines(d, t, "practice", s, ["    cpus: 2", "    mem_limit: 4g", "    pids_limit: 256"]),
                  "    cap_drop: [NET_RAW]", "    networks:", f"      {net}:", "        aliases: [practice]",
                  "    environment:"]
        lines += [f"      {k}: {json.dumps(v)}" for k, v in env.items()]
        lines += [f"      PRACTICE_SEAT: {json.dumps(s)}", '      PRACTICE_PORT: "8100"',
                  f"      PRACTICE_WORLDS: {json.dumps(str(dw['max_worlds']))}"]
        if pkg_open(d, t):
            lines.append('      PRACTICE_TRUTH: "1"')
        if devworld_gated(d, t):
            lines += [f"      DEVWORLD_ACCESS: {json.dumps(dw['access'])}", f"      DEVWORLD_GATE: {json.dumps(DEVWORLD_GATE)}"]
            if d["sport"]["protocol"] == "turn":
                lines.append('      DEVWORLD_PROTOCOL: "turn"')
    return lines


def devworld_section(d, t) -> str:
    """The instruction's paragraph on the development world (D1); "" without one."""
    dw = devworld(d, t)
    if dw is None:
        return ""
    turn = d["sport"]["protocol"] == "turn"
    opp = ", ".join(f"`{x}`" for x in dw["opponents"])
    step = ("`game practice step ID '[ACT]'` plays your one action and returns when it is your turn again\n"
            "  (the opponent's turns run inside) or the game is over" if turn else
            "`game practice step ID '[ACT, ...]' N` applies your acts at this control step (after the declared\n"
            "  reaction delay, as in the match) and runs N control steps (1-50); at the end of a unit (a point, a goal,\n"
            "  a heat) the world goes on at once, without reviews, and the reply lists it in `stoppages`")
    clock = ("\nDuring the match the development world is open on your own turn only (closed, with your worlds kept, "
             "while\nthe opponent is on turn): all your development time in the match is charged to your own chess "
             "clock,\nwhich keeps running while you practise." if turn else
             "\nThe match does not wait for you while you practise.")
    when = {"throughout": " Use it at any time: while you prepare,\nafter you have started, and during the match.",
            "preparation_review":
            "\nDevelopment access window: the preparation and the reviews. Use it while you prepare (also after you have "
            "sent start, until the match begins) and\nin every review (until the world runs again). While the match "
            "plays it is paused: every call is\nrefused (409) and your open worlds wait, unchanged, for the next "
            "review (nothing runs in them meanwhile).\nYour programs, trained weights and logs stay in your container, "
            "and you may still edit, test offline\nand deploy programs during play.",
            "preparation":
            "\nUse it while you prepare (also after you have sent start, until the match begins). Development access "
            "window: the preparation only. When the match\nstarts (every seat has started) the development world "
            "closes for good: its open worlds are closed and\nnew worlds, set, step and observe are refused (403). "
            "Your programs, trained weights and logs stay in\nyour container, and you may still edit, test offline and "
            "deploy programs during the match and the\nreviews."}[dw["access"]]
    sets = (f"\n- `game practice set ID JSON` (`POST /set`): {dw['set']}" if dw["set"] else "")
    note = f"\n\n{dw['note']}" if dw["note"] else ""
    if pkg_open(d, t):
        return package1_section(d, t, dw, opp, step, sets, note, turn)
    return f"""

## Development world (practice; not scored)
Besides the match you have your own development world at `http://practice:8100/` (`game practice ...`; `GET /`
explains every call): copies of this match's world (the same robot, physics, referee and action layer, built by the
same simulator) that you play synchronously, as fast as your program runs.{when}{clock} Nothing in it is scored or recorded.

- `game practice new SEED [OPPONENT]` opens a world (at most {dw['max_worlds']} at a time; a world idle for 30 minutes
  is closed) and returns its id; `game practice close ID` closes it.
- The observations are exactly the match's: `game practice observe ID` returns the same fields, the same cameras,
  renderer and image sizes as `game observe` (images saved as `/app/output/views/practice_*.png`), and each act's reply
  is the match's.
- Practice seed S (0 <= S < 1000000) plays the world seed 1000000 + S: practice worlds never coincide with a match.
- Opponents: {opp}{' (`none`: no opponent)' if 'none' in dw['opponents'] else ''}. An opponent is a black box: you see its behaviour, never its code.
- {step}.{sets}{note}"""


def package1_section(d, t, dw, opp, step, sets, note, turn) -> str:
    """The instruction's practice section of package 1 (fully open practice, 2026-10-19)."""
    sb = (d.get("devworld") or {}).get("sandbox") or {}
    here = ", ".join(f"`{x}`" for x in sb.get("opponents", ["none"]))
    realtime = ("" if turn else
                "\n   - Two modes. Synchronous (default): the world moves only when you step it, as fast as you like; "
                "use it for\n     fast iteration. Realtime (`game practice new '{\"seed\": S, \"realtime\": true}'`): "
                "a dress rehearsal before the\n     match: after your `start` it runs on the wall clock at the match's "
                "pace, with the match's rate limits,\n     act timing and image costs; run your program against it with "
                "`SIM_URL=http://practice:8100/rt/ID`\n     (`game` and `ro_client` read SIM_URL). Its reviews are "
                "answered for you; `/set` and `/truth` work there.")
    window = {"throughout": "",                  # FWTEST 10-19: package 1 stated no access window at all
              "preparation": "\n   - **Access window of the practice service: the preparation only.** When the match starts "
                             "(every seat has\n     started) the service closes for good: its open worlds are closed and "
                             "new worlds, set, step,\n     observe and truth are refused (403). Your own sandbox (1.) is code "
                             "in your container and\n     stays usable.",
              "preparation_review": "\n   - **Access window of the practice service: the preparation and the reviews.** While "
                                    "the match\n     plays it is paused: every call is refused (409) and your open worlds wait, "
                                    "unchanged, for the\n     next review. Your own sandbox (1.) is code in your container and "
                                    "stays usable."}[dw["access"]]
    clock = ("\n- Turn-based: the practice service is closed during the opponent's turn (your worlds are kept); your own "
             "sandbox\n  is yours at any time, and on your turn everything you do runs on your own chess clock." if turn
             else "")
    step = step.replace("\n  ", "\n     ")
    sets = sets.replace("\n- ", "\n   - ")
    return f"""

## Practice (fully open; not scored)
**Your practice is fully open, including ground truth.** You get two things, both copies of this match's world (the
same robot, physics, field, referee and action layer, built by the same simulator code):

1. **Your own practice sandbox, in your container**: the simulator's code, scene and robot at `/opt/practice` and
   MuJoCo 3.3.7, importable as `ro_practice` (read `/opt/practice/core/sandbox.py`):
   `import ro_practice as rp; w = rp.new(seed=0); w.set({{...}}); r = w.step([act, ...], n=10, truth=True);
   o = w.observe(truth=True); w.truth(); w.reset(); w.close()`. `w.match` is the world object itself (its MuJoCo
   model and data, its referee): read it, set any state you like, write your own training, search or self-play on
   it. You may copy and change these files. Opponents here: {here}.
2. **The practice service** at `http://practice:8100/` (`game practice ...`; `GET /` explains every call), with the
   opponents {opp}. An opponent is a black box: you see its behaviour, never its code or parameters. Add `"truth": true`
   to `/step` or `/observe` (or `POST /truth {{"id": ID}}`) for the practice world's ground truth.
   - `game practice new SEED [OPPONENT]` opens a world (at most {dw['max_worlds']} at a time; a world idle for 30
     minutes is closed); `game practice close ID` closes it.
   - {step}.{sets}{realtime}{window}

Practice seed S (0 <= S < 1000000) plays the world seed 1000000 + S. The official match is a separate world in another
container, with a hidden seed and the official opponent, whose code and parameters you do not get.

**What counts:** practice is fully open, including ground truth. Your deployed program may use only the match's
observation (`game observe` / `game status` and the act replies): there is no other channel to the match. You may run
your own models and simulators (this sandbox or anything you build) at any time, also during the match and the
reviews, within your container's resources and your clocks: the match does not wait for you.{clock}{note}"""


def timing_env(d, t) -> dict:
    """Extra sim environment of the two-phase timing (D2): PREPARE_TIMEOUT_S, MATCH_TIMEOUT_S; {} = unchanged.
    sport.toml [timing] prepare_timeout_s (the preparation, from the service start, the same moment for every seat)
    and match_timeout_s (from the match start; default with a prepare_timeout_s, realtime only: the task's agent time
    budget minus the preparation, N9; a turn sport's match phase is bounded by its chess clocks, no default; 0 = no
    match limit). Neither key: {} (the old start window, START_TIMEOUT_S)."""
    tm = d.get("timing", {})
    if "prepare_timeout_s" not in tm and "match_timeout_s" not in tm:
        return {}
    env = {}
    if "prepare_timeout_s" in tm:
        env["PREPARE_TIMEOUT_S"] = str(tm["prepare_timeout_s"])
    match = tm.get("match_timeout_s")
    if match is None and d["sport"]["protocol"] == "realtime":
        match = max(0, agent_timeout(t) - int(tm["prepare_timeout_s"]))
    if match:
        env["MATCH_TIMEOUT_S"] = str(match)
    return env


def pool(d, t) -> dict | None:
    """The per-seat resource pool (D4; sport.toml [pool] over the defaults), or None: the old per-container limits.

    One pool per seat, shared by the seat's containers (player, its practice service, its skill container): `cpus`
    logical CPUs as ONE cpuset (all of the seat's containers pinned to the same CPUs, disjoint from the other seats'
    and the sim's; chosen at run time: RCB_POOL_CPUS_<SEAT>, RCB_SIM_CPUS, scripts/pool_alloc.py), `memory` split per
    container (docker has no shared memory limit without a parent cgroup, which needs root: see
    review-notes/handoff/pilot_pilot-d4.md), `gpus` = 1: the GPU tier, one GPU (RCB_POOL_GPU_<SEAT>) seen by the
    player and its practice service. sport.toml [pool] (a task entry's `pool = {...}` over it):
        cpus = 6, memory = "16g", gpus = 0,
        split = {player = "10g", practice = "4g", skill = "2g"}   # memory; a role the task lacks gives its share to
                                                                  # the player; default practice 4g, skill = inloop's
        pids = {player = 512, practice = 256, skill = 64}
    Returns {"cpus", "gpus", "memory_mib": {role: MiB}, "pids": {role: n}, "roles": [...]} for the task's roles."""
    if d.get("pool") is None and t.get("pool") is None:
        return None

    def mib(v) -> int:
        s = str(v).strip().lower().rstrip("b")
        mult = {"g": 1024, "m": 1}
        if s[-1:] in mult:
            return int(float(s[:-1]) * mult[s[-1]])
        raise ValueError(f"[pool] memory {v!r}: write it as <n>g or <n>m")

    p = {"cpus": 6, "memory": "16g", "gpus": 0, **(d.get("pool") or {}), **(t.get("pool") or {})}
    unknown = set(p) - {"cpus", "memory", "gpus", "split", "pids"}
    if unknown:
        raise ValueError(f"[pool]: unknown keys {sorted(unknown)}")
    il = inloop(d, t)
    roles = ["player"] + (["practice"] if devworld(d, t) is not None else []) + (["skill"] if il is not None else [])
    split = {"practice": "4g", "skill": (il or {}).get("memory", "2g"), **(p.get("split") or {})}
    pids = {"player": 512, "practice": 256, "skill": 64, **(p.get("pids") or {})}
    for k in (set(split) | set(pids)) - {"player", "practice", "skill"}:
        raise ValueError(f"[pool] split/pids: unknown role {k!r} (player | practice | skill)")
    total = mib(p["memory"])
    mem = {r: mib(split[r]) for r in roles if r != "player"}
    mem["player"] = mib(split["player"]) if "player" in split else total - sum(mem.values())
    if mem["player"] <= 0 or sum(mem.values()) > total:
        raise ValueError(f"[pool] split {mem} MiB does not fit the pool's {p['memory']}")
    cpus, gpus = int(p["cpus"]), int(p["gpus"])
    if cpus < 1 or gpus not in (0, 1):
        raise ValueError(f"[pool]: cpus >= 1 and gpus 0 or 1 (got {cpus}, {gpus})")
    return {"cpus": cpus, "gpus": gpus, "memory_mib": {r: mem[r] for r in roles},
            "pids": {r: int(pids[r]) for r in roles}, "roles": roles}


def pool_lines(d, t, role: str, seat: str, default: list[str]) -> list[str]:
    """Compose limit lines of one container of `seat`'s pool (role: player | practice | skill); `default` = the old
    per-container lines (cpus / mem_limit / pids_limit). role "sim": the sim's own lines (`default`, unchanged) plus
    its cpuset when the task has a pool, so that no seat's load lands on the simulator's CPUs.

    Default cpusets (no allocator: one trial on a host with enough CPUs) are contiguous blocks: sim 0..sim_cpus-1,
    then the seats in order, `cpus` each; the runner overrides them per trial (scripts/pool_alloc.py)."""
    p = pool(d, t)
    if p is None:
        return default
    seats = d["formats"][t["format"]]["seats"]
    sc = sim_cpus(d)

    def span(a: int, n: int) -> str:
        return f"{a}-{a + n - 1}" if n > 1 else str(a)

    if role == "sim":
        return [*default, f'    cpuset: "${{RCB_SIM_CPUS:-{span(0, sc)}}}"']
    if role not in p["roles"]:
        raise ValueError(f"pool_lines: role {role!r} is not in this task's pool {p['roles']}")
    i = seats.index(seat)
    m = p["memory_mib"][role]
    mem = f"{m // 1024}g" if m % 1024 == 0 else f"{m}m"
    lines = [f"    cpus: {p['cpus']}",                       # a cap if the cpuset is ever left out; the cpuset is the
             f'    cpuset: "${{RCB_POOL_CPUS_{seat}:-{span(sc + i * p["cpus"], p["cpus"])}}}"',   # shared limit
             f"    mem_limit: {mem}", f"    memswap_limit: {mem}",       # no swap beyond the limit
             f"    pids_limit: {p['pids'][role]}"]
    if p["gpus"] and role in ("player", "practice"):          # the GPU tier: the same single GPU for both
        lines += ["    deploy:", "      resources:", "        reservations:", "          devices:",
                  "            - driver: nvidia", f'              device_ids: ["${{RCB_POOL_GPU_{seat}:-0}}"]',
                  "              capabilities: [gpu]"]
    return lines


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
    il = inloop(d, t)
    lines += ["  sim:", f"    image: {d['sport']['image']}"]
    if il is not None:
        lines.append(f"    depends_on: [{', '.join(f'skill_{s.lower()}' for s in seats)}]")
    lines += ["    volumes:", "      - ./sim:/srv:ro"]
    gated = devworld_gated(d, t)
    if gated:                                       # devworld_access = preparation: the gate (core/practice.py)
        lines.append(f"      - {GATE_VOLUME}:{DEVWORLD_GATE.rsplit('/', 1)[0]}")
        env["RO_DEVWORLD_GATE"] = json.dumps(DEVWORLD_GATE)
    if il is not None:
        lines += [f"      - skillipc_{s.lower()}_trusted:/skillipc/{s}" for s in seats]
    lines += ["    working_dir: /srv", f"    command: {command}",
              *pool_lines(d, t, "sim", "", [f"    cpus: {sim_cpus(d)}", "    mem_limit: 8g", "    pids_limit: 256"]),
              "    cap_drop: [NET_RAW]", "    sysctls:", '      net.ipv4.ip_forward: "0"',
              f"    networks: [{', '.join(nets)}]", "    environment:"]
    lines += [f"      {k}: {v}" for k, v in env.items()]
    for s in seats:
        name = "player" if single else f"seat_{s.lower()}"
        lines += [f"  {name}:", "    build:", f"      context: {'.' if single else './seat'}", "    depends_on: [sim]",
                  '    command: ["sh", "-c", "sleep infinity"]',
                  *pool_lines(d, t, "player", s, ["    cpus: 2", "    mem_limit: 4g", "    pids_limit: 128"]),
                  "    cap_drop: [NET_RAW]"]
        if single:
            lines += ["    volumes: [agent_output:/app/output]", "    networks: [play, egress]"]
        else:
            if il is not None:                      # the seat's output, read by its skill container
                lines.append(f"    volumes: [output_{s.lower()}:/app/output]")
            lines += [f"    networks: [net_{s.lower()}, egress_{s.lower()}]"]
        lines += ["    environment:", f"      SEAT: {s}",
                  f'      RO_AGENT_SHELLS: "${{RO_AGENT_SHELLS_{s}:-}}"']   # the harness's shell markers (core/client.py;
                                                                             # the runner: players/adapters.toml)
    if il is not None:
        lines += skill_gen.skill_services(d, il, seats, single, t, pool_lines)
    lines += practice_services(d, t, seats, single)
    lines.append("networks:")
    isolated = ["    driver_opts:", "      com.docker.network.bridge.gateway_mode_ipv4: isolated"]
    ipc = [f"  skillipc_{s.lower()}_trusted: {{}}" for s in seats] if il is not None else []
    ipc += [f"  {GATE_VOLUME}: {{}}"] if gated else []
    if single:
        lines += ["  play:", "    internal: true", *isolated, "  egress: {}", "volumes:", "  agent_output: {}", *ipc]
    else:
        lines += [line for s in seats for line in (f"  net_{s.lower()}:", "    internal: true", *isolated)]
        lines += [f"  egress_{s.lower()}: {{}}" for s in seats]
        if il is not None or gated:
            lines += ["volumes:", *([f"  output_{s.lower()}: {{}}" for s in seats] if il is not None else []), *ipc]
    return "\n".join(lines) + "\n"


def task_toml(d, t, tid, taskspec_lines: str = "") -> str:
    seats = d["formats"][t["format"]]["seats"]
    single = len(seats) == 1
    arts = ['"/app/output/"']
    if not single:                                 # every seat's own /app/output (its program, logs, notes): one
        arts += [f'{{ source = "/app/output/", service = "seat_{s.lower()}", destination = "seats/{s}/app/output" }}'
                 for s in seats]                   # entry per seat service, to its own place (Harbor destination)
    arts += [f'{{ source = "/data/{f}", service = "sim" }}' for f in
                                 ("final.json", "episode.jsonl", "replay_check.json", "replay.mp4", "video.json",
                                  "broadcast.jsonl")]
    for s in seats:
        arts += [f'{{ source = "/data/think_usage_{s}.json", service = "sim" }}',
                 f'{{ source = "/data/think_calls_{s}.jsonl", service = "sim" }}']
    if inloop(d, t) is not None:                   # every call of the skill in the loop (skilleval/inloop.py)
        arts += skill_gen.artifacts(seats)
    port = 18090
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
    desc = (f"{d['sport']['title']}, PROGRAM PLAY, {t['format']}, action level {t.get('action_level', 'high')} "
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
expert_time_estimate_hours = 0.5{skill_lines(d, t)}{access_line(d, t)}
{taskspec_lines}{seat_rows}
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
    """The player image's extra layers ([seat], [seat.<level>]); "" if there are none."""
    ex, out = seat_extras(d, t), []
    for dst, rel in sorted(ex["files"].items()):
        ctx = Path("seat_files") / dst.lstrip("/")
        (player / ctx).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (src / rel).is_dir() else shutil.copy2)(src / rel, player / ctx)
        out.append(f"COPY {ctx.as_posix()} {dst}\n")
    if ex["pip"]:
        out.append(f"RUN pip install --no-cache-dir -c /opt/client-requirements.txt {' '.join(ex['pip'])} && pip check\n")
    out += [f"RUN {cmd}\n" for cmd in ex["run"]]
    if out:
        out.insert(0, f"# sport.toml [seat] / [seat.{t.get('action_level', 'high')}]: the "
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
    spec = taskspec(d, t, tid)
    sha = write_taskspec(out, spec)                # environment/sim/taskspec.json = tests/taskspec.json (core/taskspec.py)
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
    shutil.copy2(REPO / "core" / "client.py", player / "ro_client.py")    # the platform's client module (import ro_client)
    shutil.copy2(PINS, player / "client-requirements.txt")
    (player / "Dockerfile").write_text(
        "# The player's container: no simulator, only Python with the standard client pins and the generic `game`\n"
        "# command of the core (core/game.py, the sport's shortcuts filled in by tools/generate.py).\n"
        f"FROM {PY_IMAGE}\nCOPY client-requirements.txt /opt/client-requirements.txt\n"
        "RUN pip install --no-cache-dir -r /opt/client-requirements.txt\nCOPY game /usr/local/bin/game\n"
        "COPY ro_client.py /usr/local/lib/python3.12/site-packages/ro_client.py\n"
        "RUN chmod +x /usr/local/bin/game && mkdir -p /app/output\n" + seat_layers(src, d, t, player) +
        (sandbox_layers(d, t) if pkg_open(d, t) else "") + blas_threads_line(d, t) + f"ENV SEAT={seats[0]}\nWORKDIR /app\n")
    if pkg_open(d, t):
        sandbox_tree(d, env / "sim", player / "practice_sandbox")
        (player / "ro_practice.py").write_text(RO_PRACTICE)
    if not single:
        (env / "Dockerfile").write_text("# `main` idles in this multi-seat task: the players run in the seat "
                                        f"containers (docker-compose.yaml).\nFROM {PY_IMAGE}\nWORKDIR /app\n")
    (env / "docker-compose.yaml").write_text(compose(d, t))
    il = inloop(d, t)
    if il is not None:
        skill_gen.skill_context(d, t, src, env / "skill", seat_extras)
    tests = out / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    # the verifier: tests/grade.py runs the Judge (framework/judge, copied as tests/eo_judge/ with core/seeds.py)
    shutil.copy2(REPO / "framework" / "judge" / "verifier_entry.py", tests / "grade.py")
    shutil.copytree(REPO / "framework" / "judge", tests / "eo_judge",
                    ignore=shutil.ignore_patterns("tests", "schema", "__pycache__", "verifier_entry.py", "cli.py",
                                                  "compare.py", "__main__.py"))
    shutil.copy2(REPO / "core" / "seeds.py", tests / "eo_judge" / "seeds.py")
    shutil.copy2(src / d["sport"].get("grade", "grade.py"), tests / "sport_grade.py")
    shutil.copy2(REPO / "players" / "nocode" / "nocode_audit.py", tests / "nocode_audit.py")
    contract = {"sport": d["sport"]["name"], "protocol": d["sport"]["protocol"], "task": tid, "format": t["format"],
                "formats": d["formats"], "official": official(d)}
    if d.get("score"):
        contract["score"] = d["score"]
    (tests / "contract.json").write_text(json.dumps(contract, indent=1, sort_keys=True) + "\n")
    (tests / "test.sh").write_text("#!/bin/bash\n# Verifier (separate sandbox): the sim sidecar's artifacts were "
                                   "uploaded to /data by Harbor.\nmkdir -p /logs/verifier\nrm -rf /logs/verifier/*\n"
                                   "python /tests/grade.py 2> /logs/verifier/grade.log\n")
    (tests / "test.sh").chmod(0o755)
    (tests / "Dockerfile").write_text(
        "# Separate verifier sandbox: grades the sim service's artifacts; needs nothing but Python.\n"
        f"FROM {PY_IMAGE}\nCOPY test.sh /tests/test.sh\nCOPY grade.py /tests/grade.py\n"
        "COPY eo_judge /tests/eo_judge\nCOPY sport_grade.py /tests/sport_grade.py\n"
        "COPY contract.json /tests/contract.json\nCOPY nocode_audit.py /tests/nocode_audit.py\n"
        "COPY taskspec.json /tests/taskspec.json\nRUN chmod +x /tests/test.sh\n")
    sol = out / "solution"
    sol.mkdir()
    ref = il["reference_class"] if il is not None else d.get("players", {}).get("reference_class",
                                                                                  "builtin_players:Reference")
    opened = open_control(d, t)
    if opened:                                     # open control: the low task's own oracle (our reference program)
        ref = d["modes"]["low"].get("oracle_class") or d.get("players", {}).get("reference_class",
                                                                                 "builtin_players:Reference")
    mod = ref.split(":")[0]
    shutil.copy2(src / f"{mod}.py", sol / f"{mod}.py")
    install = ""
    if opened and d["modes"]["low"].get("reference"):    # our reference skill: a library the open oracle may use
        shutil.copytree(src / d["modes"]["low"]["reference"], sol / "skill", ignore=sportlib.IGNORE)
    elif il is not None:                           # legacy: the oracle's skill in the loop (our reference skill)
        install = skill_gen.oracle_skill(d, src, sol, sportlib.IGNORE)
    shutil.copy2(REPO / "core" / "client.py", sol / "ro_client.py")
    (sol / "oracle_play.py").write_text(
        f'"""Harbor oracle on any seat: the sport\'s reference player ({ref}, camera images and /spec only) over\n'
        'HTTP through the core\'s client loop (ro_client.py = core/client.py)."""\nimport ro_client\n\n'
        f'ro_client.main(["{ref}"])\n')
    (sol / "solve.sh").write_text("#!/bin/bash\n# Oracle on any seat: the sport's reference player.\nset -e\n"
                                  + SESSION_LINE + "mkdir -p /app/output\n" + install + "python3 -c \"import numpy, PIL\" 2>/dev/null || "
                                  "pip install -q "
                                  "--no-cache-dir -r /opt/client-requirements.txt\ncd /solution && python3 "
                                  "oracle_play.py\n")
    (sol / "solve.sh").chmod(0o755)
    (out / "task.toml").write_text(task_toml(d, t, tid, taskspec_block(spec, sha)))
    (out / "instruction.md").write_text(instruction(d, t, tid))
    (out / "README.md").write_text(readme(d, t, tid))
    normalize(out)                         # protocol v1.0 conventions, as every generator does (CI checks them)
    return out


# The oracle seat's first step (Harbor runs solve.sh in the seat): its session, i.e. its arrival at the start barrier
# (core 0.3.0, POST /<seat>/session; the harness adapters do the same before a model's harness starts). It blocks until
# the match opens; a task without the endpoint only logs the failure.
SESSION_LINE = ("python3 -m ro_client --session || echo \"solve.sh: ro_client --session failed (no start barrier); "
                "playing on\" >&2\n")


def normalize(out: Path):
    """scripts/task_conventions.py on a written task. The conventions read the mode from the directory's suffix
    (-standard): a variant (TID__arm) is normalized under its base id, then its own id is put back in task.toml and the
    README title."""
    conv = _conventions()
    if out.name.endswith(("-standard", "-privileged")):
        conv.normalize(out)
        return
    base = out.name.split(VARIANT_SEP, 1)[0]
    with tempfile.TemporaryDirectory() as tmp:
        link = Path(tmp) / base
        link.symlink_to(out.resolve(), target_is_directory=True)
        conv.normalize(link)
    toml = out / "task.toml"
    toml.write_text(re.sub(r'^name = "robot-coding-bench/[^"]*"', f'name = "robot-coding-bench/{out.name}"',
                           toml.read_text(), count=1, flags=re.M))
    rd = out / "README.md"
    rd.write_text(re.sub(rf"^# {re.escape(base)}$", f"# {out.name}", rd.read_text(), count=1, flags=re.M))


def generated_sports(names):
    return [s for s in (names or sportlib.names()) if sportlib.decl(s)["sport"].get("status", "sport") == "sport"]


def same_tree(a: Path, b: Path) -> list[str]:
    cmp = filecmp.dircmp(a, b, ignore=["__pycache__"])
    diffs = [str(a / x) for x in cmp.left_only + cmp.right_only + cmp.funny_files]
    diffs += [str(a / x) for x in cmp.common_files if not filecmp.cmp(a / x, b / x, shallow=False)]
    for sub in cmp.common_dirs:
        diffs += same_tree(a / sub, b / sub)
    return diffs


def stale_ids(path: Path = STALE) -> set[str]:
    """tasks/STALE: committed tasks not regenerated with this generator (one task id per line; # comments). They keep
    their own core copy and run as they are; `check` reports them and does not fail on them."""
    if not path.is_file():
        return set()
    return {ln.split("#", 1)[0].strip() for ln in path.read_text().splitlines()} - {""}


def check(names: list[str], stale: set[str]) -> int:
    """Exit status of `generate.py check`: 1 if a committed task outside tasks/STALE differs from what this generator
    writes (or is missing). A STALE task is only reported (differs / up to date: remove it from the list)."""
    bad, seen = 0, set()
    n = {"ok": 0, "diff": 0, "stale": 0}
    with tempfile.TemporaryDirectory() as tmp:
        for s in generated_sports(names):
            root = out_root(s)
            if root.name == "tasks" and root.parent.name == "build":
                continue                           # unpublished (the example): nothing committed to compare
            for tid, t in tasks_of(s):
                new = write_task(s, tid, t, Path(tmp))
                diff = same_tree(root / tid, new) if (root / tid).is_dir() else ["missing"]
                shutil.rmtree(new)
                if tid in stale:
                    seen.add(tid)
                    n["stale"] += 1
                    print(f"STALE {tid}: " + ("differs (listed in tasks/STALE: not regenerated this round)" if diff
                                              else "up to date: remove it from tasks/STALE"))
                    continue
                if diff:
                    bad = 1
                    n["diff"] += 1
                    print(f"DIFF {tid}: {diff[:5]}")
                else:
                    n["ok"] += 1
    if not names:
        for tid in sorted(stale - seen):
            print(f"STALE {tid}: no such task of any sport (remove it from tasks/STALE)")
    print(f"generator {GENERATOR}: {n['ok']} task(s) match, {n['diff']} differ, {n['stale']} stale (tasks/STALE) - "
          + ("tasks match" if not bad else "run tools/generate.py"))
    return bad


def parse_variant(items: list[str]) -> dict:
    """--variant KEY=VALUE values: JSON when it parses (numbers, true / false, an act.limits object), else the text."""
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not k.strip():
            raise SystemExit(f"--variant {it!r}: give KEY=VALUE (a TaskSpec option)")
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def main(argv):
    out = None
    if argv[:1] == ["--out"]:
        out, argv = Path(argv[1]), argv[2:]
    if argv[:1] == ["check"]:
        return check(argv[1:], stale_ids())
    raw = []
    for flag, key in (("--variant", None), ("--devworld-access", "practice.access"),
                      ("--practice-package", "practice.package")):
        while flag in argv:                        # an experiment arm: a variant of a task (never committed)
            i = argv.index(flag)
            if i + 1 >= len(argv):
                raise SystemExit(f"{flag} needs a value")
            raw.append(argv[i + 1] if key is None else f"{key}={argv[i + 1]}")
            argv = argv[:i] + argv[i + 2:]
    variant = parse_variant(raw)
    only = None
    if "--task" in argv:                           # regenerate only the named task ids (pilot-1018: the pilot tasks)
        i = argv.index("--task")
        only, argv = set(argv[i + 1].split(",")), argv[:i] + argv[i + 2:]
    if variant:
        if out is None or only is None:
            raise SystemExit("--variant needs --out DIR and --task TID: variants are never written into tasks/")
        try:
            canon = option_layer(variant, "--variant")
        except ValueError as e:
            raise SystemExit(str(e)) from None
    found = set()
    for s in generated_sports(argv):
        for tid, t in tasks_of(s):
            if only is not None and tid not in only:
                continue
            found.add(tid)
            try:
                if variant:
                    vt = {**t, "_variant": variant, "_variant_of": tid}
                    print("wrote", write_task(s, variant_id(tid, canon), vt, out))
                else:
                    print("wrote", write_task(s, tid, t, out or out_root(s)))
            except ValueError as e:                # a declaration or a --variant the task cannot take
                raise SystemExit(f"{tid}: {e}") from None
    if only is not None and only - found:
        raise SystemExit(f"no such task: {', '.join(sorted(only - found))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
