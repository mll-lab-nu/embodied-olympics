"""The seat instruction's lint (the unified instruction of 10-30): what the text states must be true of its Task.

    lint(text, ts, d, t, ctx, rules_text=None, competition=None) -> list[str]     [] = clean

Checks (each problem names what is wrong):
  structure     the eight chapters in order; no unfilled template slot
  numbers       each stated value equals the TaskSpec / robot library value (preparation, speed, control step,
                review window and text limit, camera latency, safety cap, resources, joints, actuator latency,
                points), and every number in the text comes from the Task's own values or texts (no stale numbers)
  commands      every `game ...` command exists (core/game.py) and applies to the task (team chat only in team
                formats, the practice service only with one); program subcommands start / restart / stop / status
  paths         every absolute path named is one the seat has (the workspace, the practice copy, the toolkit, the
                robot model, a declared skill location, the GPU training kit's paths and twin files)
  words         no model, vendor or harness name, no practice-opponent internal name (banned_words); the gait score only in a
                composed instruction of a league competition whose Task takes it (Engineer track, legged robots),
                and there with "never changes the result of any match"
  opponent      the category matches the slots: built into the world / AI agent(s) / no opponent
  practical     the no-internet line, the pkill warning, the review written by the agent itself ("why the <unit> went
                as it did"), the GPU sentence exactly when the seat has a GPU, the expected duration and the safety cap
  competition   ad hoc: both ad-hoc lines and Part A only; composed: no ad-hoc line, the competition named, the
                opponents' continuity in a persistent competition with agent opponents, Part B in `game rules`
  fixture       the winner line is the fixture's: a Task with a draw point says "ends as a draw" (and names no
                shoot-out, penalty, sudden death or coin toss, nor "no draws") exactly in a fixture that allows a draw;
                every other fixture keeps the tiebreaks
  policies      chapter 5 has one "Platform policy" line per id of the TaskSpec's tools.policies (the
                catalog sentence of bodies/policies.toml, in the list's order) and none for an empty list
  10-30 lines   each only where it applies, from config and `game spec`: the movable camera (Engineer, the sport's
                robot camera on a link actuated joints move; those joints named), the Engineer's command names (the
                action types `game spec` gives), the Athlete's skills (available ones listed, the others marked not
                enabled), the high-frequency control line (real-time tasks; the measured `game` call cost from config,
                the commands in flight, batching only with several robots), the toolkit as categories with the file
                of the full list (no tool ids), the opponent stated once (chapter 1), the learned-skills ban never
"""
from __future__ import annotations

import re
from pathlib import Path

from . import bodyfacts, instruction as ins, season

LEGACY_HEAD = "\n## The skill contract (legacy task)"
GAME_CMDS = {"spec", "rules", "status", "time", "start", "wait", "observe", "act", "ready", "resign", "say", "team",
             "program", "practice"}                   # core 0.5.24: no `game replay` (LEAKAUDIT)
PROGRAM_SUB = {"start", "restart", "stop", "status"}
PRACTICE_SUB = {"set"}                    # `game practice set`: the short-scene hint (instruction.scene_line)
REPO = Path(__file__).resolve().parents[2]


def banned_words() -> set:
    """Names a seat instruction never contains: the registry's harnesses and the words of its model ids
    (players/players.toml) and players/prompt_banned_words.txt. ("natural" is allowed since 10-30 evening: the gait
    score's sentence says how natural (human-like) the walking is.)"""
    words = set()
    try:
        reg = (REPO / "players" / "players.toml").read_text()
    except OSError:
        reg = ""
    for h in re.findall(r'harness\s*=\s*"([^"]+)"', reg):
        if h != "builtin":
            words |= {h, *re.split(r"[-_]", h)}
    for mdl in re.findall(r'model\s*=\s*"([^"]+)"', reg):
        words |= {w for w in re.split(r"[/_.\-]", mdl) if w and not w.isdigit() and len(w) > 2}
    try:
        extra = (REPO / "players" / "prompt_banned_words.txt").read_text().splitlines()
    except OSError:
        extra = []
    words |= {x.strip() for x in extra if x.strip() and not x.startswith("#")}
    # parts of harness / model names that are ordinary words of the seat text ("build" of a "<name>-build" harness,
    # "pro" of a "<model>-pro" model: "RTX PRO 6000", "build a program"); the whole names stay banned
    return {w.lower() for w in words if w.lower() not in ("code", "the", "build", "pro")}


def banned_pattern() -> re.Pattern:
    ws = sorted(banned_words(), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(map(re.escape, ws)) + r")\b", re.I)


STATIC_NUMBERS = {"1", "2", "3", "4", "5", "6", "7", "8", "8100", "0"}     # chapter numbers, 2>&1, the practice port
NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]*[A-Za-z_])")


def _numbers(s: str) -> set:
    return {m.group(1) for m in NUM.finditer(s or "")}


def _sources(ts, d, t, ctx, f, competition) -> str:
    """Every text the template injects (their numbers are the Task's own)."""
    from framework.competition import brief as brief_mod  # noqa: PLC0415
    parts = [ts.get("title", ""), d["sport"]["title"], ins.win_sentence(ts), ins.win_sentence(ts, True),
             f.get("body_text") or "", f"{f['game_call_ms']:g}" if f.get("game_call_ms") else "",
             f"{f['game_loop_rate']:g}" if f.get("game_loop_rate") else "",
             f.get("joint_text") or "", f.get("duration") or "", ins.opponent_kind(ts) or "",
             ins.parity_sentence(ts, ctx), ins._skill_text(ctx), f.get("rulebook") or "",
             " ".join(ins.not_allowed_lines(d, t, ts)), ins.skill_ban_line(d, t) or "",
             " ".join(str(x) for x in ctx.get("toolkit") or []), str(ctx.get("toolkit_path") or ""),
             str(ctx.get("robot_model") or ""), " ".join(ins.policy_lines(ctx)),
             ins.seat_default("SIM_URL"),       # the match's address in every seat's environment (core/taskspec.py)
             str((d.get("timing") or {}).get("live_note") or "")]   # a sport's live-loop line (instruction.py renders it)
    if f.get("train_kit"):                     # the GPU training kit's chapter-5 bullets (versions, tolerances, notes)
        parts += ins.kit_lines(f["train_kit"], f["gpus"], True)
    decl = ctx.get("decl") or d
    fmt_decl = (decl.get("formats") or {}).get(t.get("format")) or {}
    parts.append(str(fmt_decl.get("see") or (decl.get("observation") or {}).get("see") or ""))
    if competition:
        b = brief_mod.brief(competition, ts)
        parts += b["rules"] + b["setup"]
    return " ".join(parts)


def _expected(ts, f) -> dict:
    """Stated value -> the exact text the instruction must use for it."""
    tm, res = ts["timing"], ts["seat_resources"]
    out = {"prepare": f"You have {ins.minutes(tm['prepare_s'])} before the match starts",
           "cpus": ins.cpu_text(res["cpus"], ins.seat_l3(ts)), "memory": f"{f['memory']} of memory"}
    if f["realtime"]:
        if tm.get("slowdown"):
            out["speed"] = f"1/{tm['slowdown']:g} of real speed"
        if tm.get("control_dt_s"):
            out["step"] = f"Control step: {ins.ms(tm['control_dt_s'])} of game time"
        if f["one_unit"]:                          # a match of one unit: no review window inside it
            out["review"] = "the world never freezes for a review during it"
        else:
            out["review"] = f"freezes for up to {ts['review']['window_s']:g} s"
        for r, w in sorted(((ts.get("review") or {}).get("windows_s") or {}).items()):
            out[f"review_{r}"] = f"at {str(r).replace('_', ' ')}, up to {float(w):g} s"
        if f["camera_latency_steps"] and tm.get("control_dt_s") and (ts.get("sensors") or {}).get("delivery") == "every_step" \
                and int(f.get("camera_period_steps") or 1) > 1:          # core 0.5.37: a frame every N steps
            N = int(f["camera_period_steps"])
            out["camera_rate"] = (f"every camera takes a frame every {ins.plural(N, 'control step')} "
                                  f"({ins.ms(N * tm['control_dt_s'])} of game time, {1 / (N * tm['control_dt_s']):g} "
                                  "frames per second)")
            out["camera"] = (f"returns at once the newest frame taken at least "
                             f"{ins.plural(f['camera_latency_steps'], 'control step')} "
                             f"({ins.ms(f['camera_latency_steps'] * tm['control_dt_s'])} of game time) before")
        elif f["camera_latency_steps"] and tm.get("control_dt_s") and (ts.get("sensors") or {}).get("delivery") == "every_step":
            out["camera"] = (f"returns at once the frame taken {ins.plural(f['camera_latency_steps'], 'control step')} "
                             f"({ins.ms(f['camera_latency_steps'] * tm['control_dt_s'])} of game time) before")
        elif f["camera_latency_steps"] and tm.get("control_dt_s"):
            out["camera"] = (f"returns it {ins.plural(f['camera_latency_steps'], 'control step')} "
                             f"({ins.ms(f['camera_latency_steps'] * tm['control_dt_s'])} of game time) later")
        out["duration"] = (f"the match takes {f['duration']} of real time" if f["duration"].startswith(("about", "up to"))
                           else "declares no expected length")
    else:
        out["clock"] = f"your chess clock ({ins.minutes(tm['clock_s'])})"
    if tm.get("wall_cap_s"):
        out["cap"] = f"a wall-clock cap of {ins.hm(tm['wall_cap_s'])}"
    if f["review_chars"] and not f["one_unit"]:
        out["chars"] = f"up to {f['review_chars']} characters each"
    if f["gpus"]:
        out["gpus"] = f"{ins.plural(f['gpus'], 'GPU')}"
        if res.get("gpu_slice"):                   # the official seat GPU and its equivalence
            out["gpu_slice"] = ins.gpu_text(res["gpu_slice"])
    if f["track"] == "engineer" and f["joints"]:
        out["joints"] = f"with {f['joint_text']}"
    if f["realtime"] and f["action_latency_ms"]:
        out["actuator"] = f"targets {f['action_latency_ms']:g} ms old"
    if f["realtime"] and f["physics_dt_s"]:
        out["physics"] = f"Physics step: {ins.ms(f['physics_dt_s'])}"
    if f.get("train_kit"):
        k = f["train_kit"]
        out["kit"] = f"`{k['python']}` runs PyTorch {k['versions']['torch']}"
        out["kit_mujoco"] = f"the match's MuJoCo {k['match_mujoco']}"
    return out


def lint(text: str, ts: dict, d: dict, t: dict, ctx: dict, rules_text: str | None = None,
         competition: dict | None = None) -> list[str]:
    from framework.task import rules as task_rules  # noqa: PLC0415
    f = ins.facts(ts, d, t, ctx)
    bad: list[str] = []
    text = text.split(LEGACY_HEAD)[0]          # a legacy task's skill contract (its own generator) is not linted here
    # structure
    heads = [x for x in text.splitlines() if x.startswith("## ") and x[3:4].isdigit()]
    if heads != list(ins.CHAPTERS):
        bad.append(f"chapters {heads}")
    if re.search(r"\{\{|\}\}|\bNone\b|\{[a-z_]+\}", text):
        bad.append("an unfilled template slot")
    # numbers: the stated values
    for k, want in _expected(ts, f).items():
        if want not in text:
            bad.append(f"{k}: '{want}' not stated")
    # numbers: nothing from outside the Task's values and texts
    allowed = STATIC_NUMBERS | _numbers(_sources(ts, d, t, ctx, f, competition)) | _numbers(" ".join(_expected(ts, f).values()))
    allowed |= _numbers(" ".join(str(x) for x in (f["review_window_s"], f["cpus"], f["gpus"], f["warn_at_pct"],
                                                  f["snapshot_cap"], f["n_robots"], f["layer_delay_steps"] + 1)))
    kib = ins.request_kib(d)                    # core 0.5.20 (REQLIMIT): a declared request limit's line
    if kib is not None:
        allowed |= _numbers(str(kib))
    tm = ts["timing"]
    if f["realtime"] and tm.get("control_dt_s") and tm.get("slowdown"):
        dt, S = tm["control_dt_s"], tm["slowdown"]
        lat = f["camera_latency_steps"]
        allowed |= _numbers(f"{ins.secs(dt * S)} {round((f['layer_delay_steps'] + 1) * dt * S, 3):g} "
                            f"{ins.secs(lat * dt * S)} {S:g}")
    for c in ts["sensors"].get("cameras") or []:
        allowed |= _numbers(f"{c.get('width')} {c.get('height')}")
        if (c.get("history") or 1) > 1 and c.get("rate_hz"):
            allowed |= _numbers(ins.ms(1 / c["rate_hz"]))
    stray = sorted(n for n in _numbers(text) if n not in allowed)
    if stray:
        bad.append(f"numbers not from the Task: {stray}")
    # commands
    for m in re.finditer(r"`game ([a-z]+)(?: ([a-z]+))?", text):
        cmd, sub = m.group(1), m.group(2)
        if cmd not in GAME_CMDS:
            bad.append(f"`game {cmd}` does not exist")
        if cmd == "program" and sub and sub not in PROGRAM_SUB:
            bad.append(f"`game program {sub}` does not exist")
        if cmd == "practice" and ((sub and sub not in PRACTICE_SUB) or not f["sidecar"]):
            bad.append("`game practice " + (sub or "") + "` named without a practice service or with a subcommand")
        if cmd in ("say", "team") and not f["team"]:
            bad.append(f"`game {cmd}` in a task without teammates")
    # paths
    seat = set(ctx.get("seat_files") or [])
    allowed_paths = {"/app/output", "/app/output/", "/app/output/program.log"}
    allowed_paths |= seat                     # every file the seat image carries (exp/preptime2: robot_sim*.py)
    if f["pkg_open"]:
        allowed_paths |= {"/opt/practice", "/opt/practice/README.md"}
    if f.get("team_space"):                    # core 0.5.30: the team workspace (the seat's own mount, TaskSpec side)
        allowed_paths.add(f["team_space"])
    if "This is a persistent series" in text:     # the previous match's feed (framework/run/series_feed.py)
        allowed_paths |= {"/app/series/prev/", "/app/series/library/"}
    for p in (ctx.get("toolkit_path"), ctx.get("robot_model")):
        if p:
            if seat and p not in seat:
                bad.append(f"{p} is not a seat file")
            allowed_paths.add(p)
    kit = f.get("train_kit")
    if kit:                                    # the GPU training kit's seat paths (tools/generate.py seat_layers)
        allowed_paths |= {kit["python"], kit["requirements"], kit["lib"], kit["readme"],
                          *(tw[k] for tw in kit["twins"] for k in ("model", "chain"))}
        for tw in kit["twins"]:
            for k in ("model", "chain"):
                if seat and tw[k] not in seat:
                    bad.append(f"{tw[k]} (a GPU twin's {k}) is not a seat file")
    mode = (d.get("modes") or {}).get(t.get("action_level", "high"))
    ls = mode.get("learned_skills") if isinstance(mode, dict) else None
    if isinstance(ls, dict) and ls.get("where"):
        allowed_paths.add(ls["where"])
    for m in re.finditer(r"`(/[^`\s]*)`", text):
        if m.group(1) not in allowed_paths:
            bad.append(f"path {m.group(1)} is not one the seat has")
    if "setsid nohup YOUR_COMMAND > /app/output/program.log" not in text:
        bad.append("the detached start by hand is missing")
    # words
    for m in banned_pattern().finditer(text):
        bad.append(f"banned word {m.group(0)!r}")
    gait_ok = bool(competition) and (competition.get("aggregate") or {}).get("rule") == "league_table@1" \
        and season.gait_tiebreak(ts)
    if re.search(r"\bgait\b", text, re.I):
        if not gait_ok:
            bad.append("gait wording outside an Engineer legged league competition")
        elif "it never changes the result of any match" not in text:
            bad.append("the gait score without 'it never changes the result of any match'")
    elif gait_ok:
        bad.append("an Engineer legged league competition without its gait score line")
    if gait_ok and not all(bodyfacts.legged(b) for b in f["bodies"]):
        bad.append("gait score for robots that do not walk")
    walks = bool(f["bodies"]) and all(bodyfacts.legged(b) for b in f["bodies"])       # an independent reading
    if competition and (competition.get("aggregate") or {}).get("rule") == "league_table@1" and \
            season.league_task(ts) and f["track"] == "engineer" and walks and not gait_ok:
        bad.append("an Engineer league task with walking robots but no gait score tiebreak (season.gait_tiebreak)")
    # opponent category
    kind = f["opponent"]
    if kind is None:
        if "There is no opponent" not in text:
            bad.append("solo task without 'There is no opponent'")
    elif f["platform"]:
        if "built into the world" not in text or "AI agent" in text:
            bad.append("platform opponent not stated as built into the world")
    else:
        if "AI agent" not in text or "built into the world" in text:
            bad.append("agent opponent not stated as another AI agent")
    # practical lines
    if "There is no internet: everything you need is installed." not in text:
        bad.append("no-internet line missing")
    if "Do not stop programs with `pkill -f` or `killall`" not in text:
        bad.append("pkill warning missing")
    if f["realtime"] and not f["one_unit"] and f"why the {f['unit']} went as it did" not in text:
        bad.append("review wording 'why the <unit> went as it did' missing")
    if not f["one_unit"] and "write the review yourself" not in text.lower():
        bad.append("'write the review yourself' missing")
    gpu_line = "Make full use of your resources, including your GPU" in text
    if gpu_line != bool(f["gpus"]):
        bad.append("GPU sentence " + ("without a GPU" if gpu_line else "missing"))
    # competition layer
    adhoc = f"- {ins.ADHOC_RULES}" in text and f"- {ins.ADHOC_SETUP}" in text
    if competition is None:
        if not adhoc:
            bad.append("ad-hoc lines missing")
        if rules_text is not None and task_rules.PART_B in rules_text:
            bad.append("Part B in an ad-hoc `game rules`")
    else:
        if ins.ADHOC_RULES in text or ins.ADHOC_SETUP in text:
            bad.append("ad-hoc line left in a composed instruction")
        title = str(competition.get("title") or "")
        if title and title not in text:
            bad.append("competition not named")
        persistent = (competition.get("continuity") or {}).get("mode") == "persistent"
        if persistent != f["persistent"]:
            bad.append("competition continuity differs from the Task's")
        agents = len([s for s in ts["slots"]["sides"] if s["kind"] == "entrant"]) >= 2
        if persistent and agents and "keep improving" not in text:
            bad.append("persistent competition without the opponents' continuity")
        if rules_text is not None and task_rules.PART_B not in rules_text:
            bad.append("Part B missing from `game rules`")
    if rules_text is not None and task_rules.PART_A not in rules_text:
        bad.append("Part A missing from `game rules`")
    bad += lint_1030(text, ts, d, t, ctx, f, competition)
    return bad


TIEBREAK_WORDS = re.compile(r"shoot-?out|penalt|sudden|coin toss|no draws", re.I)


def lint_1030(text: str, ts: dict, d: dict, t: dict, ctx: dict, f: dict, competition: dict | None) -> list[str]:
    """The follow-ups of 10-30 (design review): each sentence only where it applies."""
    from framework.competition import brief as brief_mod  # noqa: PLC0415
    bad: list[str] = []
    lines = text.splitlines()
    solo = f["opponent"] is None
    # the scoring unit is a noun (a sport text "freezes after each of ..." once gave "After every of the world")
    from framework.task import rules as task_rules  # noqa: PLC0415
    if f["realtime"] and str(f["unit"]).split()[0] in task_rules.FUNCTION_WORDS:
        bad.append(f"scoring unit {f['unit']!r} is not a noun")
    # the winner line of the fixture
    draws = brief_mod.fixture_draws(competition, ts) if competition else False
    want = ins.win_line(ts, solo, draws)
    win = [x for x in lines if x.startswith("- " + ins.WIN_LEAD[not solo] + ":")]
    if win != [want]:
        bad.append(f"winner line is not the fixture's ({'draws allowed' if draws else 'decided'})")
    elif f["draw_point"]:
        if draws and (TIEBREAK_WORDS.search(win[0]) or "ends as a draw" not in win[0]):
            bad.append("a fixture that allows draws names a tiebreak or no draw in its winner line")
        if not draws and "ends as a draw" in win[0]:
            bad.append("a decided fixture's winner line states a draw")
    # the opponent once (chapter 1; chapter 3 keeps only the pseudonym or the platform's terms)
    if f["opponent"] and text.count(f["opponent"]) != 1:
        bad.append(f"the opponent's category stated {text.count(f['opponent'])} times, not once")
    # the movable camera
    cam = [x for x in lines if "change the view" in x]
    js = f["camera_joints"]
    if js and f["track"] == "engineer" and ts["sensors"].get("cameras"):
        driven = set(bodyfacts.joints(ctx.get("robot_model_src")))
        if len(cam) != 1 or any(f"`{j}`" not in cam[0] for j in js) or not set(js) <= driven:
            bad.append("the movable-camera line does not name the joints that move the camera")
    elif f.get("camera_skill") and f["track"] != "engineer" and ts["sensors"].get("cameras"):
        if len(cam) != 1 or f"`{f['camera_skill']}`" not in cam[0]:
            bad.append("the Athlete's movable-camera line does not name the skill that aims the camera")
    elif cam:
        bad.append("a movable-camera line where the camera does not move with actuated joints (Engineer) or by a "
                   "declared camera skill (Athlete)")
    # the Engineer's command names come from `game spec`; the Athlete's skills from what is available
    eng = [x for x in lines if x.startswith("- You are the Engineer")]
    if f["track"] == "engineer":
        named = re.findall(r"`([a-z_]+)`", eng[0].split("(`game spec`")[0]) if eng else []
        if eng and sorted(named) != sorted(f["commands"]):
            bad.append(f"Engineer commands {named} are not `game spec`'s {f['commands']}")
        if eng and "`game spec`" not in eng[0]:
            bad.append("the Engineer's commands without the pointer to `game spec`")
    ath = [x for x in lines if x.startswith("- You are the Athlete")]
    off = f["skills_off"]
    if ath:
        listed = set(re.findall(r"`([a-z_]+)`", ath[0].split("`game spec`")[0]))
        if listed & set(off):
            bad.append(f"skills not enabled in this match listed as available: {sorted(listed & set(off))}")
        mark = [x for x in lines if x.startswith("- Not enabled in this match:")]
        if bool(off) != bool(mark) or (mark and any(f"`{x}`" not in mark[0] for x in off)):
            bad.append("the skills that are not enabled are not marked (or marked without cause)")
    # high-frequency control
    fast = [x for x in lines if x.startswith("- High-frequency control:")]
    if f["realtime"] != bool(fast):
        bad.append("high-frequency control line " + ("missing" if f["realtime"] else "in a turn-based task"))
    if fast:
        x = fast[0]
        ms = f.get("game_call_ms")
        if ms and f"about {ms:g} ms" not in x:
            bad.append("the `game` call cost differs from config [seat] game_call_ms")
        if not ms and re.search(r"\d+(\.\d+)? ms", x):
            bad.append("a `game` call cost stated while config has none")
        rate = f.get("game_loop_rate")
        if rate and f"about {rate:g} calls per second" not in x:
            bad.append("the shell-loop rate differs from config [seat] game_loop_calls_per_s")
        if not rate and "calls per second" in x:
            bad.append("a shell-loop rate stated while config has none")
        inflight = int(ts["action"].get("in_flight_per_robot") or 1)
        if ("one command in flight per robot" in x) != (inflight == 1):
            bad.append("commands in flight per robot differ from the TaskSpec")
        if ("as one batch" in x) != (f["n_robots"] > 1):
            bad.append("batching named without several robots (or missing with them)")
        if f["client_doc"] not in x or "`ro_client`" not in x:
            bad.append("the client library's documentation is not named")
    # the toolkit by category
    kit = [x for x in lines if x.startswith("- Provided toolkit:")]
    if f["track"] == "engineer" and ctx.get("toolkit"):
        if kit != [ins.toolkit_line(ts, ctx)]:
            bad.append("the toolkit line is not the categories of the manifest")
        if kit and ctx.get("toolkit_path") and ts["tools"]["tier"] == "toolkit" and \
                f"The full list is in `{ctx['toolkit_path']}`" not in kit[0]:
            bad.append("the toolkit line does not point to the full list")
        ids = [x for x in ctx.get("toolkit") or [] if "_" in x and x != "joint_interface" and kit and x in kit[0]]
        if ids:
            bad.append(f"tool ids in the toolkit line: {ids}")
    # the preset platform policies: exactly one line per listed policy, the catalog's sentence, in the
    # list's order; none for an empty list or an Athlete task (state only what is there)
    pol = [x for x in lines if x.startswith(ins.POLICY_LEAD)]
    want_pol = ins.policy_lines(ctx) if f["track"] == "engineer" else []
    listed = list(((ts.get("tools") or {}).get("policies")) or [])
    if pol != want_pol:
        bad.append(f"platform policy lines {len(pol)} are not the listed policies' {len(want_pol)} catalog lines "
                   f"([seat.low] policies {listed})")
    if f["track"] == "engineer" and len(want_pol) != len(listed):
        bad.append(f"the TaskSpec lists {len(listed)} platform policies but the instruction has {len(want_pol)} lines")
    # the learned-skills ban stays off (no skill weights or code in Engineer seats)
    if "Running the platform's learned skills" in text:
        bad.append("the learned-skills ban is rendered (off)")
    return bad


__all__ = ["lint"]
