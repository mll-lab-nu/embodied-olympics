"""The Task's instruction for the agent (instruction.md; instruction_design_1020.md, decided 10-20): one uniform
structure of 9 sections for every sport, short (1.5-2 pages), every number and switch filled in from the TaskSpec,
English, neutral to every harness, "what you may do" rather than "how to do it". Details live in `game spec` (fields,
units, limits, cameras), `game rules` (RULES.md: the full rules and every deviation) and the files in the seat.

    render(ts, d, t, ctx) -> str

fresh and persistent differ in exactly three places: the title line, one sentence of Goal and the Series section.
The opponent is named only by its category from the slot structure (§6); an agent opponent's pseudonym comes from
`game spec` (Fixture information, never in this frozen file).

ctx (tools/generate.py task_context): robot_model (path in the seat or None), toolkit (list of tool names or None),
skills (the athlete's skill names), sandbox (bool), sandbox_opponents, sidecar_opponents, levels, series_cap_gb.
"""
from __future__ import annotations

from . import defaults
from . import rules as rules_mod

NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
           10: "ten"}
TOOL_TEXT = {"joint_interface": "the joint interface", "robot_model": "your robot's model",
             "robot_meshes": "its meshes", "ik_library": "an inverse-kinematics library",
             "servo_model": "a model of your robot's servo", "kinematics": "a kinematics library",
             "practice_cases": "practice cases", "robot_sim": "a one-robot simulator with the match's execution chain",
             "motor_model": "the motor model", "walking_policy": "a released walking policy (optional)",
             "walking_policy_weights": None, "motor_model_limits": None, "motor_model_sources": None,
             "robot_limits": "the robot's limits",
             # the GPU training kit (docs/gpu_training_kit.md): one phrase for the kit, the rest are its parts
             "gpu_training_env": "the GPU training kit (`/opt/train`)", "gpu_twin": "the official GPU twin of your robot",
             "robot_sim_gpu": "the one-robot simulator's batched GPU twin", "gpu_twin_chain": None, "gpu_rl": None,
             "gpu_mjlab": None, "gpu_parity": None, "execution_chain": None, "execution_chain_t1": None,
             "execution_chain_t2": None, "twin_model": None}
WARN_AT = float(defaults.get("series.disk_warn_at"))      # game status warns at this fraction of the cap (10-21)
SERIES_CAP_GB = defaults.get("series.snapshot_cap_gb")   # the persistent snapshot cap (decision 9), the same for all
# A program that outlives the agent's session (harness_exit_1022): a harness may stop every process group it started
# when it exits (one widely used harness SIGKILLs them all); a process in a session of its own is out of its reach.
# Shell only: setsid and nohup are in every seat image (Debian / Ubuntu bases); tested against such a harness in
# framework/backends/tests/test_harness_exit.py. `game program start | restart` (core/game.py, core 0.4.8) does the same and
# also replaces a program safely (its process group only, never the caller's shell; core/tests/test_program_cmd.py).
DETACH = "setsid nohup {command} > {log} 2>&1 < /dev/null &"


def num(n: int) -> str:
    return NUMBERS.get(n, str(n))


def plural(n: int, word: str) -> str:
    return f"{num(n)} {word}{'' if n == 1 else 's'}"


def ms(seconds) -> str:
    return f"{seconds * 1000:g} ms"


def minutes(s) -> str:
    m = float(s) / 60
    return f"{m:g} minute{'' if m == 1 else 's'}" if m == int(m) else f"{float(s):g} s"


def listing(xs) -> str:
    xs = [str(x) for x in xs]
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def _sides(ts):
    sides = ts["slots"]["sides"]
    entrants = [s for s in sides if s["kind"] == "entrant"]
    platform = [s for s in sides if s["kind"] == "platform"]
    return sides, entrants, platform


def opponent_kind(ts) -> str | None:
    """The opponent's category from the slot structure (instruction_design §6); None: no opponent."""
    sides, entrants, platform = _sides(ts)
    if platform:
        c = platform[0]["controller"]
        what = {"scripted": "a scripted", "policy": "a reinforcement-learned", "reference": "a reference"}[c["kind"]]
        team = len(platform[0]["robots"]) > 1
        lv = c.get("level")
        if lv:
            level = f" (level {lv})"
        elif (c.get("params") or {}).get("levels"):
            ls = c["params"]["levels"]
            level = f" (one of the levels {ls[0]}-{ls[-1]}, set for each match; `game spec` names it)"
        else:
            level = ""
        return f"{what} {'team' if team else 'player'} built into the world{level}"
    if len(sides) > 2:
        return f"{plural(len(sides) - 1, 'other agent system')}, one per side"
    if len(entrants) == 2:
        n = len(entrants[1]["seats"])
        return "another agent system" if n == 1 else f"a team of {num(n)} agent systems"
    return None


def parity_sentence(ts, ctx) -> str:
    """Core 0.4.7 (core/parity.py; Chi 10-24): a platform opponent plays under the seat's timing and information; the
    sport's declared exceptions for this format and track (sport.toml [[asymmetry]]), by level."""
    act, tm, sens = ts["action"], ts["timing"], ts["sensors"]
    if ts["protocol"] == "realtime":
        lead = int(act.get("reaction_delay_steps") or 0) + int(act.get("layer_delay_steps") or 0)
        dt = tm.get("control_dt_s")
        when = ((f"{plural(lead, 'control step')}" + (f" ({ms(lead * dt)})" if dt else "")
                 + " after the world state they answer, as yours do") if lead else
                "at the next control step after the world state they answer, as yours do")
        when = when + " (no exception)"
        lat = max([int(c.get("latency_steps") or 0) for c in sens.get("cameras") or []] or [0])
        sees = ("it sees the world only through what your seat gets"
                + (f", camera images {plural(lat, 'control step')} late as yours" if lat else ""))
        text = f"- The platform runs it under your timing and information: its commands always take effect {when}, and {sees}."
    else:
        text = ("- The platform runs it under your information: it acts on its turn and sees the world only through "
                "what your seat gets.")
    decl = ctx.get("decl") or {}
    fmt = (ctx.get("task") or {}).get("format")
    lines = []
    for a in decl.get("asymmetry") or []:
        if not isinstance(a, dict) or (a.get("formats") and fmt not in a["formats"]) or \
                (a.get("tracks") and ts["track"] not in a["tracks"]):
            continue
        lv = a.get("levels")
        who = ", ".join(f"L{str(x).lstrip('Ll')}" for x in lv) if lv else "every level"
        lines.append(f"{who}: {a['text']}")
    if lines:
        text += (" Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those "
                 "of your level): " + "; ".join(lines) + ".")
    return text


def win_sentence(ts) -> str:
    return ts["termination"]["rule"]["text"]


def render(ts: dict, d: dict, t: dict, ctx: dict) -> str:
    sides, entrants, platform = _sides(ts)
    persistent = ts["continuity"] == "persistent"
    realtime = ts["protocol"] == "realtime"
    my_side = entrants[0]
    seat0 = my_side["seats"][0]
    n_robots = len(seat0["robots"])
    team = len(my_side["seats"]) > 1
    unit = rules_mod.unit_noun(d) or "scoring unit"
    tm, act, sens = ts["timing"], ts["action"], ts["sensors"]
    fmt_title = ts["title"].split(" · ")[1] if " · " in ts["title"] else ts["format"].capitalize()
    title = (f"# {d['sport']['title']} · {fmt_title} · {ts['track'].capitalize()} · "
             f"{'Series' if persistent else 'Single match'}")
    body = ctx.get("body_text")
    robots = ("one robot" if n_robots == 1 else plural(n_robots, "robot")) + (
        (f", {body}," if n_robots == 1 else f", each {body},") if body else "")
    seat_txt = "your seat (`$SEAT`)" if len(ctx.get("seats") or []) > 1 else f"seat `{seat0['id']}`"
    team_clause = (f", with {plural(len(my_side['seats']) - 1, 'teammate')} on your side, each controlling its own "
                   "robot" if team else "")
    kind = opponent_kind(ts)
    if kind is None:
        opp_sentence = "There is no opponent."
    elif platform:
        opp_sentence = f"Your opponent is {kind}."
    elif len(sides) > 2:
        opp_sentence = f"You compete against {kind}."
    else:
        opp_sentence = (f"Your opponent is {kind}, with the same robot{'' if n_robots == 1 else 's'} as yours.")
    goal = [f"You control {robots} from {seat_txt}{team_clause}. {opp_sentence}", win_sentence(ts)]
    if persistent:
        goal.append("This match is part of a series" + ("" if platform else " against changing opponents")
                    + "; your seat carries over between matches (see Series). `game spec` says which match of the "
                    "series this is.")      # the platform's opponent stays the same over a line (FWINT2 10-20)

    solo = kind is None
    prep = (f"- Preparation: you have {minutes(tm['prepare_s'])}. Send `game start` when you are ready; "
            + ("the match begins when you start." if solo and len(ctx.get("seats") or []) == 1 else
               "the match begins when every seat has started.")
            + (" If you have not started when preparation ends, you lose (no-show)." if solo else
               " If you have not started when preparation ends, your side loses (no-show)."))
    if realtime:
        dt, S, D = tm["control_dt_s"], tm["slowdown"], act["reaction_delay_steps"]
        delay = act["reaction_delay_steps"] + act["layer_delay_steps"]
        if dt:
            when = (f"at the next {ms(dt)} control step after it arrives" if delay == 0 else
                    f"a fixed {plural(delay, 'control step')} ({ms(delay * dt)}) after the step at which it arrives")
        else:
            when = "at a fixed delay after it arrives (`game spec`)"
        play = (f"- Play: the world runs on its own clock at 1/{S:g} of real speed and never waits for you; an action "
                f"takes effect {when}." if S else "- Play: the world runs on its own clock and never waits for you.")
        every = "both seats have" if len(ctx.get("seats") or []) == 2 else (
            "you have" if len(ctx.get("seats") or []) == 1 else "every seat has")
        review = (f"- Reviews: after every {unit}, the world freezes for up to {ts['review']['window_s']:g} s. "
                  f"Think about why the {unit} went as it did and write the review yourself with "
                  f"`game ready \"WHY\" \"PLAN\"` (PLAN: what you will change). The world resumes when {every} "
                  "sent it, or at the deadline.")
    else:
        play = (f"- Play: you move on your turn; your chess clock ({minutes(tm['clock_s'])}) runs only on your turn. "
                "Nothing moves while you think.")
        review = ("- Reviews: after each of your actions, think about why it went as it did and write the review "
                  "yourself with `game ready \"WHY\" \"PLAN\"` (PLAN: what you will change). Play goes on when it is "
                  "recorded, and your clock runs until then.")
    end = (f"- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may "
           "resign with `game resign` (your side loses).")
    if (ts.get("deliverables") or {}).get("post_match"):    # decided 10-24: the step itself comes after the whistle
        end += (" When it has ended, `game status` gives one short post-match step; it never changes your result.")
    wake_on = list(((ts.get("review") or {}).get("wake") or {}).get("on") or [])
    program = ("a program keeps playing after your session ends when you start it in a session of its own: `game "
               "program start \"YOUR_COMMAND\"` does that (output in `/app/output/program.log`), and `game program "
               "restart \"NEW_COMMAND\"` replaces it: it stops the running program's process group, never your own "
               "shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps "
               "several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell "
               "and end your session. By hand, the same start is "
               f"`{DETACH.format(command='YOUR_COMMAND', log='/app/output/program.log')}`. A process your session still "
               "holds (a command it is still running, or one put in the background with `&` alone) can end with it.")
    saved = (" The platform saves each program you deploy (its files, weights and command line) and may rerun it "
             "offline for diagnostics; that never changes your result, and you need not package anything.")
    if realtime:                          # decided 10-24 (sol_early_exit_1024_zh.md): stay; the re-wake if you leave
        stay = (f"- Stay in your session until full time: the match takes {match_duration(ts, d)} of real time. "
                "Only you can write a review (a review sent by a program is refused), and a review you do not send "
                "is recorded as missed."
                + (" If your session ends before full time, the platform wakes it at each review window"
                   + (" and once at full time" if "full_time" in wake_on and (ts.get("deliverables") or {}).get("post_match")
                      else "")
                   + ", with a short summary of the match since then." if "review" in wake_on else
                   " If your session ends before full time, nobody writes your reviews.")
                + " Your seat and your programs stay in the match either way: " + program + saved)
    else:
        stay = ("- Your seat stays in the match until it ends, whether or not your own session is still running. A "
                + program[2:] + saved)

    # Your robot and interface
    robot = (f"Your robot{', ' + body + ',' if body else ''} is held to the real robot's limits; `game spec` lists "
             "them.")
    if ts["track"] == "athlete":
        skills = ctx.get("skills") or []
        track = ("- You are the athlete: you command your robot through the platform's skills"
                 + (f" ({', '.join(f'`{s}`' for s in skills)})" if skills else "")
                 + "; the platform executes each one within the robot's limits.")
    else:
        tools = ctx.get("toolkit") or []
        given = [TOOL_TEXT.get(x, x.replace("_", " ")) for x in tools if x != "joint_interface"]
        given = [g for g in given if g]                    # (None: a tool another one's text covers)
        acts = ctx.get("actions") or []
        track = ("- You are the engineer: the platform gives you no skill. You drive the robot with joint-level "
                 "(actuator) commands" + (f" ({', '.join(f'`{a}`' for a in acts)})" if acts else "") + ". Provided toolkit: "
                 + ("the joint interface" + (", " + listing(given) if given else "") + "; nothing else."
                    if ts["tools"]["tier"] == "toolkit" else "the joint interface and your robot's model; nothing else."))
    if realtime:
        inflight = act["in_flight_per_robot"]
        control = (f"- Control: control step {ms(tm['control_dt_s'])}; " if tm["control_dt_s"] else "- Control: ")
        control += ("one action in flight per robot" if inflight == 1 else f"up to {inflight} actions in flight per robot")
        if n_robots > 1:
            control += "; send your robots' actions as one batch to have them take effect at the same step"
        control += ". Exact command formats: `game spec`."
        lead = act["reaction_delay_steps"] + act["layer_delay_steps"]
        if tm["control_dt_s"] and tm["slowdown"]:          # core 0.4.5: an act's reply waits for its effect
            wall = round((lead + 1) * tm["control_dt_s"] * tm["slowdown"], 3)
            control += (f" An act's reply comes once it has taken effect, up to {plural(lead + 1, 'control step')} "
                        f"({wall:g} s of wall time) after it arrives")
            if inflight > 1:
                control += (f"; a program that waits for each reply acts at most every {num(lead + 1)} steps: to act "
                            "at every step, send your next acts without waiting for the replies (`ro_client`: "
                            "`Seat.act(cmd, wait=False)`)")
            control += "."
    else:
        control = "- Control: one action at a time, on your turn. Exact command formats: `game spec`."
    cams = sens["cameras"]
    if cams:
        hist = cams[0].get("history") or 1
        size = (f", {cams[0]['width']}×{cams[0]['height']}" if cams[0].get("width") and cams[0].get("height") and
                len({(c.get("width"), c.get("height")) for c in cams}) == 1 else "")
        frames = ""
        if hist > 1 and cams[0].get("rate_hz"):
            frames = f", {num(hist)} frames {ms(1 / cams[0]['rate_hz'])} apart each"
        names = ", ".join("`" + str(c["id"]) + "`" for c in cams)
        see = f"{plural(len(cams), 'camera')} ({names}){frames}{size}; "
    else:
        see = ""
    lat = max([int(c.get("latency_steps") or 0) for c in cams] or [0])      # the latency the Host keeps (core 0.4.0)
    late = (f" The newest image reaches you {plural(lat, 'control step')} ({ms(lat * tm['control_dt_s'])} of game time) "
            "after it is taken." if realtime and lat and tm.get("control_dt_s") else "")
    if late and tm.get("slowdown"):                       # core 0.4.5: an observation waits for that image
        late += (f" An `observe` call returns when its image is delivered (up to "
                 f"{round(lat * tm['control_dt_s'] * tm['slowdown'], 3):g} s of wall time); `game status` returns your "
                 "robot's state at once.")
    # a sport's own perception text for the format (sport.toml [formats.<f>] see, else [observation] see): e.g. the
    # detection data of a shared vision system that a sport gives instead of (or besides) camera images
    decl = ctx.get("decl") or {}
    fmt_decl = (decl.get("formats") or {}).get((ctx.get("task") or {}).get("format")) or {}
    own_see = fmt_decl.get("see") or (decl.get("observation") or {}).get("see")
    if own_see:
        see += str(own_see).rstrip("; ") + "; "
    see = (f"- What you see: {see}your robot's own state; the referee's information (the fields: `game spec`)."
           + (" Each image is stamped with its physics step." if cams else "") + late)

    # Practice and resources
    prac = []
    sb_opp = ctx.get("sandbox_opponents") or []
    sc_opp = ctx.get("sidecar_opponents") or []
    npc = ((ctx.get("decl") or {}).get("devworld") or {}).get("npc")
    opp_names = _practice_opponents(sb_opp, sc_opp, (npc or {}).get("name", "npc") if isinstance(npc, dict) else None)
    access = ts["practice"]["access"]
    service_when = {"throughout": "",
                    "preparation": " The practice service next to your seat (`game practice`) closes when the match "
                                   "starts.",
                    "preparation_review": " The practice service next to your seat (`game practice`) is open while "
                                          "you prepare and in every review, paused while the match plays."}[access]
    if ctx.get("pkg_open"):
        prac.append("- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee "
                    "and action interface as the match; resettable; ground truth available"
                    + (f"; practice opponents: {opp_names}" if opp_names else "") + "). Read `/opt/practice/README.md`. "
                    "It is available before, during and after play." + service_when)
    elif sc_opp:
        when = {"throughout": "It is available before, during and after play.",
                "preparation": "It is available while you prepare and closes when the match starts.",
                "preparation_review": "It is available while you prepare and in every review; it pauses while the "
                                      "match plays."}[access]
        prac.append("- A practice service runs next to your seat (`game practice`; `http://practice:8100/` explains it): "
                    "copies of this world that you reset and step yourself"
                    + (f"; practice opponents: {opp_names}" if opp_names else "") + f". {when}")
    else:
        prac.append("- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own "
                    "programs.")
    res = ts["seat_resources"]
    mem = res["memory"].replace("GiB", " GB").replace("MiB", " MB")
    gpu = f" and {plural(res['gpus'], 'GPU')}" if res["gpus"] else " (no GPU)"
    prac.append(f"- Your seat has {res['cpus']} CPU cores and {mem} memory{gpu}, shared by everything you run (your "
                "tools, programs, training and practice).")

    may = ["- Write programs, train models, and run anything inside your seat. During the match you can intervene at "
           "any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes "
           "in `/app/output/`."]
    if kind is not None:
        many = len(sides) > 2 or (not platform and len(entrants) == 2 and len(entrants[1]["seats"]) > 1)
        if many:
            pseud = "" if platform else "; their pseudonyms for this competition are in `game spec`"
            may.append(f"- Your opponents are {kind}{pseud}. You may study how they play and adapt your strategy to "
                       "them.")
        else:
            pseud = "" if platform else "; its pseudonym for this competition is in `game spec`"
            may.append(f"- Your opponent is {kind}{pseud}. You may study how it plays and adapt your strategy to it.")
    if platform and ((ctx.get("decl") or {}).get("parity") or {}).get("checked"):   # core/parity.checked
        may.append(parity_sentence(ts, ctx))
    if team:
        may.append("- Talk to your teammates with `game say` (read with `game team`); only your side can read it.")

    bullets = ctx.get("rule_bullets") or []
    rb = (d.get("rulebook") or {}).get("name")
    rules = [f"- {b}" for b in bullets]
    rules.append(f"- Full rules and every deviation from {('the ' + rb) if rb else 'the rulebook'}: `game rules`.")

    notallowed = ["- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; "
                  "the match world's internals and hidden state are not accessible.",
                  "- Interfering with the match service, "
                  + ("the other seat" if len(ctx.get("seats") or []) == 2 and not team else "other seats")
                  + " or the platform."]
    if team:
        notallowed.append("- Each robot is controlled only by its own seat; a teammate cannot take over yours.")

    series = []
    if persistent:
        cap = str(ts["seat_resources"]["disk"]).replace("GiB", " GB").replace("MiB", " MB")   # the snapshot cap
        series = ["", "## Series",
                  f"- Your workspace `/app/output` and your home directory (including your tools' memory and session "
                  f"history) carry over to your next match. Nothing runs between matches.",
                  f"- The carried state may use up to {cap}, the same for every entrant (credentials and the tools' "
                  "reinstalled programs and caches do not count). `game status` shows how much you use and warns at "
                  f"{int(round(WARN_AT * 100))} %. You may go over it during a match, but if you are still over it when "
                  "the match ends, that match's state is not carried: your next match starts from your last carried "
                  "state.",
                  "- Each match uses a new seed" + ("." if platform else "; your opponent may change from match to "
                                                         "match.")]

    ref = ["`game spec` (all formats, units, limits, cameras)", "`game rules` (full rules)", "`game status`",
           "`game observe`", "`game act`", "`game wait`", "`game ready`", "`game resign`"]
    if team:
        ref += ["`game say`", "`game team`"]
    if ctx.get("pkg_open"):
        ref.append("practice: `/opt/practice/README.md`")
    elif sc_opp:
        ref.append("practice: `game practice`")
    if ctx.get("robot_model"):
        ref.append(f"your robot's model: `{ctx['robot_model']}`")
    if ctx.get("toolkit_path"):
        ref.append(f"your toolkit: `{ctx['toolkit_path']}`")

    first = ctx.get("read_first") or []                    # the GPU training kit's (tools/generate.py kit_read_first)
    first = (["", "## Read first: your resources", *[f"- {x}" for x in first]] if first else [])
    out = [title, "", "## Goal", *goal, *first, "", "## How the match runs", prep, play, review, end, stay, "",
           "## Your robot and interface", robot, track, control, see, "",
           "## Practice and resources", *prac, "", "## What you may do", *may, "", "## Rules", *rules, "",
           "## Not allowed", *notallowed, *series, "", "## Reference", " · ".join(ref)]
    return "\n".join(out) + "\n"


def post_match_text(pm: dict) -> str:
    """The post-match request (decided 10-24, review-notes/screening/packaging_ab_1024_zh.md): the TaskSpec's
    deliverables.post_match.text, which the world shows in its replies only after the final whistle (core 0.4.9), so
    nothing about it reaches the agent during the match. pm: {file, window_s, token_budget}."""
    budget = int(pm["token_budget"])
    budget_txt = f"{budget // 1000}k" if budget >= 1000 and budget % 1000 == 0 else str(budget)
    f = pm["file"]
    return (f"The match is over and its result is final: nothing you do now changes it. One last short step, never "
            f"scored (within {minutes(pm['window_s'])} and about {budget_txt} output tokens; skip it if you cannot): "
            f"write `{f}` for the program you fielded last, so that the platform can restart it on its own in a clean "
            "seat. Fields: `entry` = the command that starts it (one shell line, or an argv list), `cwd` = its "
            "working directory, `deps` = what it needs (its own program and data files, and the pip packages it "
            "imports), optionally `env` = {NAME = \"value\"}. Example: entry = \"python3 /app/output/runner.py\", "
            "cwd = \"/app/output\", deps = [\"/app/output/runner.py\", \"/app/output/plan.json\", \"numpy\"]. Do not "
            "change or restart the program. The platform restarts it from this file to check that it joins and acts; "
            "without the file, or if that fails, it restarts the process of your last deploy instead. Then end your "
            "session.")


def match_duration(ts: dict, d: dict) -> str:
    """The real time a match takes, for the instructions: the sport's typical simulated length (sport.toml
    [termination] typical_sim_s, a [termination.<format>] table overriding it) at the slowdown, plus a minute per
    review window it typically has; without that declaration, the TaskSpec's worst case ("up to ...")."""
    term = dict(d.get("termination") or {})
    own = term.get(ts.get("format")) if isinstance(term.get(ts.get("format")), dict) else {}
    typ = (own or {}).get("typical_sim_s", term.get("typical_sim_s"))
    slow = float((ts.get("timing") or {}).get("slowdown") or 1.0)
    if typ is not None:
        units = (own or {}).get("typical_units", term.get("typical_units")) or 0
        return "about " + _hours(float(typ) * slow + 60.0 * float(units))
    bound = (ts.get("termination") or {}).get("wall_bound_s")
    prep = float((ts.get("timing") or {}).get("prepare_s") or 0.0)
    return "up to " + _hours(max(60.0, float(bound) - prep)) if bound else "as long as its rules take"


def _hours(s: float) -> str:
    if s < 5400:
        m = max(5, int(round(s / 300.0)) * 5)
        return f"{m} minutes"
    h = round(s / 1800.0) / 2
    return f"{h:g} hours"


def _practice_opponents(sandbox: list, sidecar: list, npc: str | None = None) -> str:
    names = []
    for x in [*sandbox, *sidecar]:
        if x in names:
            continue
        names.append(x)
    text = []
    for x in names:
        if x == "none":
            text.append("none")
        elif x == "self":
            text.append("your own program")
        elif npc is not None and x == npc:      # the sport's black-box practice NPC (decided 10-21)
            text.append(f"the practice partner `{x}` (a program of its own, not the official opponent; in the "
                        "practice service `game practice` only)")
        elif x[:1] == "L" and x[1:].isdigit():   # an official opponent level: never in practice (decided 10-21)
            raise ValueError(f"practice opponent {x!r} is an official opponent level; practice shows public content "
                             "only (framework/task/practice.py)")
        else:
            text.append(f"`{x}`")
    if len(text) > 1:
        return ", ".join(text[:-1]) + " or " + text[-1]
    return "".join(text)


__all__ = ["render", "opponent_kind", "post_match_text", "match_duration", "SERIES_CAP_GB"]
