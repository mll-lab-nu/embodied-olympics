"""The Task's instruction for the agent (instruction.md): the unified seat instruction of 10-30 (coord-home inbox
gpt_prompt_design_1030.md, the integrated version; review-notes ARCHIVE 10-30 "统一提示词" and "统一提示词（补）").
One template for every sport, format and track, in eight chapters:

    1 Goal   2 Rules & Scoring   3 Match Setup & Procedure (this match, timing, preparation, live match, reviews,
    end, continuity)   4 Robot & Interface (control, observations, control timing and latency)   5 Resources &
    Practice   6 Program Operation   7 Restrictions   8 References

Every number and every fact is read from the TaskSpec, the sport's declaration, the robot library (bodyfacts.py) and
the generator's task context; nothing is written per sport. English, neutral to every harness and model.

    render(ts, d, t, ctx) -> str       the frozen instruction of the Task release (no competition: ad hoc)
    facts(ts, d, t, ctx) -> dict       the values render() states (prompt_lint.py checks the text against them)
    compose(text, brief) -> str        the seat's instruction at fixture time: the competition brief
                                       (framework/competition/brief.py) in place of the two ad-hoc lines

The Task instruction is frozen with the release; a Competition adds its brief when it seats a fixture (the
Runner's backends call compose()), and `game rules` then prints the Task's rules (Part A, rules.py) followed by the
competition's (Part B, brief.py). Without a competition (an ad-hoc run) the seat gets the frozen text as it is.

ctx (tools/generate.py task_context): robot_model (path in the seat or None), robot_model_src (its source file),
toolkit (tool names or None), toolkit_path, skills, actions, sandbox_opponents, sidecar_opponents, pkg_open, decl,
train_kit (the GPU training kit's facts, tools/generate.py kit_facts, or None).
"""
from __future__ import annotations

from . import bodyfacts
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
             "gpu_training_env": "the GPU training kit", "gpu_twin": "the official GPU twin of your robot",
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
PROGRAM_LOG = "/app/output/program.log"
WORKSPACE = "/app/output/"
# The two lines of the frozen instruction that a competition's brief replaces (compose); each occurs exactly once.
ADHOC_RULES = ("This match belongs to no competition: its result stands on its own, and `game rules` holds the match "
               "rules only.")
ADHOC_SETUP = "This is a single match outside any competition."
CHAPTERS = ("## 1. Goal", "## 2. Rules & Scoring", "## 3. Match Setup & Procedure", "## 4. Robot & Interface",
            "## 5. Resources & Practice", "## 6. Program Operation", "## 7. Restrictions", "## 8. References")


def num(n: int) -> str:
    return NUMBERS.get(n, str(n))


def plural(n: int, word: str) -> str:
    return f"{num(n)} {word}{'' if n == 1 else 's'}"


def ms(seconds) -> str:
    return f"{round(seconds * 1000, 6):g} ms"


def secs(x) -> str:
    return f"{round(float(x), 3):g} s"


def minutes(s) -> str:
    m = float(s) / 60
    if m == int(m):
        m = int(m)
        if m >= 120 and m % 60 == 0:
            return f"{m // 60} hours"
        return f"{m} minute{'' if m == 1 else 's'}"
    return f"{float(s):g} s"


def listing(xs, last="and") -> str:
    xs = [str(x) for x in xs]
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + f" {last} " + xs[-1]


def _sides(ts):
    sides = ts["slots"]["sides"]
    entrants = [s for s in sides if s["kind"] == "entrant"]
    platform = [s for s in sides if s["kind"] == "platform"]
    return sides, entrants, platform


def opponent_kind(ts) -> str | None:
    """The opponent's category from the slot structure (never a model or harness name); None: no opponent."""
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
        return f"{plural(len(sides) - 1, 'other AI agent')}, one per side"
    if len(entrants) == 2:
        n = len(entrants[1]["seats"])
        return "another AI agent" if n == 1 else f"a team of {num(n)} AI agents, one per robot"
    return None


def parity_sentence(ts, ctx) -> str:
    """Core 0.4.7 (core/parity.py; Chi 10-24): a platform opponent plays under the seat's timing and information; the
    sport's declared exceptions for this format and track (sport.toml [[asymmetry]]), by level."""
    act, tm, sens = ts["action"], ts["timing"], ts["sensors"]
    if ts["protocol"] == "realtime":
        lead = int(act.get("layer_delay_steps") or 0)       # core 0.5.0: e = r + L (no reaction delay)
        dt = tm.get("control_dt_s")
        when = ((f"{plural(lead, 'control step')}" + (f" ({ms(lead * dt)})" if dt else "")
                 + " after the world state they answer, as yours do") if lead else
                "at the next control step after the world state they answer, as yours do")
        lat = max([int(c.get("latency_steps") or 0) for c in sens.get("cameras") or []] or [0])
        sees = ("it sees the world only through what your seat gets"
                + (f", camera images {plural(lat, 'control step')} late as yours" if lat else ""))
        text = f"The platform runs it under your timing and information: its commands take effect {when}, and {sees}."
    else:
        text = ("The platform runs it under your information: it acts on its turn and sees the world only through "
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
        text += (" Declared exceptions, which concern information only (`game spec` names those of your level): "
                 + "; ".join(lines) + ".")
    return text


def win_sentence(ts) -> str:
    return ts["termination"]["rule"]["text"]


def robot_bodies(ts) -> list[str]:
    """The bodies of the seat's robots (TaskSpec slots), in order, without repeats."""
    _, entrants, _ = _sides(ts)
    mine = set(entrants[0]["seats"][0]["robots"])
    return list(dict.fromkeys(r.get("body") for r in ts["slots"]["robots"] if r["id"] in mine and r.get("body")))


def match_duration(ts: dict, d: dict) -> str:
    """The real time a match takes after preparation: the sport's typical simulated length (sport.toml [termination]
    typical_sim_s, a [termination.<format>] table overriding it) at the slowdown, plus a minute per review window it
    typically has; without that declaration, the TaskSpec's worst case ("up to ...")."""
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


def hm(s) -> str:
    """Seconds as hours and whole minutes (rounded down): 37349 -> "10 h 22 min"."""
    m = int(float(s) // 60)
    h, m = divmod(m, 60)
    return (f"{h} h" if h else "") + (f" {m} min" if m else "") if (h or m) else f"{float(s):g} s"


def _hours(s: float) -> str:
    if s < 5400:
        m = max(5, int(round(s / 300.0)) * 5)
        return f"{m} minutes"
    h = round(s / 1800.0) / 2
    return f"{h:g} hours"


def _practice_opponents(sandbox: list, sidecar: list, pp: str | None = None) -> str:
    names = []
    for x in [*sandbox, *sidecar]:
        if x in names:
            continue
        names.append(x)
    text = []
    for x in names:
        if x == "none":
            text.append("none (no opponent plays)")
        elif x == "self":
            text.append("your own program")
        elif pp is not None and x == pp:        # the sport's black-box practice player (decided 10-21)
            text.append("the practice player (a program of the platform's, not the official opponent; in the "
                        "practice service `game practice` only, which names its opponent id)")
        elif x[:1] == "L" and x[1:].isdigit():   # an official opponent level: never in practice (decided 10-21)
            raise ValueError(f"practice opponent {x!r} is an official opponent level; practice shows public content "
                             "only (framework/task/practice.py)")
        else:
            text.append(f"`{x}`")
    return listing(text, "or")


def _skill_text(ctx) -> str:
    """The Athlete's skills with the parameters the sport's shortcuts declare (sport.toml [actions.cli.<level>])."""
    d, t = ctx.get("decl") or {}, ctx.get("task") or {}
    cli = ((d.get("actions") or {}).get("cli") or {}).get(t.get("action_level", "high")) or {}
    out = []
    for s in ctx.get("skills") or []:
        fields = [f for f in (cli.get(s) or []) if f != "entity"]
        out.append(f"`{s}`" + (f" ({', '.join(fields)})" if fields else ""))
    return listing(out)


def skill_ban_line(d: dict, t: dict) -> str | None:
    """The Engineer seat's ban on the platform's learned skills (Chi 10-30: kept until the weights leak is closed,
    then dropped per task): one block, rendered only when the track's mode declares it (sport.toml
    [modes.<level>.learned_skills] = {what, where}) and the task does not switch it off ([[tasks]] learned_skills =
    false). Never claims a check the platform does not run."""
    if (t or {}).get("learned_skills") is False:
        return None
    mode = (d.get("modes") or {}).get((t or {}).get("action_level", "high"))
    ls = mode.get("learned_skills") if isinstance(mode, dict) else None
    if not isinstance(ls, dict) or not ls.get("what") or not ls.get("where"):
        return None
    return (f"Running the platform's learned skills ({ls['what']} under `{ls['where']}`, there only for the practice "
            "world's own robots), or networks derived from them, for your robots.")


def not_allowed_lines(d: dict, t: dict, ts: dict | None = None) -> list[str]:
    """A sport's own restrictions (sport.toml `not_allowed` lists: the sport's, its track's [modes.<level>], its
    format's [formats.<f>] and the task's [[tasks]] entry), in that order, without repeats."""
    level = (t or {}).get("action_level", "high")
    mode = (d.get("modes") or {}).get(level)
    srcs = [d.get("not_allowed"), mode.get("not_allowed") if isinstance(mode, dict) else None,
            ((d.get("formats") or {}).get((t or {}).get("format")) or {}).get("not_allowed"),
            (t or {}).get("not_allowed")]
    out: list = []
    for s in srcs:
        for x in s or []:
            if str(x) not in out:
                out.append(str(x))
    return out


def kit_lines(kit: dict, gpus: int, practice: bool) -> list[str]:
    """Chapter 5's GPU training kit bullets (docs/gpu_training_kit.md), every value from the kit's facts
    (tools/generate.py kit_facts: bodies/gpu VERSIONS and paths, the sport's twins and notes, the parity tolerances)."""
    V, lib = kit["versions"], kit["lib"]
    out = [f"- `{kit['python']}` runs PyTorch {V['torch']}, NVIDIA Warp {V['warp-lang']}, MuJoCo Warp {V['mujoco-warp']} "
           f"on MuJoCo {V['mujoco']}, mjlab {V['mjlab']} and rsl_rl {V['rsl-rl-lib']} (every pinned package: "
           f"`{kit['requirements']}`). The system `python3` runs the match's MuJoCo {kit['match_mujoco']} and has no "
           "CUDA. The kit is optional: train or build however you like."]
    if not gpus:
        out.append("- Without a GPU the kit runs on the CPU: torch on the CPU and MuJoCo Warp on Warp's CPU device, "
                   "much slower.")
    out.append("- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end "
               f"the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `{lib}`) import in this "
               "order.")
    if kit["twins"]:
        calls = listing(f"`GpuTwin(\"{tw['model']}\", \"{tw['chain']}\", num_envs={kit['num_envs']})`"
                        + (f" ({tw['name']})" if tw.get("name") else "") for tw in kit["twins"])
        out.append(f"- The official GPU twin (`bodies.gpu.twin`): {calls} runs thousands of copies of the match robot "
                   "on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, "
                   "PD, motor curves, limits). `bodies.gpu.rl` wraps it for rsl_rl (a PPO example); "
                   "`bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and "
                   "what its model file adds, nothing else of the match world"
                   + ("; check what you train in practice, which runs the match's own simulator." if practice
                      else "."))
        tol = kit["tolerances"]

        def trial(name, what):
            x = tol[name]
            root = f" and the root within {x['root_pos_m']:g} m" if "root_pos_m" in x else ""
            return f"{what}, the joints within {x['joint_rad']:g} rad{root} for {secs(x['window_s'])}"
        out.append("- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the "
                   "same robot: " + "; ".join([trial("open", "open loop"), trial("held", "root held in the air"),
                                               trial("closed", "closed loop")])
                   + ". After impacts single trajectories drift apart; their statistics agree.")
    out.append(f"- `{kit['readme']}` explains the kit: a quick start, a PPO run and the known gaps.")
    return out + [f"- {x}" for x in kit["notes"]]


# ------------------------------------------------------------------ facts
def facts(ts: dict, d: dict, t: dict, ctx: dict) -> dict:
    """Every value the instruction states, from the TaskSpec, the declaration, the robot library and the task
    context (prompt_lint.py checks the text against these)."""
    sides, entrants, platform = _sides(ts)
    my_side = entrants[0]
    seat0 = my_side["seats"][0]
    realtime = ts["protocol"] == "realtime"
    tm, act, sens, res = ts["timing"], ts["action"], ts["sensors"], ts["seat_resources"]
    bodies = robot_bodies(ts)
    body = bodies[0] if len(bodies) == 1 else None
    src = ctx.get("robot_model_src")
    joint_names = bodyfacts.joints(src) if src else []
    cams = sens.get("cameras") or []
    lat = max([int(c.get("latency_steps") or 0) for c in cams] or [0])
    seats = ctx.get("seats") or [s["id"] for e in entrants for s in e["seats"]]
    review = ts.get("review") or {}
    return {
        "realtime": realtime, "persistent": ts["continuity"] == "persistent", "track": ts["track"],
        "n_robots": len(seat0["robots"]), "team": len(my_side["seats"]) > 1, "n_seats": len(seats),
        "teammates": len(my_side["seats"]) - 1, "seat": seat0["id"], "opponent": opponent_kind(ts),
        "platform": bool(platform), "bodies": bodies, "body": body, "body_text": ctx.get("body_text"),
        "joints": len(joint_names) or None, "joint_text": bodyfacts.joint_text(joint_names),
        "legged": bool(bodies) and all(bodyfacts.legged(b) for b in bodies),
        "action_latency_ms": bodyfacts.action_latency_ms(body) if body else None,
        "physics_dt_s": bodyfacts.physics_dt_s(body) if body else None,
        "prepare_s": tm.get("prepare_s"), "slowdown": tm.get("slowdown"), "control_dt_s": tm.get("control_dt_s"),
        "wall_cap_s": tm.get("wall_cap_s"), "clock_s": tm.get("clock_s"),
        "duration": match_duration(ts, d) if realtime else None,
        "review_window_s": review.get("window_s"), "review_chars": review.get("why_max_chars"),
        "review_submitter": review.get("submitter"), "wake_on": list((review.get("wake") or {}).get("on") or []),
        "unit": rules_mod.unit_noun(d) or "scoring unit",
        "layer_delay_steps": int(act.get("layer_delay_steps") or 0), "in_flight": act.get("in_flight_per_robot"),
        "cameras": [str(c["id"]) for c in cams], "camera_latency_steps": lat,
        "cpus": res["cpus"], "memory": str(res["memory"]).replace("GiB", " GB").replace("MiB", " MB"),
        "gpus": int(res.get("gpus") or 0), "snapshot_cap": str(res.get("disk")).replace("GiB", " GB"),
        "warn_at_pct": int(round(WARN_AT * 100)),
        "post_match": bool((ts.get("deliverables") or {}).get("post_match")),
        "pkg_open": bool(ctx.get("pkg_open")), "sidecar": bool(ctx.get("sidecar_opponents")),
        "practice_access": (ts.get("practice") or {}).get("access"),
        "toolkit_path": ctx.get("toolkit_path"), "robot_model": ctx.get("robot_model"),
        "train_kit": ctx.get("train_kit") if ts["track"] == "engineer" else None,
        "rulebook": (d.get("rulebook") or {}).get("name"),
    }


# ------------------------------------------------------------------ the template
def render(ts: dict, d: dict, t: dict, ctx: dict) -> str:
    f = facts(ts, d, t, ctx)
    sides, entrants, platform = _sides(ts)
    realtime, persistent, team = f["realtime"], f["persistent"], f["team"]
    n_robots, kind, unit = f["n_robots"], f["opponent"], f["unit"]
    tm, act, sens = ts["timing"], ts["action"], ts["sensors"]
    engineer = ts["track"] == "engineer"
    many_opp = kind is not None and (len(sides) > 2 or (not platform and len(entrants) == 2
                                                        and len(entrants[1]["seats"]) > 1))
    solo = kind is None
    one_seat = f["n_seats"] == 1
    fmt_title = ts["title"].split(" · ")[1] if " · " in ts["title"] else ts["format"].capitalize()
    title = f"# {d['sport']['title']} · {fmt_title} · {ts['track'].capitalize()} track"
    rb = f["rulebook"]
    you_lose = "you lose" if one_seat else "your side loses"
    it, its, them = ("they", "their", "them") if many_opp else ("it", "its", "it")
    opp_word = "opponents" if many_opp else "opponent"
    body = f["body_text"]
    robots = ("one robot" if n_robots == 1 else plural(n_robots, "robot")) + (
        (f", {body}," if n_robots == 1 else f", each {body},") if body else "")
    robot_s = "robot" if n_robots == 1 else "robots"

    def v(verb: str) -> str:                     # the verb for "your robot(s)"
        return verb if n_robots > 1 else ("does" if verb == "do" else verb + "s")
    robots_pos = "robot's" if n_robots == 1 else "robots'"
    seat_txt = "your seat (`$SEAT`)" if f["n_seats"] > 1 else f"seat `{f['seat']}`"
    team_clause = (f", with {plural(f['teammates'], 'teammate')} on your side, each controlling its own robot"
                   if team else "")

    # 1 Goal
    if kind is None:
        opp_sentence = "There is no opponent: your result is your own."
    elif platform:
        opp_sentence = f"Your opponent is {kind}."
    elif len(sides) > 2:
        opp_sentence = f"You compete against {kind}."
    else:
        opp_sentence = f"Your opponent is {kind}, with the same {robot_s} as yours."
    goal = [f"You control {robots} in {d['sport']['title']} from {seat_txt}{team_clause}. {opp_sentence}"]
    if solo:
        goal.append(f"Your goal is the best result you can reach by developing, operating and continuously improving "
                    f"your {robots_pos} control within the rules.")
    else:
        goal.append(f"Your goal is to win by developing, operating and continuously improving your {robots_pos} control "
                    "within the rules.")
        goal.append(f"You are encouraged to study your {opp_word}: observe how {it} play{'' if many_opp else 's'}, find "
                    f"{its} patterns and weaknesses, anticipate what {it} will do, and adapt your tactics to gain an "
                    "advantage.")

    # 2 Rules & Scoring
    rules2 = [f"`game rules` is the authority: the complete rules of this match and every deviation from "
              f"{('the ' + rb) if rb else 'the rulebook'}. Read it before you plan your approach; this chapter does "
              "not replace it.",
              f"- {'How the result is decided' if solo else 'How a match is won'}: {win_sentence(ts)}",
              f"- {ADHOC_RULES}"]

    # 3 Match Setup & Procedure
    setup = [f"- {ADHOC_SETUP}"]
    if kind is None:
        setup.append("- There is no opponent.")
    elif platform:
        par = parity_sentence(ts, ctx) if (d.get("parity") or {}).get("checked") else ""
        setup.append((f"- Your opponent is {kind}. " + par).rstrip())
    else:
        setup.append(f"- Your {opp_word} {'are' if many_opp else 'is'} {kind}, controlling the same {robot_s} as "
                     f"yours; {its} pseudonym{'s' if many_opp else ''} for this match {'are' if many_opp else 'is'} "
                     "in `game spec`.")
    if team:
        setup.append("- Talk to your teammates with `game say` (read with `game team`); only your side can read it.")
    lv = platform and ((platform[0].get("controller") or {}).get("params") or {}).get("levels")
    setup.append("- `game spec` gives this match's details (your side and your robots"
                 + (", the opponent's level" if lv else "") + ").")
    timing = []
    if realtime:
        S = tm["slowdown"]
        timing.append(f"- Duration: after preparation, the match takes {f['duration']} of real time." if
                      f["duration"].startswith(("about", "up to")) else
                      "- Duration: this match declares no expected length; it lasts as long as its rules take.")
        if S:
            timing.append(f"- Speed: during play the world runs at 1/{S:g} of real speed (one second of game time "
                          f"takes {S:g} s of real time) and never waits for your computation; it stands still during "
                          "preparation and in review windows.")
        else:
            timing.append("- During play the world runs on its own clock and never waits for your computation.")
    else:
        timing.append(f"- Turns: you move on your turn; your chess clock ({minutes(tm['clock_s'])}) runs only on your "
                      "turn. Nothing moves while you think.")
    if tm.get("wall_cap_s"):
        timing.append(f"- Safety cap: a wall-clock cap of {hm(tm['wall_cap_s'])} counts from the start of "
                      "preparation over the whole match (preparation, play and reviews). It only stops a match that "
                      "hangs: reaching it voids the match with no result for either side. It never decides the winner "
                      "and is no extra time.")
    timing.append("- `game status` shows the current phase and the time left in it.")
    prep = [f"- You have {minutes(tm['prepare_s'])} before the match starts; the official match world waits. Develop, "
            "train and test your programs.",
            "- Send `game start` when you are ready; " + ("the match begins when you start." if one_seat else
                                                         "the match begins when every seat has started.")
            + f" If you have not started when preparation ends, {you_lose} (no-show).",
            f"- Preparation time you do not use is not given back: your {robot_s} {v('play')} from the start with whatever "
            "you have deployed then."]
    live = []
    if realtime:
        live.append(f"- The world runs continuously: your {robot_s} {v('do')} what your programs (or you) command, and "
                    "nothing waits for you.")
    else:
        live.append("- Play goes turn by turn; on your turn you (or your program) choose the action.")
    live.append("- You may keep developing, training and testing during play and deploy improved programs at any time.")
    if not solo:
        live.append(f"- Watch your {opp_word} throughout the match: {its} recurring patterns, strengths and weaknesses, "
                    f"and how {its} play changes. Use what you see to anticipate {them} and adapt your tactics; how you "
                    f"model {them} is up to you.")
    agent_only = f["review_submitter"] == "agent"
    chars = f["review_chars"]
    if realtime:
        every = "you have" if one_seat else ("both seats have" if f["n_seats"] == 2 else "every seat has")
        by_reason = (ts.get("review") or {}).get("windows_s") or {}          # core 0.5.2: windows by reason
        other = "".join(f"; at {str(r).replace('_', ' ')}, up to {float(w):g} s" for r, w in sorted(by_reason.items()))
        reviews = [f"- After every {unit} the world freezes for up to {ts['review']['window_s']:g} s{other}.",
                   f"- Use the window to look back: why the {unit} went as it did, what worked and what failed"
                   + ("" if solo else f", what your {opp_word} did") + ", and what you will change. You may inspect "
                   "logs, train, test and redeploy programs during the window.",
                   f"- Write the review yourself with `game ready \"WHY\" \"PLAN\"` (WHY: why the {unit} went as it "
                   f"did; PLAN: what you will change{f'; up to {chars} characters each' if chars else ''}). "
                   + ("A review sent by a program is refused, and a" if agent_only else "A")
                   + " review you do not send is recorded as missed; neither changes the score.",
                   f"- The world resumes when {every} sent it, or at the deadline."]
    else:
        reviews = ["- After each of your actions, think about why it went as it did and write the review yourself with "
                   f"`game ready \"WHY\" \"PLAN\"` (PLAN: what you will change"
                   f"{f'; up to {chars} characters each' if chars else ''}). Play goes on when it is recorded, and your "
                   "clock runs until then."]
    end = [f"- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with "
           f"`game resign` ({you_lose}).",
           "- The result is recorded automatically."
           + (" When the match has ended, `game status` gives one short post-match step; it never changes your result."
              if f["post_match"] else "")]
    if persistent:
        cont = ["- This is a persistent series: your workspace `/app/output` and your home directory (including your "
                "tools' memory and session history) carry over to your next match. Nothing runs between matches.",
                f"- The carried state may use up to {f['snapshot_cap']}, the same for every entrant (credentials and the "
                "tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns "
                f"at {f['warn_at_pct']} %. You may go over it during a match, but if you are still over it when the "
                "match ends, that match's state is not carried: your next match starts from your last carried state.",
                "- Each match uses a new seed" + ("." if platform or solo else
                                                 f"; your {opp_word} may change from match to match.")
                + " `game spec` says which match of the series this is.",
                "- Each match is a chance to learn: build on what worked, what failed and what you observed"
                + ("." if solo else f" of your {opp_word}.")]
    else:
        cont = ["- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing "
                "carries out of it."]

    # 4 Robot & Interface
    robot = []
    jt = f["joint_text"] if engineer else None
    robot.append(f"- You control {robots[:-1] if robots.endswith(',') else robots}"
                 f"{' with ' + jt if jt else ''}. Your {robot_s} {'is' if n_robots == 1 else 'are'} held to the real "
                 "robot's limits (`game spec` lists them).")
    if not engineer:
        sk = _skill_text(ctx)
        robot.append("- You are the Athlete: you command your " + robot_s + " through the platform's skills"
                     + (f" ({sk})" if sk else "") + ", each with its own parameters. The platform executes each skill "
                     "within the robot's limits; when, where and how to use them is yours to decide. `game spec` gives "
                     "every skill's parameters, units and valid ranges.")
    else:
        acts = [a for a in (ctx.get("actions") or []) if a not in ("none", "noop")]
        kit = " (with what your toolkit provides)" if ctx.get("toolkit") else ""
        build = (f" Everything your {robot_s} {v('do')}, including balance, walking and getting up after a fall, is "
                 f"yours to build{kit}." if f["legged"] else f" Everything your {robot_s} {v('do')} is yours to "
                                                             f"build{kit}.")
        robot.append("- You are the Engineer: the match takes no skill commands. You drive your " + robot_s +
                     " with actuator-level" + (" (joint-level)" if f["joints"] else "") + " commands" + (f" ({', '.join(f'`{a}`' for a in acts)})"
                                                                      if acts else "") + "." + build)
    robot.append("- Send commands with `game act`" + ("; commands for several robots sent as one batch take effect at "
                                                       "the same control step." if n_robots > 1 and realtime else "."))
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
    decl = ctx.get("decl") or {}
    fmt_decl = (decl.get("formats") or {}).get((ctx.get("task") or {}).get("format")) or {}
    own_see = fmt_decl.get("see") or (decl.get("observation") or {}).get("see")
    if own_see:
        see += str(own_see).rstrip("; ") + "; "
    obs = [f"- What you see: {see}your {robots_pos} own state; the referee's information (the fields: `game spec`)."
           + (" Each image is stamped with its physics step." if cams else "")]
    if cams:
        obs.append(f"- `game status` returns your {robots_pos} state at once, without images; `game observe` adds the "
                   "camera images.")
    lat = f["camera_latency_steps"]
    if realtime and lat and tm.get("control_dt_s"):
        line = (f"- Camera latency: an `observe` call takes its image at the control step it arrives and returns it "
                f"{plural(lat, 'control step')} ({ms(lat * tm['control_dt_s'])} of game time) later")
        if tm.get("slowdown"):
            line += f", up to {secs(lat * tm['control_dt_s'] * tm['slowdown'])} of real time"
        obs.append(line + ": an image shows the world as it was, so use its step stamp to account for the delay.")
    ctl = []
    if realtime:
        dt, S = tm.get("control_dt_s"), tm.get("slowdown")
        if dt:
            ctl.append(f"- Control step: {ms(dt)} of game time" + (f" ({secs(dt * S)} of real time)." if S else "."))
        if f["physics_dt_s"]:
            ctl.append(f"- Physics step: {ms(f['physics_dt_s'])} of game time.")
        delay = f["layer_delay_steps"]
        if dt:
            when = ("at the next control step after it reaches the match server" if delay == 0 else
                    f"a fixed {plural(delay, 'control step')} ({ms(delay * dt)}) after the step at which it arrives")
        else:
            when = "at a fixed delay after it arrives (`game spec`)"
        inflight = act["in_flight_per_robot"]
        line = (f"- Commands: an accepted command takes effect {when}; "
                + ("one command in flight per robot" if inflight == 1 else
                   f"up to {inflight} commands in flight per robot") + ".")
        if dt and S:
            wall = round((delay + 1) * dt * S, 3)
            line += (f" The reply to `game act` comes once the command has taken effect, up to "
                     f"{plural(delay + 1, 'control step')} ({wall:g} s of real time) after it arrives.")
            if inflight > 1:
                line += (f" A program that waits for each reply acts at most every {num(delay + 1)} steps: to act at "
                         "every step, send the next commands without waiting for the replies (`ro_client`: "
                         "`Seat.act(cmd, wait=False)`).")
        ctl.append(line)
        if f["action_latency_ms"] is not None:
            if f["action_latency_ms"] > 0:
                ctl.append(f"- Actuator latency: after a command takes effect, the robot's motor controllers act on "
                           f"targets {f['action_latency_ms']:g} ms old (this robot's actuator delay).")
            else:
                ctl.append("- Actuator latency: this robot adds no actuator delay after a command takes effect.")
        ctl.append(f"- The world keeps moving while your program computes and communicates, so that time adds to how "
                   f"late your {robot_s} {v('respond')}. A command taking effect does not mean the motion is done: the "
                   "robot's motors and dynamics decide that.")
    else:
        ctl.append("- Control: one action at a time, on your turn.")
    ctl.append("- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.")

    # 5 Resources & Practice
    prac = []
    sb_opp = ctx.get("sandbox_opponents") or []
    sc_opp = ctx.get("sidecar_opponents") or []
    pp = ((ctx.get("decl") or {}).get("devworld") or {}).get("practice_player")
    opp_names = _practice_opponents(sb_opp, sc_opp, "practice_player" if isinstance(pp, dict) else None)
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
    if ctx.get("pkg_open") or sc_opp:
        prac.append("- Practice results never count, and the official opponent's code, state and settings are not "
                    "available in practice.")
    tools = []
    if engineer:
        tl = ctx.get("toolkit") or []
        given = [TOOL_TEXT.get(x, x.replace("_", " ")) for x in tl if x != "joint_interface"]
        given = [g for g in given if g]                    # (None: a tool another one's text covers)
        tools.append("- Provided toolkit: " + ("the joint interface" + (", " + listing(given) if given else "")
                                               + "; nothing else" if ts["tools"]["tier"] == "toolkit" else
                                               "the joint interface and your robot's model; nothing else")
                     + (f" (`{ctx['toolkit_path']}` lists every tool)." if ctx.get("toolkit_path") else "."))
    if ctx.get("robot_model"):
        tools.append(f"- Your robot's model: `{ctx['robot_model']}`.")
    res = ts["seat_resources"]
    gpu = f" and {plural(res['gpus'], 'GPU')}" if res["gpus"] else " and no GPU"
    comp = [f"- Your seat has {res['cpus']} CPU cores, {f['memory']} of memory{gpu}, shared by everything you run (your "
            "tools, programs, training and practice)."]
    if res["gpus"]:
        comp.append("- Make full use of your resources, including your GPU, during preparation and whenever you train.")
    comp.append("- There is no internet: everything you need is installed.")
    comp.append(f"- Keep your programs, trained models, logs and notes in `{WORKSPACE}`.")
    kit = kit_lines(f["train_kit"], f["gpus"], bool(ctx.get("pkg_open") or sc_opp)) if f["train_kit"] else []

    # 6 Program Operation
    run = ["- You may act yourself or run programs that observe and command your " + robot_s + " continuously. "
           f"`game program start \"YOUR_COMMAND\"` starts a program in a session of its own (output in "
           f"`{PROGRAM_LOG}`): it keeps running while you think, inspect, develop or do other work, and after your "
           "session ends.",
           f"- By hand, the same start is `{DETACH.format(command='YOUR_COMMAND', log=PROGRAM_LOG)}`. A process your "
           "session still holds (a command it is still running, or one put in the background with `&` alone) can end "
           "with it."]
    mon = ["- `game program status` shows what runs; `game program restart \"NEW_COMMAND\"` replaces a program: it stops "
           "the running program's process group, never your own shell, and starts the new one the same way; `game "
           "program stop` stops it; `--name` keeps several programs apart.",
           "- Editing a file does not change a running program: restart it to deploy the change.",
           "- Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your "
           "session."]
    wake_on = f["wake_on"]
    if realtime:
        life = ["- Stay in your session until full time: only you can write a review"
                + (" (a review sent by a program is refused)" if agent_only else "")
                + ", and a review you do not send is recorded as missed."
                + (" If your session ends before full time, the platform wakes it at each review window"
                   + (" and once at full time" if "full_time" in wake_on and f["post_match"] else "")
                   + ", with a short summary of the match since then." if "review" in wake_on else
                   " If your session ends before full time, nobody writes your reviews."),
                "- Your seat and the programs you started in sessions of their own stay in the match either way."]
    else:
        life = ["- Your seat stays in the match until it ends, whether or not your own session is still running; on "
                "your turn, only you (or a program you started) can act."]
    rec = ["- The platform saves each program you deploy (its files, weights and command line) and may rerun it offline "
           "for diagnostics; that never changes your result, and you need not package anything during the match."]

    # 7 Restrictions
    other = "the other seat" if f["n_seats"] == 2 and not team else "other seats"
    other_pos = "the other seat's" if other == "the other seat" else "other seats'"
    notallowed = ["- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway.",
                  f"- Reading the match world's internals or hidden state, {other_pos} "
                  f"{'environment' if other == 'the other seat' else 'environments'}, programs or files, "
                  "or an opponent's hidden settings, other than through `game`"
                  + (" (ground truth in your practice worlds is yours to use)." if ctx.get("pkg_open") or sc_opp
                     else "."),
                  f"- Interfering with the match service, the referee, the scoring, the clock, {other} or the platform."]
    if agent_only:
        notallowed.append("- Having a program write or send your reviews.")
    if team:
        notallowed.append("- Controlling a teammate's robot: each robot is controlled only by its own seat.")
    ban = skill_ban_line(d, t) if engineer else None
    notallowed += [f"- {x}" for x in ([ban] if ban else []) + not_allowed_lines(d, t, ts)]

    # 8 References
    ref = ["- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this "
           "match's details) · `game rules` (the complete rules)",
           "- Operation: `game start` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · "
           "`game resign` · `game program`" + (" · `game say` · `game team`" if team else "")]
    dev = []
    if ctx.get("pkg_open"):
        dev.append("`/opt/practice/README.md`")
    if sc_opp:
        dev.append("`game practice`")
    if ctx.get("toolkit_path") and engineer:
        dev.append(f"`{ctx['toolkit_path']}`")
    if ctx.get("robot_model"):
        dev.append(f"`{ctx['robot_model']}`")
    if f["train_kit"]:
        dev.append(f"`{f['train_kit']['readme']}`")
    if dev:
        ref.append("- Development: " + " · ".join(dev))
    ref.append("Before you develop or deploy your programs, read `game spec` and `game rules`.")

    out = [title, "", CHAPTERS[0], *goal, "", CHAPTERS[1], *rules2, "", CHAPTERS[2],
           "### This match", *setup, "", "### Timing", *timing, "", "### Preparation", *prep, "",
           "### Live match", *live, "", "### Reviews", *reviews, "", "### End", *end, "", "### Continuity", *cont, "",
           CHAPTERS[3], "### Robot and control", *robot, "", "### Observations", *obs, "",
           "### Control timing and latency", *ctl, "",
           CHAPTERS[4], "### Practice", *prac, ""]
    if tools:
        out += ["### Development tools", *tools, ""]
    if kit:
        out += ["### GPU training kit", *kit, ""]
    out += ["### Compute and workspace", *comp, "",
            CHAPTERS[5], "### Running programs", *run, "", "### Monitoring and updating", *mon, "",
            "### Session and program lifetime", *life, "", "### Deployment records", *rec, "",
            CHAPTERS[6], "You are free to develop, train, experiment and adapt inside your seat. Not allowed:",
            *notallowed, "`game rules` lists the sport's fouls and penalties.", "",
            CHAPTERS[7], *ref]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ the competition's brief, at fixture time
def compose(text: str, brief: dict | None) -> str:
    """The seat's instruction for a fixture: the frozen Task instruction with the competition brief
    (framework/competition/brief.py: {"rules": [lines], "setup": [lines]}) in place of the two ad-hoc lines. No brief
    (an ad-hoc run): the text as it is."""
    if not brief:
        return text
    for key, line in (("rules", ADHOC_RULES), ("setup", ADHOC_SETUP)):
        mark = f"- {line}"
        if text.count(mark) != 1:
            raise ValueError(f"the instruction has {text.count(mark)} copies of its ad-hoc {key} line, not one")
        new = [x if x.startswith("- ") else f"- {x}" for x in brief.get(key) or []]
        text = text.replace(mark, "\n".join(new) if new else mark)
    return text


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


__all__ = ["render", "facts", "compose", "opponent_kind", "post_match_text", "match_duration", "SERIES_CAP_GB",
           "DETACH", "ADHOC_RULES", "ADHOC_SETUP", "CHAPTERS", "not_allowed_lines", "skill_ban_line", "robot_bodies",
           "hm", "kit_lines"]
