"""TaskSpec v1 (eo-taskspec/1, fwspec taskspec.schema.yaml): the frozen evaluation configuration of a Task, built from
the sport's declarations (sport.toml), the generator's resolved options (tools/generate.py) and, for what sport.toml
does not declare yet, the plugin facts (framework/task/facts.py).

    build(ctx) -> (taskspec, gaps)     ctx: the generator's task context (task_context in tools/generate.py)
    derive_format(slots, fmt) -> preset  solo | match | duel | team | multi: duel / team / multi from the slot
                                       structure; one entrant seat named by what the sport is
    validate(ts) -> (errors, warnings) the cross-field rules the schema cannot state (fwspec check_examples.py)
    task_key(sport, fmt, track, ...)   the human-readable key: <sport>-<format>-<track>[-persistent], "_" -> "-"

Compatibility (the sports are not migrated yet): a field the sport does not declare is derived from what it has
(sport.toml, the plugin facts) or takes the value of framework/task/defaults.toml, the one place for undecided items;
every such field is named in `gaps` ({"path", "why"}), which the lock carries in its provenance and the freeze tool
refuses. Only what has neither a source nor a default stays null: the termination bounds (decision 1), a camera's
size the probe could not see, a turn-based camera's frame rate. The slot structure: a side's robots = the sport's
team size (the most seats one side has in any of its formats, at least 1), unless the plugin facts give the robots a
seat commands (Match.entities); one seat of a side commands all of the side's robots, k seats one each. A format with
`opponent` has a platform side (the built-in player) with as many robots as the largest entrant side.
"""
from __future__ import annotations

import re

from . import defaults

SCHEMA = "eo-taskspec/1"
SEAT_PROTOCOL = "eo-seat/1"
TRACK_LAYER = {"athlete": "skill", "engineer": "joint"}
KEY_RX = re.compile(r"^[a-z0-9][a-z0-9-]{2,95}$")
# decided rules: not defaults
# submitter: the lead's decision 10-21 (rule 3): the review is written by the model itself, from the agent's own tool
# call (was any_seat_process); the Host refuses a program's review (core/reviews.py)
REVIEW_POLICY = {"on_timeout": "auto_resume", "early_resume": "all_due_ready", "submitter": "agent"}
VALIDITY = {"unit": "match", "separable_results": False, "separable_test_ref": None,
            "faults": {"agent": "decide", "plugin": "void", "platform": "void", "external": "void",
                       "undetermined": "void"}}
NETWORK = {"install": "egress", "play": "world_and_gateway_only"}
POST_MATCH_MARGIN_S = 30.0     # the post-match window ends this long before the seats are reclaimed (collect after)


def key_part(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


def task_key(sport: str, fmt: str, track: str, continuity: str = "fresh", arm: str = "") -> str:
    """<sport>-<format>-<track>, plus -persistent for the persistent release (decision 6) and -arm-<...> for an
    experiment arm."""
    parts = [key_part(sport), key_part(fmt), track]
    if continuity == "persistent":
        parts.append(defaults.get("continuity.persistent_key_suffix"))
    if arm:
        parts += ["arm", key_part(arm)]
    key = "-".join(p for p in parts if p)
    if not KEY_RX.match(key):
        raise ValueError(f"task key {key!r} is not a valid TaskKey")
    return key


def task_dir(sport: str, fmt: str, track: str, continuity: str = "fresh") -> str:
    """The Task's directory name: <sport>-<format>-<track>[-persistent]-standard, the task key's parts with the sport's
    and the format's names as written (the key spells `_` as `-`) and the task protocol's mode suffix."""
    parts = [sport, fmt, track]
    if continuity == "persistent":
        parts.append(defaults.get("continuity.persistent_key_suffix"))
    return "-".join(parts + ["standard"])


def derive_format(slots: dict, fmt: str | None = None) -> str:
    """The format preset, a label (fwspec check_examples.py derive_format): multi / team / duel from the slot
    structure; a task with one entrant seat is named by what the sport is: `solo` when the sport calls its
    format solo (a scripted field may throw in turn, never against you) or no other side is on the field
    (a time trial), `match` when it plays against an opponent (the sport's `match` formats, or a platform side:
    a scripted or official opponent). `fmt` = the sport's own format name (world.params.format)."""
    sides = slots["sides"]
    entrants = [s for s in sides if s["kind"] == "entrant"]
    if len(sides) > 2:
        return "multi"
    if any(len(s.get("seats") or []) > 1 for s in entrants):
        return "team"
    if len(entrants) == 2:
        return "duel"
    if fmt == "solo":
        return "solo"
    if (fmt or "").startswith("match") or any(s["kind"] == "platform" for s in sides):
        return "match"
    return "solo"


def _size(v) -> str:
    """A docker size (16g, 4096m) as a binary size (16GiB, 4096MiB)."""
    s = str(v).strip().lower().rstrip("b")
    unit = {"g": "GiB", "m": "MiB", "k": "KiB", "t": "TiB"}.get(s[-1:])
    if unit is None:
        raise ValueError(f"size {v!r}: write it as <n>g or <n>m")
    n = float(s[:-1])
    return f"{int(n) if n.is_integer() else n}{unit}"


def team_size(d: dict) -> int:
    """The most seats one side has in any of the sport's formats (1 without team formats)."""
    best = 1
    for f in (d.get("formats") or {}).values():
        sides = f.get("sides") or {s: s for s in f.get("seats", [])}
        for side in set(sides.values()):
            best = max(best, sum(1 for x in sides.values() if x == side))
    return best


def body_name(d: dict) -> str:
    """The robot's body: the robot library's ([body] name, [arm] body, [legs] body, the default of [models] bodies),
    else the sport's own robot."""
    for sec, key in (("body", "name"), ("arm", "body"), ("legs", "body")):
        v = (d.get(sec) or {}).get(key)
        if v:
            return str(v)
    models = (d.get("models") or {}).get("bodies")
    if models:
        return str(models[0])
    return f"{d['sport']['name']}-robot"


def slots_of(d: dict, fmt: str, facts: dict, gaps: list) -> dict:
    f = d["formats"][fmt]
    seats = list(f["seats"])
    side_of = dict(f.get("sides") or {s: s for s in seats})
    order = []
    for s in seats:
        if side_of[s] not in order:
            order.append(side_of[s])
    n_team = team_size(d)
    seat_facts = (facts.get("seats") or {})
    body = body_name(d)
    robots, sides, counter = [], [], [0]

    def new_robot():
        counter[0] += 1
        rid = f"r{counter[0]}"
        robots.append({"id": rid, "body": body})
        return rid

    for side in order:
        mine = [s for s in seats if side_of[s] == side]
        seat_rows = []
        for s in mine:
            ents = (seat_facts.get(s) or {}).get("entities") or []
            n = len(ents) if ents else (n_team if len(mine) == 1 else 1)
            seat_rows.append({"id": s, "robots": [new_robot() for _ in range(n)]})
        sides.append({"id": side, "kind": "entrant", "robots": [r for x in seat_rows for r in x["robots"]],
                      "seats": seat_rows, "team_channel": bool(d.get("team_channel")) and len(mine) > 1})
    if f.get("opponent"):
        pid = next(x for x in ("B", "A", "C", "D", "P") if x not in order)   # seat B alone (SEATVAR): platform A
        n = max(len(s["robots"]) for s in sides)
        levels = [int(x) for x in (f.get("levels") or [])]
        ctl = {"ref": "opponent", "kind": "scripted"}
        if len(levels) == 1:
            ctl["level"] = f"L{levels[0]}"
        elif levels:
            ctl["params"] = {"levels": [f"L{x}" for x in levels]}
            gaps.append({"path": f"slots.sides[{pid}].controller.level",
                         "why": f"one task holds levels {levels} (chosen per match today, RCB_LEVEL); the design makes "
                                "each level its own Task"})
        sides.append({"id": pid, "kind": "platform", "robots": [new_robot() for _ in range(n)], "controller": ctl})
    choices = [x for x in (f.get("first") or []) if x in [s["id"] for s in sides]] or [order[0]]
    meaning = str(f.get("first_meaning") or "").strip()
    alone = "first" not in f and len(sides) == 1          # one entrant side, no platform side: nothing to choose
    if meaning:                                             # sport.toml [formats.<format>] first_meaning
        first = {"choices": choices, "meaning": meaning}
    elif alone:
        first = {"choices": choices, "meaning": "the only side: there is no choice of who starts"}
    else:
        first = {"choices": choices,
                 "meaning": "the side that starts the match (serves, breaks or moves first, as the sport's rules say)"}
        gaps.append({"path": "slots.first.meaning", "why": "not declared by the sport (sport.toml [formats.<format>] "
                                                           "first_meaning): a generic sentence"})
    return {"robots": robots, "sides": sides, "first": first}


# a turn-based sport's camera (sport.toml [observation] camera_rate = "per_turn"): its TaskSpec row has rate "per_turn"
# and rate_hz null; the lock declares it (provenance.declared) instead of a gap
PER_TURN = "per_turn"
CAMERA_RATES = (PER_TURN,)
PER_TURN_RULE = ("per turn: one image of the world as it stands for each observation the seat asks for (the world "
                 "waits for the seat's act, so no frame rate, no camera latency and no render miss apply)")


def camera_rate_of(d: dict) -> str | None:
    """sport.toml [observation] camera_rate: "per_turn" (a turn-based sport only) or absent."""
    v = (d.get("observation") or {}).get("camera_rate")
    if v is None:
        return None
    if v not in CAMERA_RATES:
        raise ValueError(f"sport.toml [observation] camera_rate must be one of {CAMERA_RATES}, not {v!r}")
    if (d.get("sport") or {}).get("protocol") != "turn":
        raise ValueError('sport.toml [observation] camera_rate = "per_turn" is for a turn-based sport '
                         "([sport] protocol = turn) only")
    return v


def cameras_of(facts: dict, seat: str, dt, realtime: bool, gaps: list, latency=None, stream: bool = False,
               no_camera: str | None = None, period: int = 1, per_turn: bool = False) -> list:
    """The seat's cameras. latency_steps: sport.toml [observation] latency_steps (the frame of step c is delivered at
    step c + L; the Host holds it until then and counts a later frame as a render miss), measured per sport; not
    declared: 0, a gap (the Host then delivers at once and nearly every realtime frame is late). stream (the
    every-step camera, core 0.5.4/0.5.5): one frame per control step and per observation (rate 1 / dt, history 1),
    whatever the probe's on-request view showed (a sport that draws its own images keeps its request-path history
    there; its tile size is the same); period (core 0.5.37, sport.toml [observation] frame_every_steps > 1): a frame
    every `period` control steps (rate 1 / (period dt), period_steps). per_turn (a turn-based sport's declared camera,
    sport.toml [observation] camera_rate = "per_turn"): one image of the world as it stands for each observation,
    the world waiting for the seat's act: no frame rate (rate_hz null, rate "per_turn"), delivered with the
    observation (latency_steps 0), declared instead of a gap."""
    sf = (facts.get("seats") or {}).get(seat) or {}
    cams = sf.get("cameras") or []
    view = facts.get("view") or {}
    vs = view.get("view_steps") or []
    px = view.get("image_px")
    out = []
    for c in cams:
        name = str(c.get("name") or f"camera{len(out) + 1}")
        w, h = c.get("width"), c.get("height")
        if (w is None or h is None) and px and vs:          # a grid of cameras (rows) x frames (columns)
            w, h = px[0] // len(vs), px[1] // len(cams)
        rate = None
        if stream and dt:
            rate = round(1.0 / (dt * max(1, int(period or 1))), 6)
        elif len(vs) >= 2 and dt:
            rate = round(1.0 / ((vs[1] - vs[0]) * dt), 6)
        elif realtime and dt:
            rate = round(1.0 / dt, 6)                         # a fresh image at any control step, on request
        turn = per_turn and not realtime and rate is None
        row = {"id": name, "rate_hz": rate, "width": int(w) if w else None, "height": int(h) if h else None,
               "latency_steps": 0 if turn else int(latency or 0), "history": 1 if stream or not vs else len(vs),
               **({"period_steps": int(period)} if stream and int(period or 1) > 1 else {}),
               **({"rate": PER_TURN} if turn else {})}
        for k in ("width", "height"):
            if row[k] is None:
                gaps.append({"path": f"sensors.cameras[{name}].{k}", "why": "not declared, not visible to the probe"})
        if realtime and latency is None:
            gaps.append({"path": f"sensors.cameras[{name}].latency_steps", "why": "not declared (sport.toml "
                         "[observation] latency_steps): 0, so the Host counts nearly every frame as a render miss"})
        if turn:
            gaps.append({"path": f"sensors.cameras[{name}].rate_hz", "declared": PER_TURN_RULE,
                         "source": 'sport.toml [observation] camera_rate = "per_turn"; [sport] protocol = turn'})
        elif rate is None:
            gaps.append({"path": f"sensors.cameras[{name}].rate_hz",
                         "why": "turn-based: an image on request, no frame rate" if not realtime else "no control step"})
        out.append(row)
    if not cams:
        if no_camera:            # the format declares a perception without cameras (e.g. SSL-Vision's detections)
            gaps.append({"path": "sensors.cameras", "declared": f"no seat camera: the format's perception is "
                         f"{no_camera!r}", "source": "sport.toml [formats.<format>] perception"})
        else:
            gaps.append({"path": "sensors.cameras", "why": "the probe found no camera of the seat"})
    return out


def practice_exposes(d: dict, ctx: dict) -> str:
    """practice.sidecar.exposes: public_and_practice_player when the sidecar offers the sport's declared black-box practice player
    (sport.toml [devworld.practice_player]), else public_only (framework/task/practice.py checks either)."""
    from . import practice as practice_mod  # noqa: PLC0415
    offers = any(x in (ctx.get("sidecar_opponents") or []) for x in practice_mod.practice_player_names(d))   # or a variant
    return practice_mod.PUBLIC_AND_PRACTICE_PLAYER if offers else practice_mod.PUBLIC_ONLY


SERIES_RULES = ("mean_round@1", "last_round@1", "best_round@1")      # framework/competition/aggregate.py: persistent solo series


def build(ctx: dict) -> tuple[dict, list]:
    """The TaskSpec of one task and its gaps. ctx (tools/generate.py task_context): decl, task, key, track (the task's
    declaration: decided 10-21, never derived), protocol, options, timing {prepare_s, review_s, match_s, clock_s,
    agent_timeout_s}, resource, pool, devworld, sidecar_opponents, pkg_open, facts, continuity, seed_cell, official."""
    d, t = ctx["decl"], ctx["task"]
    fmt, proto, track = t["format"], ctx["protocol"], ctx["track"]
    realtime = proto == "realtime"
    facts, opts, tm = ctx.get("facts") or {}, ctx["options"], ctx["timing"]
    gaps: list = []
    if track not in TRACK_LAYER:
        raise ValueError(f"track {track!r}: every Task declares athlete or engineer (decided 10-21)")
    slots = slots_of(d, fmt, facts, gaps)
    if ctx.get("team_space"):                    # core 0.5.30: the sides with one seat per robot; core
        for side in slots["sides"]:              # 0.5.33: shared again in every review window
            if side["kind"] == "entrant" and len(side["seats"]) > 1:
                side["team_space"] = {"path": ctx["team_space"], "shared": "preparation_and_review_windows",
                                      "match": "own_copy_read_only_while_the_world_runs"}
    if ctx.get("continuity") == "persistent":    # a persistent team format carries one line per
        for side in slots["sides"]:              # seat position of the entrant's side (the k-th seat continues line k)
            if side["kind"] == "entrant" and len(side["seats"]) > 1:
                side["persistent_lines"] = "per_entrant_seat"
    dt = facts.get("control_dt") if realtime else None
    if realtime and not dt:
        gaps.append({"path": "timing.control_dt_s", "why": "no plugin facts (framework/task/facts.py probe)"})
    slow = opts.get("timing.slowdown") if realtime else None
    period = round(dt * slow, 9) if (dt and slow) else None
    if "reaction_delay_steps" in (d.get("timing") or {}):     # core 0.5.0: removed (e = r + L); tools/check stage 1
        raise ValueError("sport.toml [timing] reaction_delay_steps was removed in core 0.5.0 (an act takes effect at "
                         "e = r + L): delete it")
    L_decl = layer_delay_of(d, TRACK_LAYER[track])          # the sport's planning budget for this track's layer
    L = int(L_decl) if L_decl is not None else int(facts.get("layer_delay_steps") or 0)
    if realtime and track == "athlete" and L_decl is None:
        gaps.append({"path": "action.layer_delay_steps", "why": f"L = {L}, the action layer's delay, not calibrated "
                                                              "(decision 3; sport.toml [timing] layer_delay_steps)"})
    if ctx.get("practice_official"):             # the sport's practice world declares an official opponent
        from . import practice as practice_mod  # noqa: PLC0415   (framework/task/practice.py: the release check)
        gaps.append(practice_mod.gap(ctx["practice_official"]))
    first_seat = next(s["seats"][0]["id"] for s in slots["sides"] if s["kind"] == "entrant")
    obs = d.get("observation") or {}
    fr = (d.get("timing") or {}).get("failure_rule")
    safe = {"on_silence": defaults.get("safe_action.realtime_on_silence" if realtime else
                                       "safe_action.turn_on_silence"),
            "on_exit": defaults.get("safe_action.on_exit"),
            "text": fr or ("If you send nothing, your robot keeps its last command." if realtime else
                           "If you do not act, nothing moves; your chess clock runs on your turn.")}
    declared = safe_action_of(d, track, fmt)
    if declared is not None:                     # sport.toml [safe_action] (or [safe_action.<track>]): the sport's own
        safe = declared
    else:
        gaps.append({"path": "action.safe_action", "why": "the sport declares no safe action yet: defaults.toml "
                                                          "[safe_action]" + ("; the text is its [timing] failure_rule"
                                                                             if fr else "")})
    bounds = termination_bounds(d, fmt)
    termination = {"rule": {"ref": f"{d['sport']['name']}/{fmt}@{d['sport']['revision']}",
                            "text": termination_text(d, fmt, slots)}, **bounds, "wall_bound_s": None}
    lead = defaults.get("timing.lead_s")
    n_seats = sum(len(s["seats"]) for s in slots["sides"] if s["kind"] == "entrant")
    windows = review_windows(d) if realtime else {}
    if any(w.get("max_units") is None for w in windows.values()):
        gaps.append({"path": "termination.wall_bound_s", "why": "a review window by reason without max_units "
                     "(sport.toml [timing.review_windows]): the bound counts every unit at the longest window"})
    bound = wall_bound(bounds, tm, lead, slow, realtime, n_seats, bool([s for s in slots["sides"]
                                                                       if s["kind"] == "platform"]),
                       windows=windows)
    wall_cap = tm["agent_timeout_s"]
    if bound is None:
        gaps.append({"path": "termination.max_units, max_unit_sim_s, max_sim_s, wall_bound_s",
                     "why": "the sport declares no finite termination bound yet (sport.toml [termination]; decision 1 "
                            "A): wall_cap_s is the agent time limit, not the worst case + 5 %; the Task cannot freeze"})
    else:
        termination["wall_bound_s"] = bound
        wall_cap = safety_cap(bound)
    res, pool = ctx["resource"], ctx.get("pool")
    gpus = int(res["gpus"])
    dw = ctx.get("devworld")
    sc = d.get("score") or {}
    draw_after = (d.get("tiebreaks") or {}).get("draw_after")
    rng = sc.get("range") or ([0, 1] if sc.get("from") == "share" else None)
    entrants = [s for s in slots["sides"] if s["kind"] == "entrant"]
    platform = [s for s in slots["sides"] if s["kind"] == "platform"]
    result = ("ranking" if len(slots["sides"]) > 2 else "score" if len(entrants) == 1 and not platform
              else "winner")
    points = points_of(d, fmt, len(slots["sides"])) if result == "ranking" else None
    if result == "ranking" and points is None:
        gaps.append({"path": "scoring.points", "why": "no points table declared for the ranking (sport.toml "
                                                      "[formats.<format>] points: the points per place)"})
    if sc and rng is None:
        gaps.append({"path": "scoring.continuous", "why": "[score] has no range"})
    ts = {
        "schema": SCHEMA, "task_key": ctx["key"],
        "title": f"{d['sport']['title']} · {format_title(slots)} · {track.capitalize()}",
        "sport": d["sport"]["name"],
        "world": {"params": {"format": fmt}},
        "track": track, "action_layer": TRACK_LAYER[track], "format": derive_format(slots, fmt),
        "protocol": proto, "seat_protocol": SEAT_PROTOCOL, "continuity": ctx.get("continuity", "fresh"),
        "slots": slots,
        "timing": {"control_dt_s": dt, "slowdown": slow, "period_s": period,
                   "start_barrier": {"t0_wait_s": defaults.get("timing.t0_wait_s"),
                                     "lead_s": defaults.get("timing.lead_s")},
                   "prepare_s": tm["prepare_s"], "wall_cap_s": wall_cap,
                   "heartbeat": {"max_stall_s": defaults.get("timing.heartbeat_max_stall_s")},
                   "grace_s": defaults.get("post_match.persistent_grace_s" if ctx.get("continuity") == "persistent"
                                           else "timing.grace_s"),
                   "clock_s": tm["clock_s"] if not realtime else None},
        "termination": termination,
        "action": {"layer_delay_steps": L,
                   "in_flight_per_robot": in_flight(L),
                   "limits": opts.get("act.limits", "derived"), "batch": realtime, "safe_action": safe},
        "sensors": {"renderer": str(obs.get("renderer", "mujoco")),
                    "cameras": cameras_of(facts, first_seat, dt, realtime, gaps, obs.get("latency_steps"),
                                          stream=realtime and obs.get("camera_model") == "stream",
                                          no_camera="vision" if (d["formats"][fmt].get("perception") == "vision")
                                          else None, period=int(obs.get("frame_every_steps") or 1),
                                          per_turn=camera_rate_of(d) == PER_TURN),
                    **({"delivery": "every_step"} if realtime and obs.get("camera_model") == "stream" else {}),
                    "state": {"fields_ref": "observation.fields", "latency_steps": 0},
                    "reply_views": ({"enabled": True, "latency_steps": 0} if (facts.get("reply_views") or
                                                                             obs.get("reply_images"))
                                    else {"enabled": False})},
        "seat_resources": {"cpus": int(res["cpus"]), "memory": _size(res["memory"]), "gpus": gpus,
                           "gpu_class": defaults.get("seat.gpu.class") if gpus else None,
                           "gpu_slice": gpu_slice() if gpus else None,       # the official seat GPU
                           "disk": (f"{defaults.get('series.snapshot_cap_gb')}GiB"   # persistent: the snapshot cap
                                    if ctx.get("continuity") == "persistent" else defaults.get("seat.disk")),
                           "pids": int((pool or {}).get("pids", {}).get("player", 128)),
                           "pool": "shared_per_seat", "network": dict(NETWORK)},
        "practice": {"access": opts.get("practice.access", "throughout"),
                     "package": opts.get("practice.package", defaults.get("practice.no_world_package")),
                     "sandbox": {"in_seat": bool(ctx.get("pkg_open")), "resettable_host": bool(ctx.get("pkg_open")),
                                 "truth": bool(ctx.get("pkg_open"))},
                     "sidecar": {"exposes": practice_exposes(d, ctx),   # decided 10-21: public content
                                 "opponents": list(ctx.get("sidecar_opponents") or []),   # (+ a declared practice player)
                                 "max_worlds": int(dw["max_worlds"]) if dw else 0,
                                 "realtime_rehearsal": bool(dw) and realtime}},
        # the Engineer seat's preset platform policies (sport.toml [seat.low] policies; [] = none given)
        "tools": {**tools_of(d, t, track),
                  **({"policies": list(ctx["policies"])} if ctx.get("policies") is not None else {})},
        "review": {"after": "unit" if realtime else "action", "window_s": tm["review_s"] if realtime else 0,
                   # core 0.5.2: the windows of units that end for a named reason (sport.toml [timing.review_windows])
                   **({"windows_s": {r: float(w["window_s"]) for r, w in sorted(windows.items())}} if windows else {}),
                   **REVIEW_POLICY,
                   "why_max_chars": defaults.get("review.text_max_chars"),
                   "plan_max_chars": defaults.get("review.text_max_chars"),
                   "diagnostics": list(defaults.get("review.diagnostics")),
                   "wake": wake_settings(realtime)},
        # a turn-based Task keeps only model access lost; its timing items are n/a (TIMING_TOLERANCES)
        "integrity": {"tolerance": {**{k: (defaults.get(f"integrity.{k}") if realtime else turn_based_timing())
                                       for k in TIMING_TOLERANCES},
                                    "model_access_lost": model_access_tolerance()},
                      "on_exceed": "platform_fault", "abort": defaults.get("integrity.abort")},
        "validity": {**VALIDITY, "faults": dict(VALIDITY["faults"])},
        "scoring": {"result": result, "hook": "judge", "points": points,
                    # core 0.5.2: where a fixture may allow a draw (sport.toml [tiebreaks] draw_after; absent: every
                    # match is decided; only written when declared, so other Tasks' records are unchanged)
                    **({"draws": {"after": str(draw_after), "allowed_by": "fixture"}}
                       if draw_after and result == "winner" else {}),
                    # a persistent solo series' ranking rule (sport.toml [[tasks]] series_rule, e.g. the stunt car's
                    # mean_round@1; absent: the competition's default, mean_round@1 since 11-04 PM)
                    **({"series_rule": str(t["series_rule"])} if t.get("series_rule") else {}),
                    "continuous": ({"name": str(sc["name"]), "range": [float(rng[0]), float(rng[1])],
                                    # what pages call it (sport.toml [score] label / label_zh; only when declared)
                                    **{k: str(sc[k]) for k in ("label", "label_zh") if sc.get(k)}}
                                   if sc and rng is not None else None)},
        "seeds": {"cell": ctx["seed_cell"], "official_pool": "seed_pool",
                  "dev": [int(x) for x in ((ctx.get("official") or {}).get("seeds") or [1, 2, 3])][:3] or [1]},
        "deliverables": deliverables(opts.get("final_program", "optional"),
                                     persistent=ctx.get("continuity") == "persistent"),
        # the match machine's vCPUs, each part declared on its own (tools/generate.py machine)
        **({"machine": dict(ctx["machine"])} if ctx.get("machine") else {}),
    }
    fl = fullload_row(ctx.get("fullload"), ts)
    if not realtime:             # the world waits for each act, no timing to calibrate under full load
        gaps.append({"path": "integrity.tolerance", "declared": TURN_BASED_RULE,
                     "source": "sport.toml [sport] protocol = turn; framework/task/defaults.toml [integrity] "
                               "turn_based_timing"})
    elif fl:                     # the sport's legal full-load test passed on the official machine class for this Task
        gaps.append({"path": "integrity.tolerance",
                     "declared": "the default tolerances (framework/task/defaults.toml [integrity]), held under "
                     "the legal full load of this Task on the official machine class",
                     "source": f"sports/{ts['sport']}/{FULLLOAD_FILE}: {fl.get('report')}"})
    else:
        gaps.append({"path": "integrity.tolerance",
                     "why": "the default tolerances (framework/task/defaults.toml [integrity]: world lag p99 0.5 s "
                     "and a 2.0 s spike, late p99 0.05 s, misses 1 % with a floor of 2 late items, model access lost "
                     "max(300 s, 5 %) after the preparation give-back of at most 600 s), not calibrated by "
                     "the sport's legal full-load test yet "
                     f"(sports/{ts['sport']}/{FULLLOAD_FILE})"})
    # the seat's disk: a declared soft rule (decided for the release): the
    # size is declared and measured, not enforced while the match runs; a per-seat quota is post-release work
    gaps.append({"path": "seat_resources.disk", "declared": DISK_RULE_PERSISTENT if ctx.get("continuity") ==
                 "persistent" else DISK_RULE_FRESH, "source": "decisions 9 and 14 (10-21); release rule 11-02"})
    if pool is None:
        gaps.append({"path": "seat_resources", "why": "no seat pool ([pool]): the player container's own limits"})
    elif pool.get("memory_mib", {}).get("practice"):
        # declared as done: the player and practice containers are capped apart, each
        # cap enforced, their sum the seat's memory (stricter than one pool); a real per-seat pool is post-release
        gaps.append({"path": "seat_resources.memory", "declared": "split per container (player + practice), each "
                     "cap enforced, their sum the seat's memory: never more than the declared memory in total",
                     "source": "sport.toml [pool] memory_mib; release rule 11-03"})
    if dw is None:
        gaps.append({"path": "practice", "why": "no practice world for this task (decision 2): no sandbox, no sidecar"})
    elif opts.get("practice.package") != "open":
        gaps.append({"path": "practice.package", "why": "api (no sandbox in the seat): the sport's code is not split "
                                                         "into public and private files yet"})
    return ts, gaps


FULLLOAD_FILE = "fullload.json"
# integrity.tolerance's timing items (world lag p99 and spike, late steps, render and plan misses with their floors):
# a realtime Task's are the decided defaults (calibrated by the sport's full-load row), a turn-based Task's n/a
TIMING_TOLERANCES = ("world_lag_p99_s", "world_lag_max_s", "late_step_p99_s", "render_miss_fraction",
                     "render_miss_floor", "plan_miss_fraction", "plan_miss_floor")
TURN_BASED_RULE = ("turn-based: only model access lost, the default rule max(300 s, 5 % of the session; "
                   "the preparation give-back aside); world lag, late steps, late frames (render misses) and late acts "
                   "(plan misses) are not applicable (n/a: the world waits for each act); the per-shot thinking limit "
                   "stays as the sport's rules set it")


def turn_based_timing() -> str:
    """The recorded value of a turn-based Task's timing tolerances (defaults.toml [integrity] turn_based_timing)."""
    return str(defaults.get("integrity.turn_based_timing"))


DISK_RULE_PERSISTENT = ("soft cap: the carried paths are measured at the carry-out and nothing over the cap is "
                        "carried (defaults.toml [series]); no quota is enforced while the match runs")
DISK_RULE_FRESH = "the declared size (defaults.toml [seat] disk); measured, not enforced while the match runs"


def model_access_tolerance() -> dict:
    """TaskSpec integrity.tolerance.model_access_lost (defaults.toml [integrity]): the floor and the session fraction
    of the model access rule (floor 300 s) and the preparation give-back cap.
    The runtime TaskSpec carries the same block (tools/generate.py taskspec: the world gives the time back)."""
    return {"min_s": defaults.get("integrity.model_access_min_s"),
            "match_fraction": defaults.get("integrity.model_access_match_fraction"),
            "prep_giveback_max_s": defaults.get("integrity.model_access_prep_giveback_max_s")}


def fullload_row(record: dict | None, ts: dict) -> dict | None:
    """The passing row of the sport's legal full-load record (sports/<sport>/fullload.json, eo-fullload/1, written by
    tools/fullload.py) for this Task (its task_key), else None."""
    if not isinstance(record, dict) or record.get("schema") != "eo-fullload/1":
        return None
    for row in record.get("rows") or []:
        if isinstance(row, dict) and row.get("task_key") == ts.get("task_key") and row.get("result") == "pass":
            return row
    return None


def gap_list(gaps: list) -> tuple[list, list]:
    """(gaps, declared): build() reports both in one list; an entry with `declared` is a dependency the Task declares
    by a decided rule (provenance.declared of the lock), every other one is a gap."""
    return [g for g in gaps if "declared" not in g], [g for g in gaps if "declared" in g]


def gpu_slice() -> dict:
    """TaskSpec seat_resources.gpu_slice of a seat with a GPU: the official seat GPU, framework/task/
    defaults.toml [seat.gpu] (half an RTX PRO 6000 Blackwell, one MIG 2g.48gb+gfx instance, and its equivalence)."""
    g = defaults.get("seat.gpu")
    return {"model": str(g["model"]), "mig_profile": str(g["mig_profile"]), "memory": f"{int(g['memory_gb'])}GB",
            "equivalent": str(g["equivalent"])}


def machine_problems(ts: dict) -> list[str]:
    """The TaskSpec's `machine` block against itself and seat_resources: the parts add up to the total, the world's
    split adds up to the world, the seats' vCPUs are the seat budget (seat_resources.cpus), the platform seat is at
    most a player seat's size (its sport's measured size) and the seat count is the slots' entrant seats."""
    m = ts.get("machine")
    if not m or m.get("status") == "not_set":      # an untuned per-robot team format, left blank
        return [] if not m or ts["seat_resources"]["gpus"] == 0 else ["machine not set: the task gives no GPU"]
    out = []
    parts = machine_parts(m)
    if sum(parts.values()) != m.get("total_vcpu"):
        out.append(f"machine: the parts {parts} add up to {sum(parts.values())}, not total_vcpu {m.get('total_vcpu')}")
    w = m["world"]
    if w["physics_referee"] + w["render"] + w["plan"] != w["vcpu"]:
        out.append(f"machine.world: physics_referee + render + plan != vcpu {w['vcpu']}")
    if w["plan"] != m["seats"]["count"] * w["plan_vcpu_per_seat"]:
        out.append("machine.world.plan != seats x plan_vcpu_per_seat")
    if m["seats"]["vcpu_each"] != ts["seat_resources"]["cpus"]:
        out.append(f"machine.seats.vcpu_each {m['seats']['vcpu_each']} != seat_resources.cpus "
                   f"{ts['seat_resources']['cpus']}")
    if not 0 <= m["platform_seat"]["vcpu"] <= m["seats"]["vcpu_each"]:
        out.append("machine.platform_seat.vcpu: at most a player seat's size (or 0: none)")
    if m["platform_seat"]["vcpu"] and not m["platform_seat"].get("basis"):
        out.append("machine.platform_seat.basis: where the platform seat's size comes from")
    for lv, n in (m["platform_seat"].get("by_level") or {}).items():   # core 0.5.13: a level of its own size
        if not str(lv).isdigit() or not 1 <= int(n) <= m["seats"]["vcpu_each"]:
            out.append(f"machine.platform_seat.by_level {lv}: a level and 1 to a player seat's size")
    n = sum(len(s["seats"]) for s in ts["slots"]["sides"] if s["kind"] == "entrant")
    if m["seats"]["count"] != n:
        out.append(f"machine.seats.count {m['seats']['count']} != the slots' {n} entrant seats")
    mw = m.get("min_world") or {}
    if mw.get("vcpu") is not None and mw["vcpu"] > w["vcpu"]:
        out.append(f"machine.min_world.vcpu {mw['vcpu']} > the official world {w['vcpu']}")
    return out


def machine_parts(m: dict) -> dict:
    """{part: vCPUs} of a TaskSpec `machine` block: player seats, world container (its plan workers inside it),
    platform seat, system, practice players (all seats)."""
    return {"seats": int(m["seats"]["count"]) * int(m["seats"]["vcpu_each"]),
            "world": int(m["world"]["vcpu"]),
            "platform_seat": int(m["platform_seat"]["vcpu"]),
            "system": int(m["system"]["vcpu"]),
            "practice_players": int(m["practice_players"]["count"]) * int(m["practice_players"]["vcpu_each"])}


def deliverables(final_program: str, persistent: bool = False) -> dict:
    """TaskSpec `deliverables`: the option final_program, and for post_match (the default, decided 10-24) the
    post-match request the world shows after the final whistle (core 0.4.9): file, window_s, token_budget
    (defaults.toml [post_match]) and its text (instruction.post_match_text). A persistent Task's request also asks for
    the seat's diagnosis of the match (diagnosis_file; mechanism B) in a window of its own
    (persistent_window_s, time only), and its seats live longer after the match (persistent_grace_s)."""
    out = {"final_program": final_program}
    if final_program == "post_match":
        from .instruction import post_match_text  # noqa: PLC0415
        if persistent:      # 10 minutes for both steps, time only (no token budget)
            pm = {"file": str(defaults.get("post_match.file")),
                  "window_s": float(defaults.get("post_match.persistent_window_s")),
                  "diagnosis_file": str(defaults.get("post_match.diagnosis_file"))}
        else:
            pm = {"file": str(defaults.get("post_match.file")),
                  "window_s": float(defaults.get("post_match.window_s")),
                  "token_budget": int(defaults.get("post_match.token_budget"))}
        pm["text"] = post_match_text(pm)
        out["post_match"] = pm
    return out


SAFE_SILENCE = ("hold_last", "finish_then_ready", "brake_hold", "stop")   # fwspec taskspec.schema.yaml Action.safe_action
SAFE_EXIT = ("park", "hold", "stop")


def safe_action_of(d: dict, track: str, fmt: str | None = None) -> dict | None:
    """The sport's declared safe action for a track (sport.toml [safe_action]: on_silence, on_exit, text, or one such
    table per track, [safe_action.athlete] / [safe_action.engineer]; a format's own `[formats.<f>] safe_action` table,
    flat or per track, replaces it for that format), checked against the schema's values; None when the sport declares
    none (the defaults and a gap then)."""
    own = ((d.get("formats") or {}).get(fmt) or {}).get("safe_action") if fmt else None
    sa = own if isinstance(own, dict) else d.get("safe_action")
    if not isinstance(sa, dict):
        return None
    if isinstance(sa.get(track), dict):
        sa = sa[track]
    elif any(isinstance(v, dict) for v in sa.values()):
        return None                                  # per-track tables, none for this track
    out = {k: sa.get(k) for k in ("on_silence", "on_exit", "text")}
    if out["on_silence"] not in SAFE_SILENCE or out["on_exit"] not in SAFE_EXIT or not str(out["text"] or "").strip():
        raise ValueError(f"{d['sport']['name']}: [safe_action] needs on_silence in {SAFE_SILENCE}, on_exit in "
                         f"{SAFE_EXIT} and a text (track {track})")
    return out


def points_of(d: dict, fmt: str, places: int) -> list | None:
    """TaskSpec scoring.points of a ranking: the sport's points table per place (sport.toml [formats.<format>] points,
    points[i] = the points of place i + 1 in the unit the sport's ranking counts, e.g. one heat); None when the format
    declares none (a gap). One entry per place of the ranking (`places` sides); monotonic and not constant: an
    ascending table means fewer points rank first, a descending one more points."""
    raw = (d.get("formats") or {}).get(fmt, {}).get("points")
    if raw is None:
        return None
    where = f"{d['sport']['name']}: [formats.{fmt}] points"
    if not isinstance(raw, list) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in raw):
        raise ValueError(f"{where} must be a list of numbers (the points per place, place 1 first)")
    pts = [float(x) if isinstance(x, float) and not x.is_integer() else int(x) for x in raw]
    if len(pts) != places:
        raise ValueError(f"{where} has {len(pts)} entries for a ranking of {places} places")
    up = all(a <= b for a, b in zip(pts, pts[1:]))
    down = all(a >= b for a, b in zip(pts, pts[1:]))
    if not (up or down) or pts[0] == pts[-1]:
        raise ValueError(f"{where} {pts} must rise or fall with the place and not be constant")
    return pts


def wake_settings(realtime: bool) -> dict:
    """review.wake: the re-wake of a seat whose harness has exited (decided 10-24; players/harnesses/wake.py, which the
    backends pass these to as the adapter kwarg `wake`). Realtime only: a turn-based seat that leaves loses."""
    if not realtime:
        return {"on": []}
    return {"on": list(defaults.get("review.wake_on")), "max_wakes": int(defaults.get("review.wake_max")),
            "max_calls": int(defaults.get("review.wake_calls")),
            "after_window_s": float(defaults.get("review.wake_after_window_s")),
            "max_wall_s": float(defaults.get("review.wake_max_wall_s"))}


def termination_bounds(d: dict, fmt: str) -> dict:
    """The sport's finite termination bounds for a format (sport.toml [termination], a [termination.<format>] table
    overriding it): max_units (scoring units, so reviews), max_unit_sim_s, max_sim_s (simulated seconds), and for a
    turn-based sport max_platform_s (the wall seconds the platform's own turns may take); None where undeclared."""
    t = dict(d.get("termination") or {})
    own = t.pop(fmt, None) if isinstance(t.get(fmt), dict) else None
    t = {k: v for k, v in t.items() if not isinstance(v, dict)}
    t.update(own or {})
    out = {k: t.get(k) for k in ("max_units", "max_unit_sim_s", "max_sim_s")}
    if t.get("max_platform_s") is not None:
        out["max_platform_s"] = t["max_platform_s"]
    return out


def review_windows(d: dict) -> dict:
    """sport.toml [timing.review_windows] (core 0.5.2): {reason: {window_s, max_units}} for the units that end for a
    named reason (Phase.reason, e.g. half_time) and review longer or shorter than [timing] ready_timeout_s; max_units:
    at most that many such units in a match (the wall bound)."""
    out = {}
    for reason, w in ((d.get("timing") or {}).get("review_windows") or {}).items():
        w = w if isinstance(w, dict) else {"window_s": w}
        out[str(reason)] = {"window_s": float(w["window_s"]),
                            "max_units": int(w["max_units"]) if w.get("max_units") is not None else None}
    return out


def wall_bound(bounds: dict, tm: dict, lead_s, slowdown, realtime: bool, entrant_seats: int,
               platform_side: bool, windows: dict | None = None) -> float | None:
    """The worst-case legal wall duration from t0: preparation + the barrier's
    lead + every scoring unit's review window used in full + the simulated time at the slowdown (realtime); a
    turn-based match: preparation + lead + every entrant seat's chess clock (reviews are on it) + the platform's own
    turns (max_platform_s, needed when the Task has a platform side). None while a bound it needs is undeclared.
    `windows` (core 0.5.2, review_windows): units that end for a named reason review window_s, at most max_units of
    them; the rest review_s (a reason without max_units: every unit at the longest window)."""
    prep, lead = float(tm.get("prepare_s") or 0.0), float(lead_s or 0.0)
    if realtime:
        need = (bounds.get("max_units"), bounds.get("max_sim_s"), slowdown)
        if None in need:
            return None
        units, base = int(bounds["max_units"]), float(tm.get("review_s") or 0.0)
        windows = windows or {}
        if any(w.get("max_units") is None for w in windows.values()):
            reviews = units * max([base] + [float(w["window_s"]) for w in windows.values()])
        else:
            own = min(units, sum(int(w["max_units"]) for w in windows.values()))
            reviews = (units - own) * base + sum(int(w["max_units"]) * float(w["window_s"]) for w in windows.values())
        return round(prep + lead + reviews + float(bounds["max_sim_s"]) * float(slowdown), 1)
    if tm.get("clock_s") is None or (platform_side and bounds.get("max_platform_s") is None):
        return None
    return round(prep + lead + entrant_seats * float(tm["clock_s"]) + float(bounds.get("max_platform_s") or 0.0), 1)


def safety_cap(bound: float) -> float:
    """The platform safety cap: the worst-case legal duration + 5 %, rounded up to a second (decided 10-21)."""
    import math  # noqa: PLC0415
    return float(math.ceil(1.05 * float(bound) - 1e-9))


def layer_delay_of(d: dict, layer: str):
    """sport.toml [timing] layer_delay_steps for an action layer (skill | joint): the planning budget L in control steps
    that the sport measured (impl/sports-rt; the Host reads the same declaration, core/spec.layer_delay, when the
    TaskSpec has none). One number for every layer or a table {skill = N, joint = M} (high / low read too); None: not
    declared."""
    v = (d.get("timing") or {}).get("layer_delay_steps")
    if isinstance(v, dict):
        names = {"skill": ("skill", "high"), "joint": ("joint", "low")}.get(layer, (layer,))
        v = next((v[n] for n in names if n in v), None)
    return None if v is None else int(v)


def in_flight(L: int) -> int:
    """K, the acts per robot received and not yet in effect: L + 1 (core 0.5.0; an act received at r takes effect at
    r + L, so a program acting every step has at most L + 1 open)."""
    rule = defaults.get("action.in_flight")
    if rule != "L+1":
        raise ValueError(f"defaults.toml [action] in_flight = {rule!r}: only L+1 is implemented")
    return L + 1


def tools_of(d: dict, t: dict, track: str) -> dict:
    """The toolkit tier: an engineer task whose seat gets the sport's toolkit files ([seat.low] files) is `toolkit`,
    every other task `baseline` (the sandbox and the protocol client only)."""
    lv = ((d.get("seat") or {}).get(t.get("action_level", "high")) or {})
    if track == "engineer" and (lv.get("files") or ((d.get("modes") or {}).get("low") or {}).get("toolkit_path")):
        return {"tier": "toolkit", "list_ref": "toolkit"}
    return {"tier": "baseline"}


def format_title(slots: dict) -> str:
    """The format's title for people: by the slot structure (the format names are presets)."""
    sides = slots["sides"]
    entrants = [s for s in sides if s["kind"] == "entrant"]
    platform = [s for s in sides if s["kind"] == "platform"]
    if platform:
        return "Team vs built-in team" if len(entrants[0]["seats"]) > 1 else "Fixed opponent"
    if len(sides) > 2:
        return f"Field of {len(sides)}"
    if len(entrants) == 1:
        return "Solo"
    if any(len(s["seats"]) > 1 for s in entrants):
        n = max(len(s["seats"]) for s in entrants)
        return f"Team ({n} v {n})"
    return "Duel"


def termination_text(d: dict, fmt: str, slots: dict) -> str:
    """The sentence of the instruction's Goal: how the match is won (the format's game line, else the tiebreaks). A solo
    format with `objective = "maximize"` states the open objective and never its success line (a pass mark the Judge
    records, not a target). A solo format's `result_text` (sport.toml [formats.<format>]) says what its score is; it
    comes before the success line. A format's own rule texts (rules.format_decl) replace the sport's."""
    from .rules import format_decl  # noqa: PLC0415
    d = format_decl(d, fmt)
    f = d["formats"][fmt]
    tb = (d.get("tiebreaks") or {}).get("text")
    entrants = [s for s in slots["sides"] if s["kind"] == "entrant"]
    if len(entrants) == 1 and not f.get("opponent"):
        line = f.get("success") or {}
        own = str(f.get("result_text") or "").strip().rstrip(".;")
        head = f"You play alone; {own}; " if own else "You play alone; "
        if f.get("objective") == "maximize":       # the score is open-ended: the success line stays the Judge's record
            return (head + "your objective is to score as high as possible: maximize your total score; "
                    "there is no target to stop at.")
        if "score_at_least" in line:
            return f"{head}success is a valid, complete match with a score of at least {line['score_at_least']}."
        if "score_at_most" in line:
            return f"{head}success is a valid, complete match with a score of at most {line['score_at_most']}."
        return f"{head}you play until the sport's rules end the match." if own else \
            "You play alone until the sport's rules end the match."
    gf = (d.get("spec") or {}).get("game_format")
    if isinstance(gf, str) and gf.strip():
        gf = gf.strip().rstrip(".")
        return gf[:1].upper() + gf[1:] + "."
    if tb and (d.get("tiebreaks") or {}).get("draw_after"):    # core 0.5.2: a draw only where the fixture allows one
        return (f"The winner: {tb.rstrip('.')}; a match ends as a draw only in a fixture that allows one (game spec "
                "result.draws); every other match is decided.")
    if tb:
        return f"The winner: {tb.rstrip('.')}; there are no draws."
    return "The match ends when the sport's rules end it."


def validate(ts: dict, gaps: list | None = None) -> tuple[list, list]:
    """(errors, warnings) of the rules the schema cannot state; a field named in `gaps` is not an error here."""
    errs, warns = [], []
    gap_paths = " ".join(g["path"] for g in (gaps or []))
    sl = ts["slots"]
    robots = [r["id"] for r in sl["robots"]]
    if len(set(robots)) != len(robots):
        errs.append("robot ids repeat")
    seen, seat_ids = [], []
    for s in sl["sides"]:
        seen += s["robots"]
        if s["kind"] == "entrant":
            mine = [r for seat in s["seats"] for r in seat["robots"]]
            if sorted(mine) != sorted(s["robots"]):
                errs.append(f"side {s['id']}: its seats' robots {mine} are not its robots {s['robots']}")
            seat_ids += [seat["id"] for seat in s["seats"]]
        elif "controller" not in s:
            errs.append(f"platform side {s['id']} has no controller")
    if sorted(seen) != sorted(robots):
        errs.append("every robot must belong to exactly one side")
    if len(set(seat_ids)) != len(seat_ids):
        errs.append("seat ids repeat")
    if not set(sl["first"]["choices"]) <= {s["id"] for s in sl["sides"]}:
        errs.append("first.choices must be sides")
    want = derive_format(sl, ((ts.get("world") or {}).get("params") or {}).get("format"))
    if want != ts["format"]:
        errs.append(f"format {ts['format']} but the slots and the sport's format give {want}")
    if TRACK_LAYER.get(ts["track"]) != ts["action_layer"]:
        errs.append(f"track {ts['track']} needs action_layer {TRACK_LAYER.get(ts['track'])}")
    t, a = ts["timing"], ts["action"]
    pm = (ts.get("deliverables") or {}).get("post_match")
    if pm and t.get("grace_s") is not None and float(pm["window_s"]) + POST_MATCH_MARGIN_S > float(t["grace_s"]):
        errs.append(f"post_match.window_s {pm['window_s']:g} s + {POST_MATCH_MARGIN_S:g} s must fit in timing.grace_s "
                    f"{t['grace_s']:g} s (the seats live that long after the match)")
    rt = ts["protocol"] == "realtime"
    if rt:
        if t["control_dt_s"] and t["slowdown"]:
            if abs(t["control_dt_s"] * t["slowdown"] - (t["period_s"] or 0)) > 1e-9:
                errs.append("period_s != control_dt_s x slowdown")
        elif "timing.control_dt_s" not in gap_paths:
            errs.append("a realtime task needs control_dt_s and slowdown")
        if t["clock_s"] is not None:
            errs.append("a realtime task has no chess clock")
        if not a["batch"]:
            warns.append("realtime without batch acts")
    else:
        if t["clock_s"] is None:
            errs.append("a turn-based task needs clock_s")
        if a["batch"]:
            errs.append("turn-based tasks take no batch")
    for c in (ts.get("sensors") or {}).get("cameras") or []:
        cid = c.get("id")
        if c.get("rate") == PER_TURN:
            if rt:
                errs.append(f"camera {cid}: rate per_turn is for a turn-based task only")
            if c.get("rate_hz") is not None or c.get("latency_steps"):
                errs.append(f"camera {cid}: a per_turn camera has rate_hz null and latency_steps 0")
        elif c.get("rate") is not None:
            errs.append(f"camera {cid}: rate {c['rate']!r}: one of {', '.join(CAMERA_RATES)}")
        elif c.get("rate_hz") is None and f"sensors.cameras[{cid}].rate_hz" not in gap_paths:
            errs.append(f"camera {cid}: no rate_hz (a turn-based sport declares camera_rate = \"per_turn\")")
    want = a["layer_delay_steps"] + 1
    if "reaction_delay_steps" in a:
        errs.append("action.reaction_delay_steps was removed in core 0.5.0 (e = r + L)")
    if a["in_flight_per_robot"] != want:
        warns.append(f"in_flight_per_robot {a['in_flight_per_robot']} != layer_delay_steps + 1 = {want}")
    tm = ts["termination"]
    if None not in (tm["max_units"], tm["max_unit_sim_s"], tm["max_sim_s"]):
        if tm["max_sim_s"] > tm["max_units"] * tm["max_unit_sim_s"] + 1e-9:
            errs.append("max_sim_s exceeds max_units x max_unit_sim_s")
        if rt and tm["wall_bound_s"] is not None and tm["wall_bound_s"] > t["wall_cap_s"]:
            errs.append(f"wall_bound_s {tm['wall_bound_s']} > wall_cap_s {t['wall_cap_s']}")
    v = ts["validity"]
    if v["unit"] == "side" and not (v["separable_results"] and v["separable_test_ref"]):
        errs.append("validity.unit side needs separable results and their test")
    p = ts["practice"]
    if p["access"] != "throughout" or p["package"] != "open":
        warns.append(f"practice {p['access']} / {p['package']}: a research variant, never an official task")
    sc = ts["scoring"]
    if sc.get("series_rule") is not None:
        if sc["series_rule"] not in SERIES_RULES:
            errs.append(f"scoring.series_rule {sc['series_rule']!r}: one of {', '.join(SERIES_RULES)}")
        if ts.get("continuity") != "persistent" or len([s_ for s_ in sl["sides"] if s_.get("kind") == "entrant"]) != 1:
            errs.append("scoring.series_rule ranks a persistent solo series: a persistent Task with one entrant side")
    if sc.get("points") is not None:
        if sc["result"] != "ranking":
            errs.append(f"scoring.points is a ranking's table; result is {sc['result']}")
        elif len(sc["points"]) != len(sl["sides"]):
            errs.append(f"scoring.points has {len(sc['points'])} places, the slots {len(sl['sides'])} sides")
    if not KEY_RX.match(ts["task_key"]):
        errs.append(f"task_key {ts['task_key']!r} is not a TaskKey")
    errs += machine_problems(ts)
    return errs, warns


__all__ = ["build", "validate", "derive_format", "task_key", "format_title", "team_size", "body_name", "SCHEMA",
           "gpu_slice", "machine_parts"]
