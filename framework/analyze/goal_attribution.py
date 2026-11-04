"""Who scored a goal, as football statistics count it (OWNGOAL, Chi 11-03): the post-match reading of a goal's touches
and the ball's path. The score and the referee are untouched; only what we derive from a match (analysis.json /
analysis.md goal lines and own-goal counts, the persistent series feed's stats, highlight captions) uses it.

The referee (the SSL game controller, the HSL GameController) records the last robot that touched the ball, so an
on-target shot that the defending keeper touches on its way in is that keeper's "own goal". Real football statistics
(IFAB / FIFA practice, the leagues' goal panels) credit such a goal to the shooter; an own goal is a defending touch
that turns a ball that would NOT have gone in into the goal (or a defender carrying / walking the ball over its line).

The rule, on the goal's touch chain since the last restart (spells of one robot touching the ball; a world that keeps
them records them during the match, final.json goal_chains; tools/goal_trace.py replays older matches for them):

  1. the last spell is the scoring side's: an ordinary goal by that robot (as the referee has it);
  2. else walk back over the conceding side's spells, from the last: a spell whose ball, just before it began, was
     already ON TARGET (below) changed nothing, keep walking; the first spell whose ball was NOT on target is the
     touch that put the ball in: an own goal by that robot;
  3. reaching a scoring-side spell instead: the goal is that robot's (the shot), "deflected in by" the conceding
     robots walked over;
  4. no spell left or no recorded ball before it (the chain starts at a restart): an own goal by the earliest
     conceding robot of the walk (nothing shows that the ball was going in).

ON TARGET (the ball's counterfactual path): from the recorded ball state at the step before the defending spell began
(position, velocity, spin), the ball flies, bounces and rolls on with the world's own ball constants and no players
(ballistic flight; bounces with the world's restitution; on the ground a skid at the sliding friction until the ball
rolls, then the world's rolling deceleration), and it is on target when its centre crosses the goal's line (the
world's own goal test: |x| beyond the line by the referee's margin) before it stops, within HORIZON_S, with
|y| < goal half width + TOL and z < bar + TOL. TOL (the documented tolerance) is one ball radius: a ball that would
at least strike the inner half of a post or of the bar counts as on target (the benefit of the doubt goes to the
shooter, as the leagues' panels give it). The reach has no tolerance (the world's nominal decelerations). Each
decision keeps its margin (m, positive inside) and `borderline` when the crossing is within TOL of a post or the bar.

Pure functions of a trace (stdlib only): the analyzer, the series feed and the highlight tools read the same file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "eo-goal-trace/1"
FILE = "goal_trace.json"              # a replayed trace (tools/goal_trace.py): the Run's directory or its world/
HORIZON_S = 8.0                       # the longest counterfactual flight / roll looked at
DT = 0.002                            # the predictor's step (s)
STOP_V = 0.01                         # m/s: the ball has stopped
RULE = ("football statistics (IFAB / FIFA practice): a defending touch on a ball already going in (on target: its path "
        "without that touch crosses the goal line between the posts and under the bar, tolerance one ball radius) "
        "leaves the goal to the attacker whose touch put it on target; an own goal only when the defending touch "
        "turns a ball that was not going in into the goal")

# The ball constants come with the trace (tools/goal_trace.py reads them from the world's own modules): g, the ball's
# radius r, its inertia factor k (I = k m r^2: 2/5 a solid ball, 2/3 a thin shell), the sliding friction mu_slide
# (the skid), the rolling deceleration roll_decel, the vertical restitution, air_eps (the height above the radius that
# counts as airborne), line_x (|x| of the centre past which a ball between the posts is in: the world's goal test),
# half_w and h (the goal's half width and height), touch_y (the touch line); optional tol (default r).


# ------------------------------------------------------------------------------------------- the ball's path
def predict(pre: dict, phys: dict, sign: int, horizon_s: float = HORIZON_S) -> dict:
    """The counterfactual path of the ball from `pre` ({"p": [x, y, z], "v": [vx, vy, vz], "w": [wx, wy, wz] world
    frame, rad/s; w optional = no spin}) toward the goal at x = sign * line_x. Returns {"on_target": bool, "why",
    "t": s to the line or None, "cross": [y, z] at the line or None, "margin_m", "borderline"}."""
    g, r, k = float(phys["g"]), float(phys["r"]), float(phys["k"])
    mu, roll, e = float(phys["mu_slide"]), float(phys["roll_decel"]), float(phys["restitution"])
    air_eps, line_x, half_w, h = float(phys["air_eps"]), float(phys["line_x"]), float(phys["half_w"]), float(phys["h"])
    touch_y = float(phys.get("touch_y") or 1e9)
    tol = float(phys.get("tol", r))
    x, y, z = (float(v) for v in pre["p"])
    vx, vy, vz = (float(v) for v in pre["v"])
    wx, wy, _ = (float(v) for v in (pre.get("w") or (0.0, 0.0, 0.0)))
    if sign * x >= line_x:
        return _decide(y, z, 0.0, half_w, h, tol, "already over the line")
    if math.hypot(vx, vy) < STOP_V and z <= r + air_eps:
        return {"on_target": False, "why": "the ball was at rest", "t": None, "cross": None, "margin_m": None,
                "borderline": False}
    t = 0.0
    while t < horizon_s:
        px, py, pz = x, y, z
        rolling = False
        if z > r + air_eps or vz > 0.05:                  # in the air
            vz -= g * DT
            x, y, z = x + vx * DT, y + vy * DT, z + vz * DT
            if z <= r and vz < 0:                         # a bounce
                z, vz = r, -e * vz
                if vz < 0.1:
                    vz = 0.0
        else:                                             # on the ground: skid, then roll
            z, vz = r, 0.0
            ux, uy = vx - r * wy, vy + r * wx             # the contact point's slip
            us = math.hypot(ux, uy)
            if us > 0.02:
                a = mu * g
                dv = min(a * DT, us * k / (1.0 + k))      # never past the rolling condition in one step
                vx, vy = vx - dv * ux / us, vy - dv * uy / us
                al = dv / (k * r)                         # spin-up: alpha = mu g (z x u) / (k r)
                wx, wy = wx - al * uy / us, wy + al * ux / us
            else:
                rolling = True
                sp = math.hypot(vx, vy)
                if sp < STOP_V:
                    return {"on_target": False, "why": "stops before the line", "t": None, "cross": None,
                            "margin_m": round(sign * x - line_x, 3), "borderline": False}
                f = max(0.0, sp - roll * DT) / sp
                vx, vy = vx * f, vy * f
                wx, wy = -vy / r, vx / r                  # rolling: v = w x (r z)
            x, y = x + vx * DT, y + vy * DT
        t += DT
        if sign * x >= line_x:                            # the goal line: interpolate the crossing
            f = (line_x - sign * px) / max(1e-12, sign * (x - px))
            return _decide(py + f * (y - py), pz + f * (z - pz), t, half_w, h, tol, None)
        if abs(y) > touch_y:
            return {"on_target": False, "why": "crosses the touch line", "t": round(t, 3), "cross": None,
                    "margin_m": None, "borderline": False}
        if rolling and sign * vx <= 0:                    # rolling along or away from the goal line
            return {"on_target": False, "why": "moving away from the goal", "t": None, "cross": None,
                    "margin_m": None, "borderline": False}
    return {"on_target": False, "why": f"not at the line within {horizon_s:g} s", "t": None, "cross": None,
            "margin_m": None, "borderline": False}


def _decide(y, z, t, half_w, h, tol, why):
    m_post, m_bar = half_w - abs(y), h - z
    margin = min(m_post, m_bar)
    on = margin > -tol
    if why is None:
        why = ("between the posts and under the bar" if margin > 0 else
               "at the frame (within the tolerance)" if on else
               "wide of the post" if m_post <= m_bar else "over the bar")
    return {"on_target": bool(on), "why": why, "t": round(t, 3), "cross": [round(y, 3), round(z, 3)],
            "margin_m": round(margin, 3), "borderline": abs(margin) < tol}


# ------------------------------------------------------------------------------------------- one goal
def attribute(goal: dict, phys: dict | None = None) -> dict:
    """The attribution of one traced goal: {"by" (the credited robot), "team" (the scoring side, the world's label),
    "own_goal", "kind": "goal" | "deflected" | "own_goal", "deflected_by": [robots], "last_touch" (the referee's
    robot), "checks": [{robot, on_target, why, margin_m, borderline, cross}], "why"}. A goal the referee credited to
    no robot (awarded, e.g. HSL Law 14.1: the keeper left its line before a penalty kick) stays uncredited: kind
    "awarded", by None, whatever touched the ball before.
    goal: {"team": the scoring side, "robot": the referee's last touch, "sign": +1 / -1 (the goal's side in x),
           "teams": {robot: side} (optional; else the robot name's prefix), "touches": [{"robot", "k0", "k1",
           "pre": {p, v, w} | None}] oldest first, "phys": ...}."""
    phys = phys or goal.get("phys") or {}
    team, last = goal.get("team"), goal.get("robot")
    teams = goal.get("teams") or {}

    def side(rob):
        if rob in teams:
            return teams[rob]
        for s in sorted({team, *teams.values()} - {None}, key=lambda s: -len(str(s))):
            if isinstance(rob, str) and rob.startswith(str(s)):
                return s
        return None
    base = {"team": team, "last_touch": last, "rule": "ball_path"}
    if goal.get("awarded") or last is None:   # the referee credited no robot (e.g. a penalty goal awarded for the
        return {**base, "by": None, "own_goal": False, "kind": "awarded", "deflected_by": [], "checks": [],
                "why": "awarded" + (f": {goal['awarded']}" if isinstance(goal.get("awarded"), str) else
                                    " (the referee credited no robot)")}     # keeper's early move): stays uncredited
    spells = [s for s in goal.get("touches") or [] if s.get("robot")]
    if last is not None and (not spells or spells[-1]["robot"] != last):   # the referee's last touch ends the chain
        spells = spells + [{"robot": last, "pre": None}]
    if side(spells[-1]["robot"]) == team:
        return {**base, "by": spells[-1]["robot"], "own_goal": False, "kind": "goal", "deflected_by": [],
                "checks": [], "why": "the scoring side touched it last"}
    checks, walked = [], []
    for i in range(len(spells) - 1, -1, -1):
        sp = spells[i]
        rob = sp["robot"]
        if side(rob) == team:                              # the shot: an attacker's touch put it on target
            return {**base, "by": rob, "own_goal": False, "kind": "deflected", "deflected_by": walked[::-1],
                    "checks": checks[::-1],
                    "why": f"on target when {walked[0]} touched it" + (" (and at every later defending touch)"
                                                                       if len(walked) > 1 else "")}
        pre = sp.get("pre")
        if pre is None or not phys:
            checks.append({"robot": rob, "on_target": None, "why": "no ball state before the touch"})
            return {**base, "by": rob, "own_goal": True, "kind": "own_goal", "deflected_by": [],
                    "checks": checks[::-1], "why": "no recorded ball before the defending touch (from a restart)"}
        pr = predict(pre, phys, int(goal.get("sign") or 1))
        checks.append({"robot": rob, **pr})
        if not pr["on_target"]:
            return {**base, "by": rob, "own_goal": True, "kind": "own_goal", "deflected_by": [],
                    "checks": checks[::-1], "why": f"not going in before {rob}'s touch ({pr['why']})"}
        walked.append(rob)
    rob = spells[0]["robot"]                               # every touch since the restart was the conceding side's
    return {**base, "by": rob, "own_goal": True, "kind": "own_goal", "deflected_by": [], "checks": checks[::-1],
            "why": "no scoring-side touch since the restart"}


def label(a: dict, base: str = "goal") -> str:
    """A short text of an attribution: 'goal (A2)', 'goal (A2, deflected in by B1)', 'own goal (B1)',
    'goal (awarded)'."""
    if a.get("kind") == "awarded":
        return f"{base} (awarded)"
    if a.get("kind") == "own_goal":
        return f"own goal ({a.get('by')})"
    if a.get("kind") == "deflected":
        return f"{base} ({a.get('by')}, deflected in by {', '.join(a.get('deflected_by') or [])})"
    return f"{base} ({a.get('by')})" if a.get("by") else base


# ------------------------------------------------------------------------------------------- a Run's trace
def _world_chains(run_dir) -> dict | None:
    """The goal chains the world recorded during the match (final.json sport_fields `goal_chains`, a world that keeps
    them), None without them."""
    p = Path(run_dir) / "world" / "final.json"
    try:
        fin = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    gc = (fin.get("sport_fields") or {}).get("goal_chains") if isinstance(fin.get("sport_fields"), dict) else None
    gc = gc or fin.get("goal_chains")
    return gc if isinstance(gc, dict) and gc.get("schema") == SCHEMA else None


def trace_path(run_dir) -> Path | None:
    for p in (Path(run_dir) / FILE, Path(run_dir) / "world" / FILE):
        if p.is_file():
            return p
    return None


def load(run_dir) -> dict | None:
    """The Run's goal chains with every goal attributed: {"schema", "sport", "goals": [{k, team, robot, ...,
    "attribution": attribute()}], "rule", "from"}: what the world recorded during the match (final.json), else a goal
    trace replayed afterwards (tools/goal_trace.py: matches of worlds before OWNGOAL); None without either. A trace
    whose replay did not reproduce the match (replay.state_sha_match false) is rejected: no goals, "rejected" says why
    (the callers keep the referee's labels)."""
    tr, src = _world_chains(run_dir), "world/final.json goal_chains"
    if tr is None:
        p = trace_path(run_dir)
        if p is None:
            return None
        try:
            tr = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        src = str(p)
        if not isinstance(tr, dict) or tr.get("schema") != SCHEMA:
            return None
        if (tr.get("replay") or {}).get("state_sha_match") is False:     # the replay played another game: unusable
            return {"schema": SCHEMA, "sport": tr.get("sport"), "goals": [], "rule": RULE, "from": src,
                    "rejected": "the replayed trace's state_sha differs from the match's (another source or float "
                                "mode): the referee's last touch is kept"}
    tr = dict(tr)
    phys = tr.get("phys")
    for g in tr.get("goals") or []:
        g["attribution"] = attribute(g, g.get("phys") or phys)
    tr["rule"], tr["from"] = RULE, src
    return tr


def by_k(tr: dict | None) -> dict:
    """{step k of the goal: attribution} of a loaded trace."""
    return {int(g["k"]): g["attribution"] for g in (tr or {}).get("goals") or []
            if isinstance(g.get("k"), int) and g.get("attribution")}
