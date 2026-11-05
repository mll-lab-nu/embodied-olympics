"""billiards_g1 practice player: its own look-ahead on pooltool 0.6.0 (the sport image's library; the match plays on
its default 7-ft pocket table, /spec table): a shot played out with the event solver from the balls where its eyes
put them, and what that shot means under the rules of 8-ball as the player reads them (/spec rules).

    play(pos, phi, V0, theta, a, b) -> {first, potted {ball: pocket}, rail, cushioned, rest {ball: xy}} or None
                                       (solver failed; cushioned: the object balls that met a cushion)
    judge(outcome, legal, call, on_8) -> "win" | "lose" | "foul" | "pot" | "miss"
"""
from __future__ import annotations

import pooltool as pt
from pooltool.events import EventType

TABLE = pt.Table.default()
CUSHIONS = (EventType.BALL_LINEAR_CUSHION, EventType.BALL_CIRCULAR_CUSHION)


def play(pos, phi, V0, theta=0.0, a=0.0, b=0.0):
    """The shot played out: the first ball the cue ball hits, the balls pocketed (and where), whether a ball met a
    cushion after that first hit, where the balls on the table stopped. None: the solver failed."""
    try:
        balls = {k: pt.Ball.create(k, xy=(float(p[0]), float(p[1]))) for k, p in pos.items()}
        s = pt.System(cue=pt.Cue(cue_ball_id="cue"), table=TABLE, balls=balls)
        s.cue.set_state(V0=float(V0), phi=float(phi) % 360.0, theta=float(theta), a=float(a), b=float(b))
        pt.simulate(s, inplace=True)
    except Exception:  # noqa: BLE001  (pooltool's assertions on rare contacts)
        return None
    first, t1, potted, rail, cushioned = None, None, {}, False, set()
    for e in s.events:
        if e.event_type == EventType.BALL_BALL and first is None and "cue" in e.ids:
            first, t1 = (e.ids[1] if e.ids[0] == "cue" else e.ids[0]), e.time
        elif e.event_type == EventType.BALL_POCKET:
            potted[e.ids[0]] = e.ids[1]
        elif e.event_type in CUSHIONS:
            if e.ids[0] != "cue":
                cushioned.add(e.ids[0])
            if t1 is not None and e.time >= t1:
                rail = True
    rest = {k: (float(x.state.rvw[0][0]), float(x.state.rvw[0][1])) for k, x in s.balls.items() if k not in potted}
    return {"first": first, "potted": potted, "rail": rail, "cushioned": cushioned, "rest": rest}


def judge(o, legal, call, on_8):
    """The shot for its shooter: "win" (the 8 legally in its called pocket), "lose" (the 8 down otherwise), "foul" (a
    scratch, no ball or a wrong ball hit first, no pot and no ball at a cushion after the hit, or the solver failed),
    "pot" (the called ball in the called pocket: the turn goes on), "miss" (legal, the turn passes)."""
    if o is None:
        return "foul"
    potted = o["potted"]
    if "8" in potted:
        ok = on_8 and call is not None and call[0] == "8" and potted["8"] == call[1] and o["first"] == "8" \
            and "cue" not in potted
        return "win" if ok else "lose"
    if "cue" in potted or o["first"] is None or o["first"] not in legal or not (potted or o["rail"]):
        return "foul"
    if call is not None and potted.get(call[0]) == call[1]:
        return "pot"
    return "miss"
