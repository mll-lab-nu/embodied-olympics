"""soccer_ssl: the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat): world/final.json (score per colour, placements, fouls, cards: sport_fields) and the
episode's `event` rows (the game controller's events). There is no touch log: possession is counted from the events
that name the robot that touched the ball last (BALL_IN_PLAY, BALL_LEFT_FIELD_*, ...). The program plays blue in
format match (seat A); the colour is checked against the final score. Never imported by the simulator
(tools/sportlib.py NOT_IN_SIM); imports nothing of the framework (sport isolation).
"""
from __future__ import annotations

NEEDS_EVENTS = True
TOUCH_EVENTS = {"BALL_IN_PLAY", "BALL_LEFT_FIELD_TOUCH_LINE", "BALL_LEFT_FIELD_GOAL_LINE",
                "ATTACKER_DOUBLE_TOUCHED_BALL", "BOT_DRIBBLED_BALL_TOO_FAR", "ATTACKER_TOUCHED_BALL_IN_DEFENSE_AREA",
                "BOT_KICKED_BALL_TOO_FAST", "AIMLESS_KICK", "INVALID_GOAL", "POSSIBLE_GOAL"}
CRASH_EVENTS = ("BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN", "BOT_PUSHED_BOT", "BOT_TIPPED_OVER")


def _sf(final: dict, k: str):
    v = final.get(k)
    return v if v is not None else (final.get("sport_fields") or {}).get(k)


def colour_of(final: dict, seat: str) -> str:
    sc, col = final.get("scores") or {}, _sf(final, "score") or {}
    guess = "blue" if seat == "A" else "yellow"
    other = "yellow" if guess == "blue" else "blue"
    if isinstance(sc.get(seat), (int, float)) and isinstance(col.get(guess), (int, float)) \
            and sc.get(seat) != col.get(guess) and col.get(other) == sc.get(seat):
        return other
    return guess


def features(final: dict, events: list, seat: str) -> dict:
    c = colour_of(final, seat)
    o = "yellow" if c == "blue" else "blue"
    own_t = opp_t = crashes = 0
    for e in events:
        ty = e.get("type")
        rob = str(e.get("robot") or "")
        if ty in TOUCH_EVENTS and rob:
            own_t += rob.startswith(c)
            opp_t += rob.startswith(o)
        if ty in CRASH_EVENTS and (e.get("team") == c or rob.startswith(c)):
            crashes += 1
    goals = _sf(final, "goals") or []
    scored = sum(1 for g in goals if g.get("team") == c)
    pl = (_sf(final, "placements") or {}).get(c) or {}
    p_ok, p_bad = int(pl.get("succeeded") or 0), int(pl.get("failed") or 0)
    cards = (_sf(final, "cards") or {}).get(c) or {}
    fouls = (_sf(final, "fouls") or {}).get(c)
    red = int(cards.get("red") or 0)
    return {
        "colour": c, "touches_own": own_t, "touches_opp": opp_t,
        "touch_share": round(own_t / (own_t + opp_t), 3) if own_t + opp_t else None,
        "scored": scored, "crashes": crashes, "fouls": fouls, "yellow_cards": int(cards.get("yellow") or 0),
        "red_cards": red, "placements_ok": p_ok, "placements_total": p_ok + p_bad,
        "within_rules": None if fouls is None else bool(fouls <= 6 and red == 0),
        "applied": ((final.get("seats") or {}).get(seat) or {}).get("applied"),
    }
