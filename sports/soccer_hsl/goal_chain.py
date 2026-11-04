"""The touch chain of every goal (OWNGOAL, Chi 11-03; soccer_ssl has the same module): data for the goal attribution
of the analysis and the series feed (framework/analyze/goal_attribution.py: an on-target shot that a defender touched
on its way in is the shooter's goal; an own goal only when the defending touch turned the ball in). The referee's
decisions, the score and the physics are unchanged: the world only reads the ball and the touches after each control
step.

Per control step: the ball (position, velocity, spin in the world frame), the robots that touched it in the step (the
referee's last touch last); the rows since the last restart (the referee's last touch cleared) are kept, at most
KEEP_STEPS. At each GOAL: the touch spells of those rows (a robot's spell: its touches with gaps of at most GAP_STEPS
steps), each with the ball at the step before it began, the newest TOUCHES_KEEP. final.json sport_fields
`goal_chains` (schema eo-goal-trace/1, the format of tools/goal_trace.py, which replays old matches for it)."""
from __future__ import annotations

from collections import deque

SCHEMA = "eo-goal-trace/1"
KEEP_STEPS = 6000          # 120 s of play since the restart
TOUCHES_KEEP = 12
GAP_STEPS = 10             # 0.2 s without contact starts a new spell of the same robot


def quat_rot(q, v):
    """v (body frame) rotated by the unit quaternion q = (w, x, y, z) into the world frame."""
    w, x, y, z = (float(c) for c in q)
    vx, vy, vz = (float(c) for c in v)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)]


def ball_row(pos, vel, spin_body, quat) -> dict:
    return {"p": [round(float(c), 4) for c in pos], "v": [round(float(c), 4) for c in vel],
            "w": [round(c, 2) for c in quat_rot(quat, spin_body)]}


def spells(rows, gap=GAP_STEPS) -> list:
    out = []
    for i, (k, _ball, touched) in enumerate(rows):
        for rob in touched:
            cur = out[-1] if out else None
            if cur and cur["robot"] == rob and k - cur["k1"] <= gap:
                cur["k1"] = k
                continue
            out.append({"robot": rob, "k0": k, "k1": k, "pre": rows[i - 1][1] if i > 0 else None, "at": rows[i][1]})
    return out


class GoalChains:
    def __init__(self, phys: dict):
        self.phys = phys
        self.rows: deque = deque(maxlen=KEEP_STEPS)
        self.goals: list = []

    def step(self, k: int, ball: dict, touched: list, restarted: bool, new_goals: list):
        row = (int(k), ball, list(touched))
        if new_goals:
            chain = spells(list(self.rows) + [row])
            for g in new_goals:
                self.goals.append({**g, "k": int(k), "touches": chain[-TOUCHES_KEEP:]})
        if restarted:
            self.rows.clear()
        self.rows.append(row)

    def export(self) -> dict:
        return {"schema": SCHEMA, "source": "world", "phys": dict(self.phys), "goals": list(self.goals)}
