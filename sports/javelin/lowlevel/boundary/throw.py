"""The boundary baseline of a throwing event's low level (robot and mode rule 5; seat/toolkit.toml [boundary]): the toolkit used
without developing the skill. The robot turns to face the requested heading, then swings its right arm alone (the
shoulder's pitch from behind to in front, every row at the joint's speed limit, the rest of the body held where it
stands) and lets go where the arm points at the requested angle. No whole-body motion, no timing, no speed control:
its API-test success should stay about 0 (threshold 0.05)."""
import math

RATE = 100
LEAD = 2                         # control steps between the request and the plan's first row
_state = {}


def throw(speed, angle, heading, *, state, spec):
    _state.clear()
    _state["angle"] = angle
    v = spec["venue"]
    x = 0.0 if v["kind"] == "circle" else -3.0                       # the circle's centre, or 3 m up the runway
    return {"type": "stance", "x": x, "y": 0.0, "facing": round(heading, 3)}


def step(*, state, spec):
    if "sent" in _state:
        return None
    _state["sent"] = True
    robot = spec["robot"]
    names = [j["name"] for j in robot["joints"]]
    i = names.index("right_shoulder_pitch_joint")
    lo, hi = robot["joints"][i]["range"]
    v = robot["joints"][i]["max_speed"] / RATE - 2e-4
    q0 = list(state["body"]["joints"])
    rows, a = [], min(hi, q0[i] + 1.0)              # back, then forward at the speed limit
    path = [q0[i] + (a - q0[i]) * k / 20 for k in range(1, 21)]
    x = a
    while x > lo + v:
        x -= v
        path.append(x)
    for p in path:
        r = list(q0)
        r[i] = round(p, 4)
        rows.append(r)
    let_go = -math.radians(90.0 - _state["angle"])   # the arm along the requested angle (pitch: - is forward-up)
    k = next((n for n, p in enumerate(path) if p <= let_go), len(path) - 1)
    return {"type": "plan", "rows": rows, "k0": state["step"] + LEAD, "release_s": round(k / RATE, 4)}
