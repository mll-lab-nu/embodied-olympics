"""The boundary baseline of billiards_g1's low level (robot and mode rule 5; seat/toolkit.toml [boundary]): the toolkit
used without developing the skill. The robot stands behind the cue ball (cue_x, cue_y; the table's centre when the
request does not place it: no perception) on the aim's line, outside the table, facing the shot, in its carry posture
(/spec robot.carry), and swings its right arm alone (the shoulder's pitch from the carry posture forward at 20 rad/s,
the rest of the body held), open loop: no address, no bridge, no aim, no speed control.
Its API-test success should stay about 0 (threshold 0.05)."""
import math

RATE = 100
BACK = 0.8                       # m: the stance this far behind the playing surface's edge, along the aim's line
SWING, TO = 0.2, -1.2            # rad per 10 ms row (20 rad/s), the shoulder pitch's end (- = forward)
HOLD = 100                       # rows held at the end of the swing


def shoot(aim_deg, speed, spin_x, spin_y, bridge, cue_x, cue_y, call, *, state, spec):
    surf = spec["table"]["playing_surface"]
    x, y = (cue_x, cue_y) if cue_x is not None else (sum(surf["x"]) / 2, sum(surf["y"]) / 2)   # no perception
    ux, uy = math.cos(math.radians(aim_deg)), math.sin(math.radians(aim_deg))
    out = min((x - surf["x"][0]) / ux if ux > 1e-9 else (surf["x"][1] - x) / -ux if ux < -1e-9 else math.inf,
              (y - surf["y"][0]) / uy if uy > 1e-9 else (surf["y"][1] - y) / -uy if uy < -1e-9 else math.inf)
    d = out + BACK
    carry = list(spec["robot"]["carry"][bridge])
    i = spec["robot"]["joints"].index("right_shoulder_pitch_joint")
    rows, q = [], carry[i]
    while q > TO:
        q = max(TO, q - SWING)
        r = list(carry)
        r[i] = round(q, 6)
        rows.append(r)
    rows += [rows[-1]] * HOLD
    return {"type": "stroke", "stance": [round(x - d * ux, 4), round(y - d * uy, 4), round(aim_deg % 360.0, 4)],
            "bridge": bridge, "rows": rows}
