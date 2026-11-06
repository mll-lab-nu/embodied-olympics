"""curling_g1's boundary baseline (robot and mode rule 5): the toolkit used WITHOUT developing the skill. It pushes off
to the requested release speed (at 9.1 m/s^2, the last 20 ms row less) along the requested angle, lets go when that
speed would carry the stone from the hack to the release line (8.5 m) and holds the slide pose (no plan: no handle
turn, no lift off the handle, no calibration of what the slide costs). Its API-test success must stay at or below the manifest's threshold (0.05); otherwise the contract's
tolerances are tightened (the tools stay)."""


def throw(speed, angle, spin, *, state=None, spec=None):
    v, a = min(max(float(speed), 0.0), 3.45), 9.1
    q = round(v / (a * 0.02), 9)                         # the rows at a: the last one less
    n = max(1, int(q) + (q > int(q)))
    return {"type": "deliver", "accel": [a] * (n - 1) + [round(v / 0.02 - a * (n - 1), 6)],
            "angle": round(float(angle), 6), "release_s": round(8.5 / max(float(speed), 0.3), 6)}
