"""curling_g1's boundary baseline (robot and mode rule 5): the toolkit used WITHOUT developing the skill. It pushes off
at the requested release speed along the requested angle, lets go when that speed would carry the stone from the hack
to the release line (8.5 m) and holds the slide pose (no plan: no handle turn, no calibration of what the slide
costs). Its API-test success must stay at or below the manifest's threshold (0.05); otherwise the contract's
tolerances are tightened (the tools stay)."""


def throw(speed, angle, spin, *, state=None, spec=None):
    return {"type": "deliver", "push_off": round(float(speed), 6), "angle": round(float(angle), 6),
            "release_s": round(8.5 / max(float(speed), 0.3), 6)}
