"""baseball's boundary baseline (robot and mode rule 5): the toolkit used without developing the skills. pitch() hands
the pitcher's legs back to the walking policy and swing() stands the batter where it is (the joint interface's release
and walk): no throwing motion, no swing, so the ball never leaves the hand and the bat never comes round. Its API-test
success rate must stay about 0 (sport.toml [modes.low] thresholds boundary_max)."""


def pitch(speed, elevation, azimuth, *, state, spec):
    return {"type": "release", "group": "legs"}


def swing(t, height, y, *, state, spec):
    return {"type": "walk", "v": [0.0, 0.0, 0.0]}
