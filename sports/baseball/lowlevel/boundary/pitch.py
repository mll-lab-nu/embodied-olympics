"""baseball's boundary baseline (robot and mode rule 5): the toolkit used without developing the skills. pitch() holds
the pitcher's arms where they are and swing() holds the batter's waist where it is (the joint interface's release):
no throwing motion, no swing, so the ball never leaves the hand and the bat never comes round. Its API-test success
rate must stay about 0 (sport.toml [modes.low] thresholds boundary_max)."""


def pitch(speed, elevation, azimuth, *, state, spec):
    return {"type": "release", "group": "arms"}


def swing(t, height, y, *, state, spec):
    return {"type": "release", "group": "waist"}
