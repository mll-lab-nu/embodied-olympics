"""Boundary baseline (robot and mode rule 5): the toolkit used without developing the skill: it never plans, so the
robot stands on the stand gains whatever the command. Its API-test success rate must stay at or below the threshold."""


def run(vx, vy, wz, *, state, spec):
    return None
