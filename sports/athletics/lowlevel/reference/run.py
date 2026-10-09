"""OPEN (robot and mode rule 4): our low-level reference solution, built from the toolkit only, is not finished.

The plan: a running policy we train ourselves from the toolkit's robot model in MuJoCo (MuJoCo Playground, the same
model and limits a player gets; hurdle_train/ in the development notes), exported to numpy and called here every
20 ms like any player's skill. Until then this placeholder never plans (it scores like the boundary baseline), so
tools/check stage 6 fails for athletics on purpose."""


def run(vx, vy, wz, *, state, spec):
    return None
