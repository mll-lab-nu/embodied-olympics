"""kit_offline: the shared kit's offline tooling (build-time only, never in a match).

What builds a sport's data files offline lives here, next to sports/_kit/ and outside it: tools/sportlib.py copies only
sports/_kit/ into a simulator (as kit/), and a seat's practice sandbox (tools/gen_package.py) is built from that
simulator directory, so nothing here reaches a simulator, a seat or a practice sandbox. A seat's toolkit forbids it
(seat/toolkit.toml [forbidden]: the technique search). It imports kit; a sport never imports it (only its build-time
screen/ may).

  throwing/optimize.py  the technique search (CMA-ES): the scripted athletes' techniques.json and throws.json
  throwing/boss.py      the BOSS's table and wind specialists: boss.json and boss_techniques.json

Run from the repository with the kit and this directory under their import names, as a simulator has kit/:

    mkdir -p _out/pp && ln -sfn "$PWD/sports/_kit" _out/pp/kit && ln -sfn "$PWD/sports/_kit_offline" _out/pp/kit_offline
    PYTHONPATH="$PWD:$PWD/framework:$PWD/_out/pp" python3 -m kit_offline.throwing.optimize sports/discus/plugin.py
"""
