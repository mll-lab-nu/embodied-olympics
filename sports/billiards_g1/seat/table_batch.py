"""table_batch: the match's table and rules on the CPU, many shots at once. An optional Engineer tool: where the cue
tip meets the cue ball (stage.run, or stroke_gpu.StrokeTwin.results) the match hands the cue's state to pooltool and
its rules (eightball.py: Game.shoot); this module runs exactly that code, the same function the match calls, in a pool
of worker processes of the table's Python (pooltool 0.6.0 needs its own numpy: /opt/table/bin/python in the seat).

    import table_batch as TB                         # any Python (the kit's too): numpy and the standard library
    tb = TB.TableBatch(workers=16)                   # starts the table's Python and its pool
    g = tb.game(seed=5, breaker=0)                   # a new rack's state (eightball.Game: the rack, ball in hand)
    out = tb.shots([{"game": g, "player": 0, "decision": {"cue_xy": [0.5, 0.3]}, "stroke": tw.result(i)}, ...])
    out[j]["shot"], out[j]["game"]                   # the match's shot record, the game's state after it
    tb.layouts(1024, seed=0, balls=(3, 15))          # legal tables (eightball.placement_error's rules), ranges given
    tb.racks([1, 2, 3])                              # the match's racks of these seeds (eightball.rack)
    tb.close()

A game state is a dict: seed, breaker, pos {ball: [x, y]}, group [player 0's, player 1's] (None, "solids",
"stripes"), turn, ball_in_hand (None, "kitchen", "anywhere"), break_done, k (the shot number: the execution scatter's
draw, eightball.EXEC_SIGMA), n_shots [two counts], done, winner, result. A decision is the stroke command's other
fields: cue_xy (ball in hand) and call ("BALL:POCKET" or "safety"; none on the break). A stroke is stage.run's
result (contact, V0, phi, theta, a, b, touched, fell, in_groove, bridge_load_n; eightball.stroke_fault reads it).

Each shot's events are the match's shot record (Game.shoot): first_hit, potted, pockets, cue_ball_pocketed,
off_table, foul (its text, None: legal), call_made, group_assigned, keeps_turn, game_over, result; the game state after
it says who is on turn and with what ball in hand. A decision the rules refuse comes back as {"refused": why}. No
reward is computed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BUILT_CACHE = "/opt/table/numba-cache"      # the seat's build compiled pooltool's numba kernels here


def table_python() -> str:
    """The Python with pooltool: RO_TABLE_PYTHON, the seat's /opt/table/bin/python, else this one."""
    p = os.environ.get("RO_TABLE_PYTHON")
    if p:
        return p
    if os.path.isfile("/opt/table/bin/python"):
        return "/opt/table/bin/python"
    return sys.executable


def numba_cache() -> str:
    """A numba cache the table's Python can write (numba must, even to read one): the seat's built cache copied once per
    user into the temporary directory; elsewhere an empty one there, filled by the first start (about 30 s)."""
    dst = os.path.join(tempfile.gettempdir(), f"ro-table-numba-{os.getuid()}")
    if os.path.isdir(BUILT_CACHE) and not os.path.isdir(dst):
        shutil.copytree(BUILT_CACHE, dst)
    os.makedirs(dst, exist_ok=True)
    return dst


class TableBatch:
    """A client of the table's Python (module docstring); workers: its pool's processes (default: the CPUs)."""

    def __init__(self, workers: int | None = None, python: str | None = None):
        n = int(workers or os.cpu_count() or 1)
        env = dict(os.environ)
        env.setdefault("NUMBA_CACHE_DIR", numba_cache())
        self.proc = subprocess.Popen([python or table_python(), os.path.abspath(__file__), "--serve", "--workers",
                                      str(n)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                     env=env)
        self._ask({"op": "ping"})

    def _ask(self, req: dict):
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the table's Python ended (see its stderr)")
        out = json.loads(line)
        if "error" in out:
            raise RuntimeError(out["error"])
        return out["out"]

    def shots(self, items: list[dict]) -> list[dict]:
        """Every item's shot by the match's rules (module docstring): {"shot": record, "game": state after} or
        {"refused": why}."""
        return self._ask({"op": "shots", "items": _plain(items)})

    def game(self, seed: int, breaker: int = 0) -> dict:
        return self._ask({"op": "game", "seed": int(seed), "breaker": int(breaker)})

    def racks(self, seeds) -> list[dict]:
        return self._ask({"op": "racks", "seeds": [int(s) for s in seeds]})

    def layouts(self, n: int, seed: int = 0, **kw) -> list[dict]:
        """n legal tables (layouts(); its keyword arguments are the ranges)."""
        return self._ask({"op": "layouts", "n": int(n), "seed": int(seed), "kw": _plain(kw)})

    def constants(self) -> dict:
        """The table's geometry and the rules' numbers as the match has them (eightball.py)."""
        return self._ask({"op": "constants"})

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


def _plain(x):
    """JSON-able: tensors and arrays to lists, numpy scalars to numbers."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------------------------- the table's side
def _eightball():
    for p in (HERE, os.path.dirname(HERE)):
        if os.path.isfile(os.path.join(p, "eightball.py")):
            if p not in sys.path:
                sys.path.insert(0, p)
            break
    import eightball
    return eightball


def state_of(g) -> dict:
    return {"seed": g.seed, "breaker": g.breaker, "pos": {k: [float(v[0]), float(v[1])] for k, v in g.pos.items()},
            "group": [g.group[0], g.group[1]], "turn": g.turn, "ball_in_hand": g.ball_in_hand,
            "break_done": g.break_done, "k": g.k, "n_shots": [g.n_shots[0], g.n_shots[1]], "done": g.done,
            "winner": g.winner, "result": g.result}


def game_of(E, s: dict):
    g = E.Game(int(s["seed"]), int(s.get("breaker", 0)))
    g.pos = {k: (float(v[0]), float(v[1])) for k, v in s["pos"].items()}
    grp = s.get("group") or [None, None]
    g.group = {0: grp[0], 1: grp[1]}
    g.turn = int(s.get("turn", g.breaker))
    g.ball_in_hand = s.get("ball_in_hand", g.ball_in_hand)
    g.break_done = bool(s.get("break_done", False))
    g.k = int(s.get("k", 0))
    ns = s.get("n_shots") or [0, 0]
    g.n_shots = {0: int(ns[0]), 1: int(ns[1])}
    g.done, g.winner, g.result = bool(s.get("done", False)), s.get("winner"), s.get("result")
    return g


def shot(item: dict) -> dict:
    """One shot of the match (Game.shoot) with the given stroke as the robot's (Game.execute)."""
    E = _eightball()
    g = game_of(E, item["game"])
    p = int(item.get("player", g.turn))
    dec = dict(item.get("decision") or {})
    if dec.get("cue_xy") is not None:
        dec["cue_xy"] = (float(dec["cue_xy"][0]), float(dec["cue_xy"][1]))
    why = g.check(p, dec)
    if why is not None:
        return {"refused": why}
    stroke = dict(item["stroke"])
    g.execute = lambda _p, _pos, _dec: stroke
    rec = g.shoot(p, dec)
    return {"shot": _plain(rec), "game": state_of(g)}


def layouts(E, n: int, seed: int = 0, balls=(1, 15), ids=None, cue: bool = True, kitchen: bool = False,
            cue_region=None, region=None, gap: float = 1e-4, tries: int = 400) -> list[dict]:
    """n tables of resting balls, each legal as eightball.placement_error checks a cue ball placement (on the cloth,
    clear of the pocket openings, no two balls closer than 2R + gap): balls (lo, hi) object balls drawn from the 15
    (or ids: these balls), the 8 among them as drawn; cue: with the cue ball, kitchen: above the head string
    (y < eightball.HEAD_STRING_Y); region / cue_region: (x0, x1, y0, y1) the object balls' / the cue ball's area
    (default the whole cloth). Ranges, not choices: what you train on is yours."""
    import numpy as np
    rng = np.random.default_rng([int(seed), 1])
    R, W, L = E.R, E.W, E.L
    full = (R, W - R, R, L - R)

    def put(pos, area, kitch=False):
        x0, x1, y0, y1 = area
        if kitch:
            y1 = min(y1, E.HEAD_STRING_Y - 1e-6)
        for _ in range(tries):
            xy = (float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)))
            if E.placement_error(pos, xy, kitch) is None and all(
                    np.hypot(xy[0] - q[0], xy[1] - q[1]) >= 2 * R + gap for q in pos.values()):
                return xy
        return None

    out = []
    while len(out) < n:
        if ids is not None:
            chosen = [str(b) for b in ids]
        else:
            k = int(rng.integers(int(balls[0]), int(balls[1]) + 1))
            chosen = [str(b) for b in rng.choice(np.array(E.OBJ_IDS), size=k, replace=False)]
        pos, ok = {}, True
        for b in chosen:
            xy = put(pos, tuple(region or full))
            if xy is None:
                ok = False
                break
            pos[b] = xy
        if ok and cue:
            xy = put(pos, tuple(cue_region or full), kitchen)
            ok = xy is not None
            if ok:
                pos["cue"] = xy
        if ok:
            out.append({k: [v[0], v[1]] for k, v in pos.items()})
    return out


def serve(workers: int) -> None:
    """The table's side: JSON requests on stdin, one per line, answers on stdout; a fork pool of `workers`."""
    import multiprocessing as mp
    out = os.fdopen(os.dup(1), "w", buffering=1)
    sys.stdout = sys.stderr                                 # anything else printed goes to stderr
    E = _eightball()
    E.simulate({"cue": (0.3, 0.3), "1": (0.5, 0.9)}, 80.0, 2.0, 0.1, -0.2)   # pooltool's kernels compiled once
    pool = mp.get_context("fork").Pool(workers) if workers > 1 else None
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            op = req["op"]
            if op == "ping":
                res = "pong"
            elif op == "shots":
                items = req["items"]
                res = pool.map(shot, items, chunksize=max(1, len(items) // (4 * workers))) if pool else \
                    [shot(x) for x in items]
            elif op == "game":
                res = state_of(E.Game(req["seed"], req["breaker"]))
            elif op == "racks":
                res = [{k: [float(v[0]), float(v[1])] for k, v in E.rack(s).items()} for s in req["seeds"]]
            elif op == "layouts":
                res = layouts(E, req["n"], req["seed"], **req.get("kw", {}))
            elif op == "constants":
                res = {"W": E.W, "L": E.L, "R": E.R, "head_string_y": E.HEAD_STRING_Y, "head_spot": E.HEAD_SPOT,
                       "foot_spot": E.FOOT_SPOT, "pockets": {k: [float(v[0]), float(v[1])] for k, v in E.POCKETS.items()},
                       "pocket_radius": {k: float(E.TABLE.pockets[k].radius) for k in E.POCKETS},
                       "exec_sigma": E.EXEC_SIGMA, "spin_max": E.SPIN_MAX, "v_range": E.V_RANGE,
                       "bridge_load_min_n": E.BRIDGE_LOAD_MIN_N, "max_shots": E.MAX_SHOTS, "balls": list(E.OBJ_IDS)}
            else:
                raise ValueError(f"unknown op {op!r}")
            out.write(json.dumps({"out": res}) + "\n")
        except Exception as e:  # noqa: BLE001  (the error goes back to the client)
            out.write(json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n")
    if pool:
        pool.close()


if __name__ == "__main__":
    if "--serve" in sys.argv:
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else (os.cpu_count() or 1)
        serve(w)
