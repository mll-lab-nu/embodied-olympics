"""The practice service's client (toolkit: /opt/ro/lib/practice.py). Since 2026-10-18 (the development world, D1)
the match's world with the ball is not in your container: practice worlds run in the practice service next to it
(http://practice:8100/, the same simulator and physics as your match: the same robots, arbiters, walker, ball, wind
and referee, other seeds). What you get back is what a match gives you: the observation (`now`, as game status) and
the images (as game observe); no ball or palm coordinates, no wind.

    from practice import Practice
    sim = Practice(seed=0, opponent="none")      # a new practice world: opponent "none" (a ball launcher) or "L1"
                                                 # (the public scripted pair, a black box)
    sim.serve()                                  # opponent "none": a legal service at your side, from the public
                                                 # distribution (depth=[lo, hi], apex=[lo, hi], seed=n optional)
    sim.launch(p, v)                             # opponent "none": a ball in flight from p (their side) at v
    sim.act({"type": "joints", "entity": "1", "q": [...]})   # your match's low-level actions, sent with the next step
    got = sim.step(n)                            # n control steps (1..50): now, results (one per act), stoppages, done
    sim.now, sim.state("1")                      # the latest observation; your robot 1 in it (+ t)
    sim.observe()                                # the observation with the images (image_png_b64, tiles)
    sim.close()

Python standard library only (urllib). PRACTICE_URL overrides the address.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

URL = os.environ.get("PRACTICE_URL", "http://practice:8100")


def call(path: str, body: dict | None = None, url: str = URL, timeout: float = 120.0) -> dict:
    """One request to the practice service: POST with a JSON body (GET without one); its JSON reply."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:                     # a refused request: the service says why
        raise RuntimeError(f"practice {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None


class Practice:
    def __init__(self, seed: int = 0, opponent: str = "none", scene: dict | None = None, url: str = URL):
        self.url, self.queue = url, []
        got = call("/new", {"seed": int(seed), "opponent": opponent, **({"scene": scene} if scene else {})}, url)
        self.id, self.seats, self.now = got["id"], got.get("seats"), got.get("now")

    def _set(self, **body) -> dict:
        got = call("/set", {"id": self.id, **body}, self.url)
        self.now = got.get("now", self.now)
        return got

    def serve(self, **kw) -> dict:
        return self._set(serve=kw)

    def launch(self, p, v) -> dict:
        return self._set(launch={"p": [float(x) for x in p], "v": [float(x) for x in v]})

    def act(self, cmd: dict) -> None:
        """A low-level action of your match (walk, plan, walk_plan, release, joints, toss), sent with the next step."""
        self.queue.append(cmd)

    def step(self, n: int = 1) -> dict:
        acts, self.queue = self.queue, []
        got = call("/step", {"id": self.id, "acts": acts, "n": int(n)}, self.url)
        self.now = got.get("now", self.now)
        return got

    def state(self, entity: str = "1") -> dict:
        return self.now["robots"][entity] | {"t": self.now["time_s"]}

    def observe(self, query: dict | None = None) -> dict:
        got = call("/observe", {"id": self.id, **({"query": query} if query else {})}, self.url)
        self.now = got.get("now", self.now)
        return got

    def close(self) -> None:
        call("/close", {"id": self.id}, self.url)
