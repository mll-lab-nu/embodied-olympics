"""The skill in the loop (docs/construction_zh.md step 3 "技能在环", low level): during the match the player's
competition program sends skill calls (e.g. `hit {t, pos, normal, vel}`) and the platform lowers each call with the
player's OWN implementation of the skill (the deliverable, /app/output/skill/<skill>.py) running in the skilleval
sandbox (skilleval/sandbox.py: its own process, python -I, a scrubbed environment, `nobody` when the simulator runs as
root); the skill's optional step() runs every `step_every` control steps between calls. So the skill tested after the
match (the API test, skilleval/evaluate.py) is the skill that played the match: every call records the sha256 of the
skill's files.

    loop = InLoop(skill_dir, "hit", spec=skill_spec, timeouts={"hit": 5, "step": 1})
    layer = InLoopLayer(sport.action_layer("low"), CONTRACTS, {"A": loop}, decl, raw_allowed=..., noop={...})
    core: Realtime.apply_pending / local.play call layer.tick(seat, match) every control step (core/realtime.py):
          its command is applied and logged like any other, so the episode replays without the skill

The rules (InLoopLayer):
  skill calls   the contract's skills (CONTRACTS): the request is checked against the contract (400 if invalid); at the
                control step it takes effect the skill is called with the seat's whitelisted observation (no images)
                and its answer is checked by the low level's own parser; an error, a time-out or an invalid answer
                lowers to `noop` (nothing changes; counted)
  other acts    the low level's commands pass through only when raw_allowed(seat, match) (the sport decides: e.g. no
                ball in play); otherwise refused (409): the core skill cannot be bypassed with joint commands
  step()        every step_every control steps (tick), with the same state; its command is applied like a hit's
  code          loaded once and kept for a unit (a point); at a unit boundary the skill directory is hashed again and
                the process restarted only if the files changed (the player may improve its skill between points);
                the process runs on a private copy of the files (the player cannot feed it data during a point)
  log           per call: unit, step, function, sha256 of the files, wall time, ok / error / time-out (`calls`;
                written as JSON lines to `log_path` if given)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from core.observe import filter_fields
from core.spec import whitelist
from core.sport import Refused

from .sandbox import SkillError, SkillProcess


def files_sha(path) -> str | None:
    """sha256 over the sorted "relative/path\\0<file sha256>" of the skill directory's regular files (no symlinks,
    no __pycache__): the identity of the code a call ran."""
    p = Path(path)
    if not p.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(p.rglob("*")):
        if f.is_file() and not f.is_symlink() and "__pycache__" not in f.parts and f.suffix != ".pyc":
            h.update(f"{f.relative_to(p).as_posix()}\0".encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


class InLoop:
    """One seat's skill process for a match (see the module docstring)."""

    def __init__(self, skill_dir, module: str, spec: dict, timeouts: dict | None = None, load_timeout_s: float = 30.0,
                 log_path=None):
        self.src, self.module = Path(skill_dir), module
        self.spec, self.timeouts, self.load_timeout_s = spec, dict(timeouts or {}), load_timeout_s
        self.proc, self.sha, self.copy = None, None, None
        self.calls: list[dict] = []
        self.loads: list[dict] = []
        self.log_path = Path(log_path) if log_path else None
        self.unit = None

    def _load(self, unit):
        """(Re)start the process on a private copy of the files if they changed (or nothing runs yet)."""
        sha = files_sha(self.src)
        if self.proc is not None and self.proc.alive and sha == self.sha:
            return
        self.close()
        self.sha = sha
        t0 = time.monotonic()
        if sha is None or not (self.src / f"{self.module}.py").is_file():
            self.loads.append({"unit": unit, "sha256": sha, "ok": False, "why": f"no {self.module}.py"})
            return
        self.copy = Path(tempfile.mkdtemp(prefix="inloop-"))
        for f in sorted(self.src.rglob("*")):
            if f.is_file() and not f.is_symlink() and "__pycache__" not in f.parts:
                dst = self.copy / f.relative_to(self.src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
        for d in [self.copy, *[p for p in self.copy.rglob("*") if p.is_dir()]]:
            d.chmod(0o755)
        for f in self.copy.rglob("*"):
            if f.is_file():
                f.chmod(0o644)
        self.proc = SkillProcess(self.copy, self.module, context={"spec": self.spec}, timeouts=self.timeouts,
                                 load_timeout_s=self.load_timeout_s)
        ok = self.proc.alive
        self.loads.append({"unit": unit, "sha256": sha, "ok": ok, "wall_s": round(time.monotonic() - t0, 4),
                           "error": None if ok else (self.proc.errors or ["?"])[-1][-300:]})

    def refresh(self, unit):
        """At the start of a unit: reload if the files changed."""
        if unit != self.unit:
            self.unit = unit
            self._load(unit)

    def has(self, fn: str) -> bool:
        return self.proc is not None and self.proc.alive and self.proc.has(fn)

    def call(self, fn: str, *args, state: dict, k: int):
        """The skill's answer (None on an error or a time-out); every call is logged."""
        rec = {"unit": self.unit, "k": int(k), "fn": fn, "sha256": self.sha}
        t0 = time.monotonic()
        try:
            if self.proc is None or not self.proc.alive:
                raise SkillError("dead", "no skill process (not loaded, or stopped after a time-out)")
            ret = self.proc.call(fn, *args, state=state)
            rec["ok"] = True
        except SkillError as e:
            ret, rec["ok"], rec["error"] = None, False, f"{e.kind}: {str(e)[:200]}"
        rec["wall_s"] = round(time.monotonic() - t0, 5)
        self.calls.append(rec)
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return ret

    def summary(self) -> dict:
        out = {"loads": self.loads, "calls": len(self.calls), "sha256": sorted({c["sha256"] for c in self.calls
                                                                                 if c["sha256"]})}
        for fn in sorted({c["fn"] for c in self.calls}):
            w = sorted(c["wall_s"] for c in self.calls if c["fn"] == fn)
            out[fn] = {"n": len(w), "errors": sum(1 for c in self.calls if c["fn"] == fn and not c["ok"]),
                       "wall_p50_s": w[len(w) // 2], "wall_p95_s": w[min(len(w) - 1, int(0.95 * len(w)))],
                       "wall_max_s": w[-1]}
        return out

    def close(self):
        if self.proc is not None:
            self.proc.close()
        self.proc = None
        if self.copy is not None:
            shutil.rmtree(self.copy, ignore_errors=True)
            self.copy = None


class InLoopLayer:
    """The low level with the core skill(s) lowered by the player's own implementation (see the module docstring)."""

    level = "low"
    worker = None
    delay_steps = 0

    def __init__(self, low, contracts: dict, loops: dict, decl: dict, raw_allowed=None, noop=None, step_every: int = 2,
                 step_fn: str = "step"):
        self.low, self.contracts, self.loops = low, contracts, loops
        self.allowed = whitelist(decl)
        self.raw_allowed = raw_allowed or (lambda seat, match: True)
        self.noop = noop or {"type": "hold"}
        self.step_every, self.step_fn = int(step_every), step_fn
        self.failures: list[str] = []

    # ------------------------------------------------------------------ the action layer
    def schema(self, match, seat):
        return {**self.low.schema(match, seat), **{c.name: c.request_schema()[c.name] for c in self.contracts.values()}}

    def parse(self, seat, body, match, ctx):
        t = body.get("type") if isinstance(body, dict) else None
        c = self.contracts.get(t)
        if c is not None:
            req = {k: body.get(k) for k in c.args}
            why = c.valid_request(req)
            if why:
                raise Refused(why)
            return {"type": c.name, **req}
        if not self.raw_allowed(seat, match):
            raise Refused(f"skill in the loop: the core skill is played through your own implementation; send "
                          f"{sorted(self.contracts)} (joint commands only while no ball is in play)", 409)
        return self.low.parse(seat, body, match, ctx)

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def _state(self, seat, match):
        st, _ = filter_fields(match.observe(seat), self.allowed)
        st["step"] = int(match.k)
        return st

    def _lowered(self, seat, ret, match, what):
        if ret is None:
            return None
        try:
            return self.low.parse(seat, ret, match, {})
        except Refused as e:
            self.failures.append(f"{what}: {e}"[:300])
            return None

    def lower(self, seat, cmd, prepared, match):
        c = self.contracts.get(cmd.get("type"))
        if c is None:
            return self.low.lower(seat, cmd, prepared, match)
        loop = self.loops[seat]
        loop.refresh(match.unit())
        ret = loop.call(c.name, *c.args_of(cmd), state=self._state(seat, match), k=match.k)
        low = self._lowered(seat, ret, match, c.name)
        info = {"skill": c.name, "sha256": loop.sha, "wall_s": loop.calls[-1]["wall_s"], "ok": low is not None}
        if low is None:
            return dict(self.noop), {**info, "skill_failed": True}
        return low, info

    def tick(self, seat, match):
        """Every control step (core): step() every step_every steps; its command (or None)."""
        loop = self.loops.get(seat)
        if loop is None:
            return None
        loop.refresh(match.unit())
        if match.k % self.step_every or not loop.has(self.step_fn):
            return None
        ret = loop.call(self.step_fn, state=self._state(seat, match), k=match.k)
        return self._lowered(seat, ret, match, self.step_fn)

    def reply(self, seat, cmd, info, match):
        if cmd.get("type") in self.contracts:
            return {"skill": {k: info.get(k) for k in ("skill", "sha256", "wall_s", "ok", "skill_failed")}}
        return self.low.reply(seat, cmd, info, match)
