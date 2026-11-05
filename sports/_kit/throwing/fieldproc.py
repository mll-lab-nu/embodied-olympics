"""The scripted athletes of the single format in a process of their own (opt-in by the match's builder: ThrowSport.build).

The world's process cannot wait for them: the core resumes a match after a review holding the world's lock, so a
resume that waits for the field's next trials stops the Host's heartbeat (live, 10-23: seven level 2 trials took
31 s on a loaded host, the Runner's limit is 30 s, the match void). Here they are thrown ahead, while the player's
trial runs: when the player's trial begins (Ahead.prepare), the worker throws every scripted athlete's trial of the
round and of the next one that the player's trial cannot change (field.Field.options: both ways of a level's athlete
from BOLD_FROM on; a BOSS's rehearsals before it knows its target), round by round, each round's options before
what its picks may need more (field.Field.extend: a BOSS's further rehearsals); when it has ended (Ahead.turn, from the field's
thread of Throws.later) the worker plays the field's turn (sport.field_turn, the same function as in the world's
process) on those, picking each trial as the standings and the player's last trial say (field.Field.pick) and
throwing only what it lacks. Same trials as thrown one by one in the world's process (each trial starts its world
afresh: World.rest resets the MjData, the arbiter and the hold).

The worker is a fresh interpreter (the world's sys.path, the sport's plugin loaded again, its own World and Field);
its jobs and results are pickles over its stdin and stdout. A turn goes first: the turns asked ahead wait while it is
played (it throws what it lacks itself); only the one being thrown finishes before it. It ends with its stdin (close(), or
the world's process gone).

    a = Ahead(plugin, level, who, scripted, winds, jitters, lead)
    a.prepare([(round, bib), ...])        # returns at once
    a.turn(series, sent)                  # [(turn, result, how)] of the field's turn, as Throws.field_throws
    a.parity                              # its Field.parity after the last turn (a BOSS's measured timing)
    a.close()
"""
from __future__ import annotations

import collections
import os
import pickle
import queue
import subprocess
import sys
import threading
import traceback


class Ahead:
    def __init__(self, plugin: str, level: int, who: dict, scripted: list, winds: list, jitters: dict, lead: int = 0):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        self.proc = subprocess.Popen([sys.executable, "-c", "from kit.throwing.fieldproc import main; main()"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.lock = threading.Lock()             # one exchange at a time (prepare from the world's thread, turn from
        self.waiting = 0                         # the field's); replies owed for jobs sent (prepare sends no reply)
        self.parity = None
        self._send(("init", {"plugin": plugin, "level": level, "who": who, "scripted": scripted, "winds": winds,
                             "jitters": jitters, "lead": lead}))

    def _send(self, job) -> None:
        pickle.dump(job, self.proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.flush()

    def prepare(self, turns: list) -> None:
        """Throw ahead every trial the scripted athletes may throw at these turns [(round, bib)] (no reply)."""
        if turns:
            with self.lock:
                self._send(("prepare", turns))

    def turn(self, series, sent) -> list:
        """The field's turn until a player is on turn (sport.field_turn), `series` the final's after the player's
        trial and `sent` its robot's commands in that trial (World.sent)."""
        with self.lock:
            self._send(("turn", series, sent))
            ok, value = pickle.load(self.proc.stdout)
        if not ok:
            raise RuntimeError(f"the field's process: {value}")
        out, self.parity = value
        return out

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()

    def __del__(self):
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:  # noqa: BLE001  (at exit)
            pass


def main():
    """The worker: init, then prepare and turn jobs until its stdin ends."""
    inp, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                # anything printed goes to stderr, not into the replies
    _, init = pickle.load(inp)
    from core.episode import load_plugin
    from kit.throwing import field as fieldmod, scene, sport as sportmod, world as worldmod
    ev = load_plugin(init["plugin"]).ev
    F = worldmod.World(ev, scene.dressing(ev.venue, event=ev.name, default=ev.scene))
    F.react = init["lead"]
    fld = fieldmod.Field(ev, init["level"])
    who, scripted, winds, jitters = init["who"], init["scripted"], init["winds"], init["jitters"]
    opts: dict = {}                              # (round, bib) -> Field.options

    def options(rnd, bib):
        if (rnd, bib) not in opts:
            opts[rnd, bib] = fld.options(F, scripted.index(bib), rnd, winds[rnd - 1], jitters[bib][rnd - 1])
        return opts[rnd, bib]

    def throw(nx, i, behind, rival):
        rnd, bib = nx
        if nx in todo:
            todo.remove(nx)
        return fld.pick(F, opts.pop(nx, None) or options(rnd, bib), i, behind, winds[rnd - 1], jitters[bib][rnd - 1],
                        rival)

    def ahead():
        """One step ahead in the first round asked ahead: a turn's options, else one more trial of a turn's (the
        round is done when none is left)."""
        rnd = todo[0][0]
        turns = [t for t in todo if t[0] == rnd]
        t = next((t for t in turns if t not in opts), None)
        if t is not None:
            options(*t)
            return
        if not any(fld.extend(F, opts[t], winds[rnd - 1], jitters[t[1]][rnd - 1]) for t in turns):
            for t in turns:
                todo.remove(t)
    jobs: queue.Queue = queue.Queue()
    todo: collections.deque = collections.deque()  # the turns asked ahead, not thrown yet

    def read():
        while True:
            try:
                jobs.put(pickle.load(inp))
            except EOFError:
                jobs.put(None)
                return
    threading.Thread(target=read, daemon=True).start()
    while True:
        try:
            job = jobs.get(block=not todo)
        except queue.Empty:                      # nothing new: a step ahead
            ahead()
            continue
        if job is None:
            return
        if job[0] == "prepare":
            todo.extend(job[1])
            continue
        try:
            series, sent = job[1], job[2]
            reply = (True, (sportmod.field_turn(ev, series, who, sent, jitters, throw), fld.parity))
        except BaseException:  # noqa: BLE001  (raised again in the world's process)
            reply = (False, traceback.format_exc()[-2000:])
        pickle.dump(reply, out, protocol=pickle.HIGHEST_PROTOCOL)
        out.flush()
