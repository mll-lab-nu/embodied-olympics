"""In-process matches of built-in players (no HTTP, no wall clock): what the checks (tools/check) use for the generic
tests, the fairness check and golden recordings. The players see what they would see over HTTP (core/client.py: the
whitelisted observation with the camera images), the actions go through the same action layer, and the episode is the
same episode.jsonl the live service writes, so `python -m core.episode` replays it in a fresh process.

    play(sport, cfg, players, data=None, render=True) -> {"scores", "winner", "decided_by", "ranking", "k", "digest", ...}

Core 0.5.27: a realtime player may answer with a batch {"acts": [...]} (receive: as the live service takes it) and may
declare its own in-process cadence, local_every_s (cadence; else the caller's `every`).
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from . import PROTOCOLS, VERSION
from . import floatmode
from . import score as score_mod
from . import parity as parity_mod
from . import platform_seat as platform_seat_mod
from . import spec as spec_mod
from .acts import ActionQueue, batch_of
from .channel import TeamChannel
from .diaglog import Acts, jsonable, safe, view_steps
from .episode import Episode
from .observe import CameraWorker, filter_fields, players_scene
from .outcome import decide
from .service import own_hook, public_spec
from .sport import FINISHED, PLAYING, UNIT_OVER, PluginFault, Refused, parse_action

MAX_REFUSED = 50                # local play: a player whose actions keep being refused fails the match run

DEFAULT_CLOCK_S = 3600.0


def cadence(player, every: int, dt: float) -> int:
    """core 0.5.27: the world steps between a realtime player's calls in process: its own `local_every_s` (game
    seconds, rounded to whole steps, at least 1) when it declares one, else the caller's `every`. Opt-in (players'
    `every_s` is core/client.py's live loop's wait and stays the live loop's; honouring it here would change the
    in-process cadence of every sport whose players declare one)."""
    s = getattr(player, "local_every_s", None)
    if s is None or not dt:
        return int(every)
    return max(1, int(round(float(s) / float(dt))))


def receive(layer, seat, body, m):
    """core 0.5.27: an in-process player's act body as the live service receives it (core/realtime.py act_step): one
    act, or a batch {"acts": [act, ...]} (core/acts.py batch_of: every act names its entity, one act per entity) whose
    acts the action layer refuses alone (400 / 409: core 0.5.18), the others going on. Returns (the parsed commands,
    the refused acts' exceptions); raises Refused for a body refused as a whole (as an HTTP 400 / 409 would be)."""
    many = batch_of(body)
    if many is not None:
        if not all(isinstance(b.get("entity"), str) and b["entity"] for b in many):
            raise Refused("every act of a batch names its entity (one act per entity)")
        names = [str(b["entity"]) for b in many]
        if len(set(names)) != len(names):
            raise Refused("an entity appears twice in the batch: one act per entity")
    cmds, bad = [], []
    for b in (many if many is not None else [body]):
        try:
            cmds.append(parse_action(layer, seat, b, m, {}))
        except Refused as exc:
            if many is None or isinstance(exc, PluginFault) or exc.code not in (400, 409):
                raise
            bad.append(exc)
    if many is not None:
        ents = [str(c.get("entity", "")) if isinstance(c, dict) else "" for c in cmds]
        if not all(ents) or len(set(ents)) != len(ents):
            raise Refused("every act of a batch names its entity (one act per entity)")
        if not cmds:
            raise bad[0]
    return cmds, bad


class Views:
    """The view a player gets: {"state": core fields + the whitelisted observation, "observation": images}."""

    def __init__(self, sport, cfg, m, decl, render: bool, plugin: str | None = None, channel=None):
        self.sport, self.cfg, self.m, self.render, self.plugin = sport, cfg, m, render, plugin
        self.channel = channel                  # the team channel (core/channel.py), as the live service runs it
        self.allowed = spec_mod.whitelist(decl)
        self.columns = int((decl.get("observation") or {}).get("columns", 2))
        self.cam = None
        self.leaks: list[str] = []
        self.own_images = own_hook(m, "camera_job") or not own_hook(m, "cameras")
        self.log = None                         # diagnostic rows (core 0.2.25): set by play() with an episode
        self.acts = Acts(cfg.seats)

    def view(self, seat, extra: dict, query=None) -> dict:
        obs, bad = filter_fields(self.m.observe(seat, query), self.allowed)
        self.leaks += bad
        if self.channel is not None and self.channel.enabled:       # as Service.observation (core 0.2.21)
            msgs, top = self.channel.messages(seat, self.m.k, self.m.dt or 1.0)   # the recent ones, never consumed
            obs["team_messages"], obs["team_seq"] = msgs, top
            if self.log is not None:
                for d in self.channel.deliver(seat, msgs, self.m.k):
                    self.log("team_delivered", **d)
        out = {"state": {"seat": seat, **extra, **obs}, "observation": {}}
        job, meta = None, {}
        if self.render and self.own_images:
            job, meta = self.m.camera_job(seat)
            if job is not None:
                img = self.sport.worker_call(None, "render", job)
                out["observation"] = {"image_png_b64": base64.b64encode(img["png"]).decode(), **meta}
        elif self.render:
            cams = self.m.cameras(seat, query)
            if cams:
                if self.cam is None:
                    scene = (players_scene(self.sport, self.plugin, self.cfg) if self.plugin else
                             self.sport.scene(self.cfg))
                    self.cam = CameraWorker(scene, self.cfg.renderer)
                job = cams
                img = self.cam.draw(self.m.render_state(), cams, self.columns)
                out["observation"] = {"image_png_b64": base64.b64encode(img["png"]).decode(), "tiles": img["tiles"]}
        if self.log is not None:                # as the service's observe row
            obs_id = self.acts.new_obs(seat)
            self.log("observe", seat=seat, obs_id=obs_id, k=self.m.k, view_steps=view_steps(meta, job, self.m.k),
                     query=query)
        return out


def _header(ep, sport, cfg):
    if ep is not None:
        ep.write("header", cfg=cfg.to_json(), sport=sport.name, revision=sport.revision, protocol=sport.protocol,
                 source_sha=None, versions={"core": VERSION, "sport": sport.revision}, numeric=floatmode.current(),
                 local=True)


def seat_spec(sport, cfg, seat, m=None, plugin=None) -> dict:
    """What GET /spec tells `seat` (without the protocol's timing part)."""
    decl = spec_mod.load(plugin) if plugin else {}
    m = m or sport.build(cfg)
    return {"seat": seat, "side": cfg.side_of(seat), "protocol": PROTOCOLS[sport.protocol], "revision": sport.revision,
            "action_level": cfg.action_level, "play": cfg.play, "format": cfg.format,
            **public_spec(sport, cfg, seat, m, sport.action_layer(cfg.action_level), decl)}


def make_players(sport, cfg, names: dict, plugin=None, seed=None) -> dict:
    """seat -> built-in player, by name (Sport.players())."""
    table = sport.players()
    return {s: table[n](seat_spec(sport, cfg, s, plugin=plugin), s, cfg.seed if seed is None else seed)
            for s, n in names.items()}


def platform_parity(m, queue) -> dict:
    """Core 0.4.7 (core/parity.py): {side: the measured timing of a platform side}: the queue's (platform_commands)
    and the plugin's own (Match.platform_report, a side inside the world)."""
    out = dict(queue.parity_report()) if queue is not None else {}
    f = getattr(m, "platform_report", None)
    for side, rep in ((f() if f is not None else None) or {}).items():
        out[str(side)] = rep if side not in out else {**out[side], "world": rep}
    return out


def play(sport, cfg, players: dict, data: Path | str | None = None, render: bool = True, plugin: str | None = None,
         max_actions: int = 10000, max_steps: int = 10 ** 7, every: int = 5) -> dict:
    """Play one match of built-in players (seat -> player). Turn protocol: the sport's to_move() decides who acts;
    realtime: every `every` control steps each seat may act (core 0.5.27: a player's own local_every_s instead, when it
    declares one: cadence), with one act or a batch of acts for several entities (receive, as the live service); reviews
    end at once. An act takes effect at the boundary
    where the player answered (a built-in player computes in zero time; core 0.5.0: no reaction delay D, and no wall
    clock here, so no planning budget L either); a seat with an act still queued does not observe."""
    decl = spec_mod.load(plugin) if plugin else {}
    spec_mod.check_removed(decl)                        # core 0.5.0: [timing] reaction_delay_steps is refused
    cfg = parity_mod.with_timing(cfg, decl, None, sport.protocol or "realtime")   # core 0.4.7: the seat's timing
    cfg = platform_seat_mod.config(cfg, decl)           # core 0.5.6: a platform side played as a player seat
    m = sport.build(cfg)
    layer = sport.action_layer(cfg.action_level)
    queue = None
    ep = None
    if data is not None:
        Path(data).mkdir(parents=True, exist_ok=True)
        (Path(data) / "episode.jsonl").unlink(missing_ok=True)
        ep = Episode(Path(data) / "episode.jsonl")
    _header(ep, sport, cfg)
    channel = TeamChannel(cfg, decl.get("team_channel"))
    views = Views(sport, cfg, m, decl, render, plugin, channel)
    clocks = {s: DEFAULT_CLOCK_S for s in cfg.seats}
    refused = {s: 0 for s in cfg.seats}
    log = (lambda ev, **row: ep.write(ev, **row)) if ep is not None else (lambda ev, **row: None)
    dlog = safe(log)                                    # diagnostic rows (core/diaglog.py, core 0.2.25)
    if ep is not None:
        views.log = dlog
    acts = views.acts
    refused: dict = {}
    pseat_report = None
    if sport.protocol == "turn":
        n = 0
        while m.phase().state != FINISHED and n < max_actions:
            seat = m.to_move()
            v = views.view(seat, {"phase": "play", "turn": "you", "your_turn": True, "done": False,
                                  "clock_left_s": clocks[seat]})
            body = players[seat].act(v)
            try:
                cmd = parse_action(layer, seat, body, m, {"clock_left_s": dict(clocks)})
            except Refused as exc:                     # an invalid request is refused (HTTP 400 in a real match), not a crash
                refused[seat] = refused.get(seat, 0) + 1
                if isinstance(exc, PluginFault):   # core 0.4.0: the plugin's fault, counted apart
                    dlog("plugin_fault", seat=seat, k=m.k, where=exc.where, cause=exc.cause)
                if refused[seat] > MAX_REFUSED:
                    raise RuntimeError(f"seat {seat}: more than {MAX_REFUSED} refused actions in local play")
                continue
            low, _info = layer.lower(seat, cmd, None, m)
            act_id = acts.new(seat)
            dlog("act_received", seat=seat, k=m.k, act_id=act_id, obs_id_last=acts.last_obs.get(seat), decision=cmd)
            log("cmd", k=m.k, seat=seat, cmd=low)
            k_cmd = m.k
            applied = m.apply(seat, low) or {}
            dlog("effect", seat=seat, act_id=act_id, k=k_cmd, info=jsonable(applied),
                **({"rejected": True} if "rejected" in applied else {}))
            n += 1
        tps = platform_seat_mod.TurnSeats(m)   # our branch: a turn sport's platform seats (core/platform_seat.py)
        if tps:
            pseat_report = tps.report()
            tps.close()
    else:
        plan = {s: sport.worker_init("plan", s, cfg) for s in cfg.seats} if getattr(layer, "worker", None) else {}

        def apply(seat, low, item, when):
            """The queue's apply (core/acts.py ActionQueue): log and apply one low-level command; a rejected tick or
            act counts against the seat (a delayed command does not, as before)."""
            log("cmd", k=m.k, seat=seat, cmd=low)
            applied = m.apply(seat, low) or {}
            rej = "rejected" in applied
            if rej and when not in ("delayed", "platform"):    # (core 0.4.1: a platform side's command, no seat's)
                refused[seat] = refused.get(seat, 0) + 1
            if item is not None and item.get("act_id") is not None:
                dlog("effect", seat=seat, act_id=item["act_id"], k=m.k, **({"rejected": True} if rej else {}))
            return applied

        def dropped(item, why):
            dlog("act_dropped", seat=item["seat"], act_id=item.get("act_id"), k=m.k, why=why)

        # core 0.4.0: the boundary step is the live match's code (core/acts.py ActionQueue): the layer's tick for
        # every seat, the delayed commands due, then the acts due in arrival order. Core 0.4.1: no wall clock here,
        # so no planning budget L (an act is planned synchronously and takes effect at its boundary) and the
        # platform side's commands are waited for (platform_wait, the default: Match.platform_commands), so the
        # match is a function of its inputs
        queue = ActionQueue(layer, delay=int(getattr(layer, "delay_steps", 0) or 0), apply=apply,
                            seats=lambda: cfg.seats, on_drop=dropped)
        # core 0.5.6 (core/platform_seat.py): the platform seats' programs in their own processes; no wall clock here,
        # so each observation's reply is waited for and received at its own step (a program that takes no time)
        pseats = platform_seat_mod.PlatformSeats(sport, plugin, cfg, m, receive=queue.platform_receive, live=False) \
            if plugin else None
        if pseats is not None and not pseats.sides:
            pseats = None

        def say(seat, v):
            """a built-in player's team-channel message (optional message(view) -> text | None; core 0.2.21), sent
            under the channel's limits as POST /<seat>/say would be (a refused message is dropped)"""
            f = getattr(players[seat], "message", None)
            text = f(v) if f is not None and channel.enabled else None
            if text and channel.say(seat, text, m.k, m.dt or 1.0)[0] == 200:
                log("team", seat=seat, k=m.k, seq=channel.seq.get(cfg.side_of(seat)), text=text)

        steps = {s: cadence(players[s], every, m.dt) for s in cfg.seats}   # core 0.5.27
        while m.phase().state != FINISHED and m.k < max_steps:
            if m.phase().state == UNIT_OVER:
                queue.drop_all("unit_over")             # the acts of an ended unit never take effect
                log("resume", k=m.k)
                m.resume()
            if pseats is not None and m.phase().state == PLAYING:   # core 0.5.6: observed after the step, answered
                pseats.observe(m, m.k, m.unit())                     # at once (received at this step)
            queue.apply_due(m)                          # the tick, the delayed commands due, the acts due
            for seat in cfg.seats:
                if m.k % steps[seat] != 0:          # core 0.5.27: the player's own cadence (cadence)
                    continue
                if queue.waiting(seat):             # one act in flight (not yet at its boundary)
                    continue
                v = views.view(seat, {"phase": "running", "world": "running", "step": m.k,
                                      "t_sim": m.k * m.dt, "done": False})
                body = players[seat].act(v)
                say(seat, v)
                if body is None:
                    continue
                try:
                    cmds, bad = receive(layer, seat, body, m)   # core 0.5.27: one act or a batch
                except Refused as exc:             # refused as in a real match (HTTP 400): the world goes on
                    refused[seat] = refused.get(seat, 0) + 1
                    if isinstance(exc, PluginFault):   # core 0.4.0: the plugin's fault, counted apart
                        dlog("plugin_fault", seat=seat, k=m.k, where=exc.where, cause=exc.cause)
                    continue
                if bad:                            # a batch's acts refused alone (core 0.5.18's rule)
                    refused[seat] = refused.get(seat, 0) + len(bad)
                items = []
                for cmd in cmds:
                    act_id = acts.new(seat)
                    dlog("act_received", seat=seat, k=m.k, act_id=act_id, obs_id_last=acts.last_obs.get(seat),
                        seen=m.k, entity=(cmd.get("entity") if isinstance(cmd, dict) else None), decision=cmd)
                    job = layer.snapshot(seat, cmd, m, m.k)
                    prepared = None
                    if job is not None:             # the planning, synchronously (the seat's plan worker)
                        prepared = sport.worker_call(plan[seat], "plan", job) if plan else layer.prepare(job)
                    items.append({"seat": seat, "entity": cmd.get("entity") if isinstance(cmd, dict) else None,
                                  "cmd": cmd, "prepared": prepared, "unit": m.unit(), "arrived": time.monotonic(),
                                  "seen": m.k, "act_id": act_id})
                queue.submit(items)                # a batch's acts together, as the live service queues them
                queue.apply_due(m, tick=False, delayed=False)     # it takes effect at this boundary
            events = m.step()
            if events:
                dlog("event", k=m.k, events=jsonable(events))
        queue.drop_all("match_over")                    # never took effect: the match ended first
        if pseats is not None:
            pseat_report = pseats.report()
            pseats.close()
    finished = m.phase().state == FINISHED
    log("end", k=m.k, reason="match_over" if finished else "unfinished")
    out = decide(m, None, None, cfg.side_list(), cfg.side_of, draw_after=cfg.draws)
    res = {"scores": m.scores(), "winner": out.winner, "decided_by": out.decided_by, "ranking": out.ranking,
           "solo": out.solo, **({"draw": True} if out.draw else {}),   # core 0.5.2: named only for a draw
           "k": m.k, "digest": m.state_digest(), "finished": finished,
           "observation_leaks": sorted(set(views.leaks)), "rejected": refused, "final_fields": m.final_fields(),
           "continuous": score_mod.compute(m, decl, cfg.side_list())}
    if sport.protocol != "turn" and pseats is not None:   # core 0.5.6
        res["platform_seat"] = pseat_report
    elif sport.protocol == "turn" and pseat_report is not None:   # our branch: a turn sport's platform seats
        res["platform_seat"] = pseat_report
    pp = platform_parity(m, queue)
    if pp:                                              # core 0.4.7: only a match with a platform side reports
        res["platform_parity"] = pp
    if data is not None:
        (Path(data) / "local_result.json").write_text(json.dumps(res, default=float))
    return res
