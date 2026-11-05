"""Tests of core 0.4.0's configuration path (IMPL-CORE item 1): core/taskspec.py is the one reader of a task's
configuration and of the process environment; the allowed environment overrides are recorded; the match configuration
(and with it the slowdown) has one path; eo-taskspec/1 files read onto the same TaskSpec; the fixture's binding; the
lint (tools/ci/check-core-env.py). Standard library only (no simulator):
    python3 core/tests/test_taskspec_env.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import taskspec  # noqa: E402


@contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        taskspec.reset()
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        taskspec.reset()


def lint():
    spec = importlib.util.spec_from_file_location("check_core_env", ROOT / "tools" / "ci" / "check-core-env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RO = {"schema": "ro-taskspec/1", "id": "x-duel", "sport": "fixture", "format": "duel", "seats": ["A", "B"],
      "sides": None, "level": None, "track": "engineer", "protocol": "eai-standard-realtime/1.0",
      "timing": {"prepare_s": 120, "review_s": 30, "match_s": 900, "clock_s": None},
      "options": {"timing.slowdown": 10, "review.source": "shell", "timing.t0": "barrier"}}

EO = {"schema": "eo-taskspec/1", "task_key": "fixture-team-engineer", "sport": "fixture", "track": "engineer",
      "action_layer": "joint", "format": "team", "protocol": "realtime", "seat_protocol": "eo-seat/1",
      "continuity": "persistent",
      "slots": {"robots": [{"id": "r1", "body": "b"}, {"id": "r2", "body": "b"}, {"id": "r3", "body": "b"},
                           {"id": "r4", "body": "b"}],
                "sides": [{"id": "A", "kind": "entrant", "robots": ["r1", "r2"], "team_channel": True,
                           "seats": [{"id": "A1", "robots": ["r1"]}, {"id": "A2", "robots": ["r2"]}]},
                          {"id": "B", "kind": "entrant", "robots": ["r3", "r4"],
                           "seats": [{"id": "B1", "robots": ["r3", "r4"]}]}],
                "first": {"choices": ["A", "B"], "meaning": "kick-off"}},
      "timing": {"control_dt_s": 0.01, "slowdown": 5, "period_s": 0.05,
                 "start_barrier": {"t0_wait_s": 300, "lead_s": 0.5}, "prepare_s": 600, "wall_cap_s": 9000,
                 "grace_s": 120, "clock_s": None},
      "termination": {"rule": {"ref": "goals", "text": "first to 3"}, "max_units": 5, "max_unit_sim_s": 60,
                      "max_sim_s": 300, "wall_bound_s": 3000},
      "action": {"layer_delay_steps": 0, "in_flight_per_robot": 3, "limits": "derived",
                 "batch": True, "safe_action": {"on_silence": "hold_last", "on_exit": "park", "text": "holds"}},
      "sensors": {"renderer": "mujoco", "cameras": [], "state": {"fields_ref": "default", "latency_steps": 0},
                  "reply_views": {"enabled": False}},
      "practice": {"access": "throughout", "package": "open"},
      "review": {"after": "unit", "window_s": 45, "on_timeout": "auto_resume", "early_resume": "all_due_ready",
                 "submitter": "agent", "why_max_chars": 2000, "plan_max_chars": 2000,
                 "diagnostics": ["missing", "empty", "template"]}}


def write_spec(doc) -> Path:
    d = Path(tempfile.mkdtemp(prefix="ts-env-"))
    (d / "taskspec.json").write_text(json.dumps(doc))
    return d / "taskspec.json"


# ---------------------------------------------------------------------------------------------------- the lint
def test_no_core_module_but_the_loader_touches_the_environment():
    mod = lint()
    assert mod.findings(ROOT) == [], mod.findings(ROOT)
    assert mod.undeclared(ROOT) == [], mod.undeclared(ROOT)
    tmp = Path(tempfile.mkdtemp(prefix="ts-lint-"))
    shutil.copytree(ROOT / "core", tmp / "core", ignore=shutil.ignore_patterns("__pycache__", "tests"))
    (tmp / "core" / "sneaky.py").write_text("import os\nA = os.environ.get('X')\nB = os.getenv('Y')\n"
                                            "from os import environ\nos.environ['Z'] = '1'\n")
    (tmp / "core" / "sneaky2.py").write_text("from core import taskspec\nV = taskspec.setting(\"NOT_A_NAME\")\n")
    found = mod.findings(tmp)
    assert sum("sneaky.py" in f for f in found) == 4, found
    assert any("NOT_A_NAME" in f for f in mod.undeclared(tmp))


def test_every_name_is_declared_once_with_a_kind():
    for name, var in taskspec.ENV.items():
        assert var.kind in taskspec.KINDS, (name, var)
    for p, var in taskspec.ENV_PATTERNS.items():
        assert var.kind in taskspec.KINDS, (p, var)
    for name in ("PLAYER_MODE_A", "PLAYER_MODE_B2", "RO_PLAYER_CONFIG_A1", "RO_RENDER_A_CPUS", "RO_PLAN_B1_CPUS"):
        taskspec.declared(name)
    for bad in ("HOME", "PLAYER_MODE_", "RO_render_A_CPUS", "OPENROUTER_API_KEY"):
        try:
            taskspec.declared(bad)
            raise AssertionError(f"{bad} declared")
        except KeyError:
            pass
    # every allowed override is in the table, as kind override
    for name in taskspec.LEGACY_ENV:
        assert taskspec.ENV[name].kind == "override", name


def test_setting_defaults_and_explicit_environ():
    e = {"RCB_DATA": "/tmp/d", "SEAT": "", "PLAYER_MODE_A": "oracle"}
    assert taskspec.setting("RCB_DATA", environ=e) == "/tmp/d"
    assert taskspec.setting("SEAT", environ=e) == "A"                      # empty = unset: the default
    assert taskspec.setting("SEAT", None, environ=e) is None
    assert taskspec.setting("PLAYER_MODE_A", environ=e) == "oracle"
    assert taskspec.setting_float("RO_REPLAY_TIMEOUT_S", environ={}) == 600.0
    assert taskspec.pairs("A=seat_a,B=seat_b") == {"A": "seat_a", "B": "seat_b"}
    s = taskspec.seat_settings({"SIM_URL": "http://x:1", "RO_AGENT_SHELLS": "harn, node", "SEAT": "B"})
    assert s["sim_url"] == "http://x:1" and s["seat"] == "B" and s["agent_shells"] == ("harn", "node")
    assert s["practice_url"] == "http://practice:8100" and s["session_wait_s"] == 900.0


def test_process_knobs_are_set_and_put_back_through_the_loader():
    """core/spectator.py's render variables (LP_NUM_THREADS, IMAGEIO_FFMPEG_EXE) go through taskspec: declared names
    only, and process_restore puts back what process_snapshot read (an unset name is unset again)."""
    names = ("LP_NUM_THREADS", "IMAGEIO_FFMPEG_EXE")
    before = {k: os.environ.get(k) for k in names}
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/x/ffmpeg"
    os.environ.pop("LP_NUM_THREADS", None)
    try:
        saved = taskspec.process_snapshot(names)
        assert saved == {"LP_NUM_THREADS": None, "IMAGEIO_FFMPEG_EXE": "/x/ffmpeg"}, saved
        taskspec.process_update({"LP_NUM_THREADS": "3", "IMAGEIO_FFMPEG_EXE": "/y/ffmpeg"})
        assert taskspec.setting("LP_NUM_THREADS") == "3" and taskspec.setting("IMAGEIO_FFMPEG_EXE") == "/y/ffmpeg"
        taskspec.process_restore(saved)
        assert "LP_NUM_THREADS" not in os.environ and os.environ["IMAGEIO_FFMPEG_EXE"] == "/x/ffmpeg"
        for bad in (lambda: taskspec.process_update({"HOME": "/"}), lambda: taskspec.process_snapshot(["HOME"])):
            try:
                bad()
                raise AssertionError("an undeclared name was accepted")
            except KeyError:
                pass
    finally:
        taskspec.process_restore(before)


# ---------------------------------------------------------------------------------------------------- overrides
def test_allowed_overrides_are_each_recorded():
    path = write_spec(RO)
    with env(RO_TASKSPEC=str(path), RO_SLOWDOWN="20", READY_TIMEOUT_S="5", RO_FORMAT="match", RO_LEVEL="2",
             RO_TEAM_CHANNEL="off", RO_SEATS="A,B", RCB_ACTION_LEVEL="low", RO_PARAMS='{"k": 1}'):
        ts = taskspec.load()
    assert ts.options["timing.slowdown"] == 20.0 and ts.timing["review_s"] == 5.0
    assert ts.match["format"] == "match" and ts.match["level"] == 2 and ts.match["params"] == {"k": 1}
    assert ts.team_channel == "off"
    # recorded: every value that differs from the file; not: the same seats and track, a level the file leaves open
    # (null: the run chooses it) and params the file does not state
    assert ts.overrides == {"options.timing.slowdown": 20.0, "timing.review_s": 5.0, "match.format": "match",
                            "team_channel": "off"}, ts.overrides
    assert ts.record()["overrides"] == ts.overrides
    with env(RO_TASKSPEC=str(path)):
        assert taskspec.load().overrides == {}
    # without a file nothing is an override, every value is the environment's
    with env(RO_TASKSPEC=str(path.parent / "none.json"), RO_SLOWDOWN="20", RO_FORMAT="match"):
        ts = taskspec.load()
        assert ts.overrides == {} and ts.options["timing.slowdown"] == 20.0 and ts.match["format"] == "match"
        assert ts.options["timing.t0"] == "service_start" and ts.options["review.source"] == "shell"   # lead 10-21


def test_the_slowdown_has_one_path():
    """RO_SLOWDOWN (and RCB_SLOWDOWN) reach the match only through TaskSpec timing.slowdown -> MatchConfig."""
    try:
        from core.serve import config_from_env           # the sim image (python >= 3.11, numpy)
    except ImportError:
        def config_from_env(ts=None, protocol=None):       # the same path, without the service's imports
            ts = ts if ts is not None else taskspec.load()
            return taskspec.match_config(ts, taskspec.fixture(tuple(ts.match.get("seats") or ("A", "B"))), protocol)
    path = write_spec(RO)
    with env(RO_TASKSPEC=str(path)):
        cfg = config_from_env()
        assert cfg.slowdown == 10.0 and cfg.seats == ("A", "B") and cfg.format == "duel"
    with env(RO_TASKSPEC=str(path), RCB_SLOWDOWN="3"):
        ts = taskspec.load()
        assert config_from_env(ts).slowdown == 3.0 and ts.overrides == {"options.timing.slowdown": 3.0}
        assert config_from_env(ts, "turn").slowdown is None                 # a turn sport has none
    with env(RO_TASKSPEC=str(path.parent / "none.json"), RO_SLOWDOWN=None, RCB_SLOWDOWN=None, RO_SEATS="A1,B1",
             RO_SIDES="A1=A,B1=B", RO_SEED="7", RO_FIRST="B"):
        cfg = config_from_env()
        assert cfg.slowdown is None and cfg.seats == ("A1", "B1") and cfg.sides == {"A1": "A", "B1": "B"}
        assert cfg.seed == 7 and cfg.first == "B"


def test_ro_taskspec_may_carry_its_own_sensors():
    """core 0.5.5: a task whose cameras differ from its sport's (one track's every-step camera) states them in its
    ro-taskspec/1 file: delivery and the cameras' latency reach the world; a file without them declares none."""
    from core.service import camera_model
    sens = {"delivery": "every_step", "cameras": [{"id": "behind", "latency_steps": 4}, {"id": "side", "latency_steps": 4}]}
    with env(RO_TASKSPEC=str(write_spec(dict(RO, sensors=sens)))):
        ts = taskspec.load()
    assert ts.camera_latency_steps == 4 and ts.sensors["delivery"] == "every_step" and ts.overrides == {}
    assert camera_model(ts, {"observation": {"camera_model": "request"}}) == "stream"   # the task's, over the sport's
    with env(RO_TASKSPEC=str(write_spec(RO))):
        ts = taskspec.load()
    assert ts.sensors is None and ts.camera_latency_steps is None
    assert camera_model(ts, {"observation": {"camera_model": "request"}}) == "request"


def test_eo_taskspec_reads_onto_the_same_taskspec():
    path = write_spec(EO)
    with env(RO_TASKSPEC=str(path)):
        ts = taskspec.load()
    assert ts.id == "fixture-team-engineer" and ts.protocol == "realtime" and ts.track == "engineer"
    assert ts.options["timing.slowdown"] == 5.0 and ts.options["practice.package"] == "open"
    assert ts.options["review.source"] == "shell" and ts.options["timing.t0"] == "barrier"   # submitter agent
    any_proc = dict(EO, review={**EO["review"], "submitter": "any_seat_process"})              # (lead 10-21)
    with env(RO_TASKSPEC=str(write_spec(any_proc))):
        assert taskspec.load().options["review.source"] == "seat"     # a Task's declared research variant
    assert ts.timing["review_s"] == 45.0 and ts.timing["barrier_lead_s"] == 0.5 and ts.timing["t0_wait_s"] == 300.0
    assert ts.timing["wall_cap_s"] == 9000.0 and ts.timing["grace_s"] == 120.0 and ts.timing["prepare_s"] == 600.0
    assert ts.match["seats"] == ("A1", "A2", "B1") and ts.match["sides"] == {"A1": "A", "A2": "A", "B1": "B"}
    assert ts.match["robots"] == {"A1": ("r1",), "A2": ("r2",), "B1": ("r3", "r4")}
    assert not hasattr(ts, "reaction_delay") and ts.layer_delay() == 0 and ts.in_flight_per_robot() == 3
    bad = dict(EO, action={**EO["action"], "reaction_delay_steps": 2})        # core 0.5.0: refused, with the reason
    with env(RO_TASKSPEC=str(write_spec(bad))):
        try:
            taskspec.load()
            raise AssertionError("action.reaction_delay_steps was accepted")
        except ValueError as exc:
            assert "reaction_delay_steps" in str(exc) and "r + L" in str(exc), exc
    assert ts.safe_action()["on_exit"] == "park" and ts.continuity == "persistent"
    assert ts.termination["max_units"] == 5 and ts.review["on_timeout"] == "auto_resume"
    assert ts.record()["schema"] == "eo-taskspec/1"
    plat = dict(EO, slots={"robots": EO["slots"]["robots"][:2], "first": EO["slots"]["first"],
                           "sides": [{"id": "A", "kind": "entrant", "robots": ["r1"],
                                      "seats": [{"id": "A", "robots": ["r1"]}]},
                                     {"id": "B", "kind": "platform", "robots": ["r2"],
                                      "controller": {"ref": "opponent_l3", "kind": "scripted", "level": "L3"}}]})
    with env(RO_TASKSPEC=str(write_spec(plat))):
        ts = taskspec.load()
    assert ts.match["seats"] == ("A",) and ts.match["sides"] is None and ts.match["level"] == 3
    assert ts.match["platform"] == {"B": {"ref": "opponent_l3", "kind": "scripted", "level": "L3", "robots": ["r2"]}}


def test_the_track_is_declared_never_inferred():
    """fwspec_decisions_1020 #5: the track is the task's explicit declaration; the action level (the sport's layer) is
    separate: a single-layer sport whose one layer is the joint one may be an Athlete task."""
    single = dict(RO, track="athlete")
    with env(RO_TASKSPEC=str(write_spec(single)), RCB_ACTION_LEVEL="low"):
        ts = taskspec.load()
        assert ts.track == "athlete" and ts.match["action_level"] == "low" and ts.overrides == {}
    with env(RO_TASKSPEC=str(write_spec({k: v for k, v in RO.items() if k != "track"}))):
        assert taskspec.load().track is None                  # a gen-1 file without it: unknown, not inferred
    for bad in ({k: v for k, v in EO.items() if k != "track"}, dict(RO, track="low")):
        with env(RO_TASKSPEC=str(write_spec(bad))):
            try:
                taskspec.load()
                raise AssertionError("a file without a valid track loaded")
            except ValueError:
                pass
    with env(RO_TASKSPEC=str(write_spec(dict(EO, track="athlete", action_layer="skill"))), RCB_ACTION_LEVEL="low"):
        ts = taskspec.load()                                  # gen-2: a single-layer sport's "low" layer, Athlete
        assert ts.track == "athlete" and ts.action_layer == "skill" and ts.match["action_level"] == "low"
        assert ts.overrides == {}, ts.overrides


def test_fixture_binding():
    d = Path(tempfile.mkdtemp(prefix="ts-fx-"))
    (d / "fixture.json").write_text(json.dumps({"schema": "eo-fixture/1", "fixture_id": "F-0007", "first": "B",
                                                "codes": {"A": "Opponent-7", "B": "Opponent-12"},
                                                "continuity": "persistent",
                                                "carry_in": {"A": {"line": "l1", "position": 3, "snapshot": "x",
                                                                   "from_run": None}, "B": "none"}}))
    e = {"RO_SEED": "42", "PLAYER_MODE_A": "oracle", "RCB_PLAYER_MODE": "model", "RO_PLAYER_CONFIG_B": "cfg-b",
         "RO_FIXTURE": str(d / "fixture.json"), "RO_SEED_INDEX": "3"}
    fx = taskspec.fixture(("A", "B"), e)
    assert fx["seed"] == 42 and fx["first"] == "B" and fx["modes"] == {"A": "oracle", "B": "model"}
    assert fx["players"] == {"A": "", "B": "cfg-b"} and fx["codes"] == {"A": "Opponent-7", "B": "Opponent-12"}
    assert fx["fixture_id"] == "F-0007" and fx["seed_index"] == 3
    assert fx["continuity"]["carry_in"]["A"]["position"] == 3
    cont = {"mode": "persistent", "seats": {"A": {"position": 2, "of": 3, "carried": ["workspace", "home"]}},
            "disk": {"cap_bytes": 20 << 30, "warn_at": 0.8}}   # the Runner's RO_CONTINUITY (no fixture file in the world)
    fx = taskspec.fixture(("A", "B"), {"RO_CONTINUITY": json.dumps(cont)})
    assert fx["continuity"] == {"mode": "persistent", "disk": {"cap_bytes": 20 << 30, "warn_at": 0.8},
                                "carry_in": {"A": {"position": 2, "of": 3, "carried": ["workspace", "home"]}}}
    fx = taskspec.fixture(("A",), {"RO_SEAT_CODES": "A=Opponent-1,B=Opponent-2", "RO_FIRST": "A"})
    assert fx["codes"] == {"A": "Opponent-1", "B": "Opponent-2"} and fx["first"] == "A" and fx["seed"] == 1


def test_replace_is_not_an_override():
    path = write_spec(RO)
    with env(RO_TASKSPEC=str(path)):
        ts = taskspec.load().replace(options={"timing.t0": "service_start"}, timing={"prepare_s": 5})
    assert ts.options["timing.t0"] == "service_start" and ts.timing["prepare_s"] == 5 and ts.overrides == {}


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
