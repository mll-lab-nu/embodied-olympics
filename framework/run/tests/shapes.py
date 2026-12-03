"""Tasks for the framework's tests, picked by their shape: the framework names no sport
(tools/ci/check-core-purity.sh), so a test asks for "a two-seat duel" and gets the first task of that shape under
tasks/ and build/tasks/ (sorted by directory name, so the pick is stable for a given tree).

    duel()      two entrant seats A and B on two sides, no platform side, at least three public dev seeds including 1,
                a hidden seed cell; realtime, fresh matches allowed (not persistent only), the seats pinned by the
                task's own pool, a practice sidecar per seat;
                one whose only sidecars are the practice ones first, else one with practice players (their own
                containers and networks: the tests read the picked task's services and networks)
    team()      entrant seats only, at least two on each of sides A and B (A1 A2 ... B1 B2 ...), fresh matches
                allowed; 2 v 2 first
    solo()      one entrant seat against a scripted platform side, a Task that plays fresh
    turn_duel() a two-seat turn-based duel (the backend contract tests: short matches), generated example tasks first

$EO_TEST_DUEL, $EO_TEST_TEAM, $EO_TEST_SOLO, $EO_TEST_TURN_DUEL name a task instead.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from framework.run import tasks


@lru_cache(maxsize=None)
def _views() -> tuple:
    out = []
    for root in tasks.task_dirs():
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            try:
                out.append(tasks.view(d))
            except Exception:  # noqa: BLE001  (a half-written or foreign directory)
                continue
    return tuple(out)


def _packaged(tv):
    """The view with its package: a gen-2 checkout keeps only the Task's own files in git, so the package (and with
    it the compose services and the pool) is written first, as the Runner does before a match."""
    d = Path(tv.path)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        try:
            tasks.ensure_package(d)
            return tasks.view(d)
        except Exception:  # noqa: BLE001
            return tv
    return tv


def _services(tv) -> set:
    f = Path(tv.path) / "environment" / "docker-compose.yaml"
    if not f.is_file():
        return set()
    return set((tasks.load_yaml_compose(f).get("services") or {}))


def _pick(env: str, ok, prefer=None) -> str:
    """The first task `ok` accepts; with `prefer`, the first of those it also accepts, else the first."""
    if os.environ.get(env):
        return os.environ[env]
    first = None
    for tv in _views():
        if ok(tv):
            if prefer is None or prefer(tv):
                return tv.path.name
            first = first or tv.path.name
    if first:
        return first
    raise LookupError(f"no task of this shape under {[str(r) for r in tasks.task_dirs()]} (set ${env})")


def _two(tv) -> bool:
    return tv.seats == ["A", "B"] and tv.sides == {"A": "A", "B": "B"} and not tv.platform_sides


@lru_cache(maxsize=None)
def duel() -> str:
    def ok(tv):
        if not (_two(tv) and tv.protocol == "realtime" and len(tv.dev_seeds) >= 3 and 1 in tv.dev_seeds
                and (tv.hidden_cells or tv.seed_cell) and "fresh" in tv.continuity):   # the tests' fixtures are fresh
            return False
        tv = _packaged(tv)
        return bool(tv.pool) and {"practice_a", "practice_b"} <= _services(tv)

    def lean(tv):                           # no practice-player containers (and so no networks of theirs)
        return not any(x.startswith("practice_player") for x in _services(_packaged(tv)))
    return _pick("EO_TEST_DUEL", ok, prefer=lean)


@lru_cache(maxsize=None)
def team() -> str:
    def ok(tv):
        per = [sum(1 for s in tv.seats if tv.sides.get(s) == x) for x in ("A", "B")]
        return (bool(tv.seats) and all(tv.sides.get(s) == s[0] for s in tv.seats) and min(per) >= 2
                and sum(per) == len(tv.seats) and not tv.platform_sides and bool(tv.dev_seeds)
                and "fresh" in tv.continuity)                         # the tests' fixtures are fresh
    return _pick("EO_TEST_TEAM", ok, prefer=lambda tv: tv.seats == ["A1", "A2", "B1", "B2"])


@lru_cache(maxsize=None)
def solo() -> str:
    """A one-seat task that also plays fresh (an ad-hoc `eo run` fixture: not a persistent-only Task)."""
    return _pick("EO_TEST_SOLO", lambda tv: tv.seats == ["A"] and tv.platform_sides and tv.dev_seeds
                 and "fresh" in tuple(getattr(tv, "continuity", ("fresh",)) or ("fresh",)))


@lru_cache(maxsize=None)
def turn_duel() -> str:
    """A turn-based duel, the generated example tasks (build/tasks: the lightest) first."""
    if os.environ.get("EO_TEST_TURN_DUEL"):
        return os.environ["EO_TEST_TURN_DUEL"]
    ok = [tv for tv in _views() if _two(tv) and tv.protocol == "turn" and tv.dev_seeds]
    ok.sort(key=lambda tv: (Path(tv.path).parent.parent.name != "build", "lowlevel" in tv.path.name, tv.path.name))
    if not ok:
        raise LookupError("no turn-based duel under tasks/ or build/tasks/ (set $EO_TEST_TURN_DUEL)")
    return ok[0].path.name


def images_on_host(case) -> None:
    """For a pre-start check test (unittest case): the task's pinned images count as present on this host, so the
    `image.*` and `task_package` rows pass on a CI host without the sports' images (the public repo's GitHub-hosted
    runner; the self-hosted runners hold them). The rows' own logic still runs; only docker's answer is stubbed."""
    from unittest import mock

    from framework.backends import base, docker as dk
    lock_images = base.lock_images

    def present(task):
        lock = task.lock if isinstance(task.lock, dict) else {}
        want = ((lock.get("artifacts") or {}).get("official_runtime") or {}).get("digest")
        with mock.patch.object(dk, "image_identity", lambda ref: {"ref": ref, "id": want, "repo_digests": []}):
            return lock_images(task)
    for p in (mock.patch.dict(os.environ, {"EO_VERIFY_IMAGES": "0"}), mock.patch.object(base, "lock_images", present)):
        p.start()
        case.addCleanup(p.stop)
