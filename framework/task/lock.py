"""The source manifest (eo-task-manifest/1, manifest.json) and the lock file (eo-task-lock/1, manifest.lock.json) of a
Task (the source manifest and the resolved one are kept apart; fwspec task-manifest / task-lock schemas).

The source manifest names the sources (the sport, its bodies, the core, the renderers; an Engineer Task's preset platform
policies, sources.policies: bodies/policies.toml) and what is built from them;
the resolver locks every artifact that can change the evaluation to a content digest, computed from the files of the
generated package (so the same sources always give the same lock), the official image by its pinned digest
(framework/task/images.py) and the private resources by their commitments (the hidden seed set of tools/frozen.py).

    manifest(ctx) -> dict                         the source manifest
    resolve(task_dir, ctx, ts, instruction) -> dict   the lock file of a written package
    components(task_dir) -> {name: digest}        the package's component digests (what verify.py recomputes)

Artifacts and what each covers (paths in the package):
    official_runtime  the official world's image: the pinned base image (MuJoCo, numerics); the code below is
                      mounted into it (environment/sim), locked by the component digests
    seat_runtime      the seat image's recipe: its Dockerfile (FROM by digest, pip pins) and every file it copies
    host_runtime      environment/sim/core (without CORE_TOOLS), metering, taskspec.json (the Host, the protocol,
                      the runtime options)
                      and how the backend deploys it: task.toml and the compose file (the Harbor package has files
                      no artifact of the draft schema names; they configure the Host's clock, resources and network)
    world_plugin      environment/sim/sport, kit, skilleval (physics, rules, action layers, observations)
    world_decl        the sport's declaration and the plugin facts the TaskSpec was derived from
    robot_assets      environment/sim/bodies
    renderer          environment/sim/renderers
    judge             tests/ (the verifier: core grading, the sport's grade hook, the contract), not tests/task/
    practice          the practice sandbox tree (also what the practice sidecar mounts), or none
    rules             RULES.md in the seat
    toolkit           the toolkit files of the seat (seat_files/), when the task has them
"""
from __future__ import annotations

import json
from pathlib import Path

from . import canon, images

SCHEMA_LOCK = "eo-task-lock/1"
SCHEMA_MANIFEST = "eo-task-manifest/1"
COMPAT = {"world_interface": "eo-world/1", "seat_protocol": "eo-seat/1", "snapshot_format": "eo-snapshot/1"}
COMMITMENT_SCHEME = "sha256(ro-hidden-seeds/1|sport|seed|salt)"
# Tools that ride along in the core's copy but take no part in a match's evaluation (logs, sites
# and viewers stay outside the image; changing such a tool gives no new release): the core's own tests, the test kit, the post-match diagnosis and the
# spectator video. They are not in the Host's digest, so changing them gives no new release.
CORE_TOOLS = ("tests", "testkit.py", "diagnose.py", "spectator.py")
REPO = Path(__file__).resolve().parents[2]


def seat_context(task: Path) -> Path:
    env = Path(task) / "environment"
    return env / "seat" if (env / "seat" / "Dockerfile").is_file() else env


def _tree(task: Path, rels, exclude=()) -> dict:
    rows = {}
    for rel in rels:
        p = Path(task) / rel
        if p.exists():
            rows.update(canon.tree_files(p, exclude=exclude, prefix=rel.rstrip("/") + "/" if p.is_dir() else rel))
    return rows


def components(task: Path) -> dict:
    """{artifact: digest} of a package's files (everything but the images and the world declaration)."""
    from . import secretset
    task = Path(task)
    sim = "environment/sim"
    ctx = seat_context(task)
    crel = ctx.relative_to(task).as_posix()
    sandbox = next((p for p in (ctx / "practice_sandbox", task / "environment" / "practice_sandbox")
                    if p.is_dir()), None)
    seat_rows = {f"{crel}/{k}": v for k, v in secretset.seat_image_files(task).items()}
    deploy = ["task.toml", "environment/docker-compose.yaml"] + (["environment/Dockerfile"] if crel.endswith("seat")
                                                                   else [])
    out = {
        "host_runtime": canon.digest_files({**_tree(task, [f"{sim}/core"], exclude=CORE_TOOLS),
                                            **_tree(task, [f"{sim}/metering", f"{sim}/taskspec.json", *deploy])}),
        "world_plugin": canon.digest_files(_tree(task, [f"{sim}/sport", f"{sim}/kit", f"{sim}/skilleval"])),
        "robot_assets": canon.digest_files(_tree(task, [f"{sim}/bodies"])),
        "renderer": canon.digest_files(_tree(task, [f"{sim}/renderers"])),
        "judge": canon.digest_files(_tree(task, ["tests"], exclude=("task",))),
        "practice": (canon.digest_files(_tree(task, [sandbox.relative_to(task).as_posix()])) if sandbox
                     else canon.digest_json({"practice": None})),
        "rules": canon.digest_file(ctx / "RULES.md"),
        "seat_runtime": canon.digest_files(seat_rows),
    }
    if (ctx / "seat_files").is_dir():
        out["toolkit"] = canon.digest_files(_tree(task, [f"{crel}/seat_files"]))
    if (task / "environment" / "practice_world").is_dir():    # the sidecar's full practice tree (weights isolation)
        out["practice_world"] = canon.digest_files(_tree(task, ["environment/practice_world"]))
    if (task / "environment" / "practice_player").is_dir():   # the black-box practice player's container mount (10-21)
        out["practice_player"] = canon.digest_files(_tree(task, ["environment/practice_player"]))
    return out


def world_decl_digest(d: dict, facts: dict) -> str:
    return canon.digest_json({"sport.toml": d, "plugin_facts": facts or {}})


def seed_pool(d: dict, cell: str) -> dict | None:
    """The lock's private seed_pool entry: the registered hidden seed set's commitment (tools/frozen.py), None when
    the sport has none (a task without hidden seeds cannot be frozen)."""
    hs = (d.get("official") or {}).get("hidden_seeds")
    if not hs:
        return None
    sport = d["sport"]["name"]
    pub = REPO / "sports" / sport / "seed_commitments.json"
    counts = {c: int(n) for c, n in (hs.get("counts") or {}).items()}
    count = sum(n for c, n in counts.items() if c == cell or c.startswith(cell + "/L"))
    return {"ref": f"private://{sport}/hidden-seeds", "digest": "sha256:" + hs["sha256"],
            "commitment": {"scheme": COMMITMENT_SCHEME, "cell": cell, "count": max(count, 1),
                           "published": canon.digest_file(pub) if pub.is_file() else canon.digest_json(None)}}


def manifest(ctx: dict, ts: dict) -> dict:
    d = ctx["decl"]
    sport = d["sport"]["name"]
    body = ts["slots"]["robots"][0]["body"]
    lib_body = (REPO / "bodies" / body / "body.toml").is_file()
    img = d["sport"]["image"]
    pin = images.load()["images"].get(img) or {}
    recipe = pin.get("recipe")
    sources = {"sport": {"name": sport, "decl": f"sports/{sport}/sport.toml"},
               "bodies": [{"name": body, "decl": f"bodies/{body}/body.toml"}] if lib_body else [],
               "host_runtime": {"name": "eo-host", "decl": "core/__init__.py"},
               "renderer": {"name": "renderers", "decl": "renderers/__init__.py"}}
    if ctx.get("uses_kit"):
        sources["kit"] = [{"name": "kit", "decl": "sports/_kit/"}]
    if ctx.get("policy_records") is not None:     # an Engineer Task: its preset platform policies ([] = none given)
        sources["policies"] = [dict(r) for r in ctx["policy_records"]]
    arts = {"official_runtime": {"build": f"{recipe}/Dockerfile" if recipe else img,
                                 "includes": ["host_runtime", "world_plugin", "world_decl", "robot_assets", "renderer"]},
            "seat_runtime": {"build": "tools/generate.py (the seat Dockerfile)",
                             "includes": ["practice", "rules", "seat_client"] + (["toolkit"] if ctx.get("toolkit")
                                                                                   else [])},
            "world_plugin": {"from": "sport", "entry": "plugin.py"},
            "robot_assets": {"from": "bodies"} if lib_body else {"from": "sport"},
            "judge": {"from": "sport", "entry": d["sport"].get("grade", "grade.py")},
            "practice": {"from": "sport", "entry": "[package] shared_physics + public_practice"},
            "rules": {"from": "sport", "entry": "RULES.md"}}
    if ctx.get("toolkit"):
        arts["toolkit"] = {"from": "sport", "entry": "[seat] files"}
    private = {}
    if (d.get("official") or {}).get("hidden_seeds"):
        private["seed_pool"] = {"ref": f"private://{sport}/hidden-seeds", "kind": "seed_pool",
                                "cell": ts["seeds"]["cell"]}
    if any(s["kind"] == "platform" for s in ts["slots"]["sides"]):
        private["opponent"] = {"ref": f"private://{sport}/opponent", "kind": "opponent"}
    return {"schema": SCHEMA_MANIFEST, "task_key": ts["task_key"],
            "task": {"spec": "taskspec.json", "instruction": "instruction.md"},
            "sources": sources, "artifacts": arts, "private": private,
            "public_closure": {"allow": sorted(ctx.get("public_allow") or []),
                               "deny": sorted(ctx.get("public_deny") or [])}}


def resolve(task: Path, ctx: dict, ts: dict, instruction: str, gaps: list) -> dict:
    """The lock file of the package written at `task` (deterministic: the same sources give the same bytes)."""
    d = ctx["decl"]
    sport, rev = d["sport"]["name"], d["sport"]["revision"]
    comp = components(task)
    pin = images.resolve(d["sport"]["image"])
    crel = seat_context(task).relative_to(task).as_posix()
    body = ts["slots"]["robots"][0]["body"]
    arts = {
        "official_runtime": {"ref": pin["ref"], "digest": pin["digest"]},
        "seat_runtime": {"ref": f"build:{crel}", "digest": comp["seat_runtime"]},
        "host_runtime": {"ref": f"eo-host@{ctx['core_version']}", "digest": comp["host_runtime"],
                         "in": "official_runtime"},
        "world_plugin": {"ref": f"{sport}-world@{rev}", "digest": comp["world_plugin"], "in": "official_runtime"},
        "world_decl": {"ref": f"{sport}-world-decl@{rev}", "digest": world_decl_digest(d, ctx.get("facts")),
                       "in": "official_runtime"},
        "robot_assets": {"ref": body, "digest": comp["robot_assets"], "in": "official_runtime"},
        "judge": {"ref": f"{sport}-judge@{rev}", "digest": comp["judge"]},
        "practice": {"ref": f"{sport}-practice@{rev}" if ctx.get("practice_tree") else "none",
                     "digest": comp["practice"], "in": "seat_runtime"},
        "renderer": {"ref": f"renderers@{ctx['core_version']}", "digest": comp["renderer"], "in": "official_runtime"},
        "rules": {"ref": f"{ts['task_key']}-rules", "digest": comp["rules"], "in": "seat_runtime"},
    }
    if "toolkit" in comp:
        arts["toolkit"] = {"ref": f"{sport}-toolkit@{rev}", "digest": comp["toolkit"], "in": "seat_runtime"}
    if "practice_world" in comp:                        # the sidecar's practice world: every learned weight, never the seat
        arts["practice_world"] = {"ref": f"{sport}-practice-world@{rev}", "digest": comp["practice_world"],
                                  "in": "official_runtime"}
    pp_img = ((d.get("devworld") or {}).get("practice_player") or {}).get("image")
    if "practice_player" in comp:                       # in the official image (or its own), never in the seat
        arts["practice_player"] = {"ref": f"{sport}-practice-player@{rev}", "digest": comp["practice_player"],
                                "in": "practice_player_runtime" if pp_img else "official_runtime"}
        if pp_img:                                      # [devworld.practice_player] image: its container's own image
            pp_pin = images.resolve(str(pp_img))
            arts["practice_player_runtime"] = {"ref": pp_pin["ref"], "digest": pp_pin["digest"]}
    from .spec import gap_list  # noqa: PLC0415
    real_gaps, declared = gap_list(gaps)
    private = {}
    sp = seed_pool(d, ts["seeds"]["cell"])
    if sp:
        private["seed_pool"] = sp
    if any(s["kind"] == "platform" for s in ts["slots"]["sides"]):
        private["opponent"] = {"ref": f"private://{sport}/opponent", "digest": ctx["opponent_digest"]}
    lock = {"schema": SCHEMA_LOCK, "task_key": ts["task_key"],
            "taskspec": {"path": "taskspec.json", "digest": canon.digest_json(ts)},
            "instruction": {"path": "instruction.md", "digest": canon.digest_text(instruction)},
            "artifacts": arts, "private": private, "compat": dict(COMPAT),
            "provenance": {"generator": ctx["generator"], "core": ctx["core_version"], "sport_revision": rev,
                           "legacy_task_id": ctx["tid"],
                           "images": {"official_runtime": {"tag": d["sport"]["image"],
                                                           "repo_digests": pin["repo_digests"]},
                                      **({"practice_player_runtime": {"tag": str(pp_img), "repo_digests":
                                                                      images.resolve(str(pp_img))["repo_digests"]}}
                                         if pp_img and "practice_player" in comp else {})},
                           "plugin_facts": {"source": ctx.get("facts_source"), "stale": ctx.get("facts_stale")},
                           "gaps": real_gaps,
                           "declared": declared,
                           "resolver": "framework.task.lock"}}
    if not sp:
        lock["provenance"]["gaps"] = real_gaps + [{"path": "private.seed_pool",
                                              "why": "the sport has no registered hidden seed set (tools/seeds.py)"}]
    return lock


def without_provenance(lock: dict) -> dict:
    return {k: v for k, v in lock.items() if k != "provenance"}


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


__all__ = ["manifest", "resolve", "components", "without_provenance", "write_json", "seat_context"]
