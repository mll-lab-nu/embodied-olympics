#!/usr/bin/env python3
"""The generator (gen-2; docs/ARCHITECTURE.md §3, §5): a sport's declarations
(sports/<sport>/sport.toml [[tasks]]) x the core -> Task directories. Only this writes generated task directories.

gen-2: every task directory holds the Task's own files - taskspec.json (TaskSpec v1, eo-taskspec/1),
instruction.md (the 9-section instruction, from the TaskSpec), manifest.json (the source
manifest), manifest.lock.json (the lock: every evaluation dependency by content digest, the official image by its
pinned digest, the private resources by commitment) and release.json (the candidate release: the release digest over
the three files) - next to the Harbor package the backend runs (task.toml, environment/, tests/, solution/; the
package is a build product of the same sources, checked against the lock by framework/task/verify.py; git holds
only the Task's own files, .gitignore the package, `python3 tools/generate.py` or `generate.py ensure TID` writes
it). The seat image
holds only the public list (the practice sandbox's manifest, the toolkit, RULES.md, the client), runs as the non-root
user `player` with no-new-privileges; the practice sidecar mounts only the practice tree (the public list), never the
simulator directory. framework/task/ has the library (TaskSpec, instruction, rules, lock, release, verify, the secret
set scan); this file decides what goes where.

    python3 tools/generate.py [SPORT ...]          write the tasks of every sport with status "sport"
    python3 tools/generate.py check [SPORT ...]    exit 1 if a written task differs from what would be written (its
                                                   Task files; its package too when the directory holds one); a task
                                                   listed in tasks/STALE (one id per line, # comments) only reports
    python3 tools/generate.py ensure TID [TID ...] the Runner's step before a match: write the task's package if it is
                                                   missing or does not match the task's lock, then check it (exit 1:
                                                   do not start); --variant continuity=persistent: the Series release.
                                                   TID: a task directory id or its task key
    python3 tools/generate.py machine [SPORT ...]  every task's match machine (vCPU): player seats, the world cap and
                                                   its split, platform seat, system, practice players, the total and
                                                   the declared minimum stable world
    python3 tools/generate.py --out DIR SPORT      write into DIR (the checks' build directory)
    python3 tools/generate.py [--out DIR] --task TID[,TID...] SPORT    only these tasks
    python3 tools/generate.py --out DIR --task TID --variant KEY=VALUE [--variant ...] SPORT
                                                   an experiment arm: task TID with these TaskSpec options, written as
                                                   TID__<key>-<value>[__...] (keys sorted; variant_of = TID, arm = the
                                                   options); e.g. --variant practice.access=preparation ->
                                                   TID__access-preparation. Variants are never committed.
                                                   --devworld-access V / --practice-package V: the same as --variant
                                                   practice.access=V / practice.package=V

TaskSpec (core/taskspec.py): environment/sim/taskspec.json (= tests/taskspec.json),
read by core/taskspec.py, the one place the core reads a task's options from; task.toml [metadata.taskspec] has its id,
sha256 and options. The options (core/taskspec.py DEFAULTS, CHOICES): practice.package, practice.access,
timing.slowdown, timing.t0, timing.match_cap, review.source, final_program, act.limits, api.outage_rule; precedence
--variant > the task entry's options = {...} > sport.toml [options] > the defaults. In TOML the options are written
with their dotted key quoted ("practice.package" = "open") or by these names: practice_package, devworld_access
(practice_access), slowdown, t0, match_cap, review_source, final_program, act_limits, api_outage_rule. The legacy keys
read the same: [devworld] access / package (sport), a task entry's devworld_access / practice_package / slowdown, and
[timing] slowdown (sport). An option that does not apply to the task keeps its default: practice.* without a practice
world, timing.slowdown (None) in a turn-based sport.

Where: tasks/<id>/ for the Engineer track of a sport with publish = true (the ranked Tasks, committed);
build/tasks/<id>/ (gitignored) for every other Task: the Athlete track (unranked, written on demand: `generate.py
ensure <id or task key>`, or `eo run --task <key>`) and every task of a sport with publish = false (the example
sport). Task id: <sport>-<format>-<play>[-lowlevel]-standard ("-lowlevel" only when the sport also
has a high level). No sport name appears in this file; python >= 3.11, stdlib only.

A task directory:
  task.toml, instruction.md, README.md           rendered from sport.toml (rules, deviations, tiebreaks, timing)
  environment/docker-compose.yaml                the sim service (core/launch.py) + one container per seat
  environment/sim/                               tools/sportlib.assemble_sim: core/, renderers/, metering/, sport/
  environment/Dockerfile, [seat/]Dockerfile      the player image: standard client pins + the generic `game`
  tests/                                         the Judge (framework/judge as eo_judge/, entry grade.py), the
                                                 sport's grade.py, contract.json, nocode audit
  solution/                                      the sport's reference player over HTTP (core/client.py)

Optional declarations (absent = nothing changes in the written task):
  [seat] / [seat.<action level>]  the player image's extras, for every task / that action level's tasks only:
                                  pip = ["pkg==version", ...] (installed with the client pins as constraints, then
                                  `pip check`), files = {"/image/path" = "path in sports/<sport>/"}, run = ["shell
                                  command run at build time", ...], note = "one sentence for the prompt"
  [seat.low] policies             the Engineer seat's preset platform policies (default [] = nothing given):
                                  ids of the robot library's catalog (bodies/policies.toml) that fit the sport's
                                  bodies; the seat holds exactly their files, the layer's commands of unlisted policies
                                  stop the generation, chapter 5 states one catalog line per id (sport_bodies,
                                  policy_problems, policy_context below)
  [body] name, hand, controllers  a robot of the robot library (bodies/README.md) with its attachment and the control
                                  libraries the sport imports: the simulator directory gets them with configuration.json
                                  (tools/sportlib.copy_body); task.toml names the robot and the configuration id
  [arm] body                      the real robot arm the sport's arms are held to (bodies/<body>/body.toml, enforced by
                                  bodies/limits.py): the simulator directory gets them (tools/sportlib.copy_arm_limits)
                                  and task.toml / README name the body as the robot; [arm] files = shared bodies/
                                  modules the simulator imports too (e.g. ["trajopt.py"])
  [legs] body                     a limits-only legged robot (bodies/__init__.py LEGS; the sport's scene carries the
                                  model): its body.toml and the limit / servo path (tools/sportlib.copy_leg_limits)
  [[tasks]] slowdown              realtime: the task's default slowdown (else [timing] slowdown)
  [[tasks]] agent_timeout_s       the agent's time budget (default 7200)
  [[tasks]] series_rule           a persistent solo Task: its series' ranking rule (TaskSpec scoring.series_rule;
                                  mean_round@1, last_round@1 or best_round@1; absent: the competition default
                                  mean_round@1)
  [[tasks]] timing                the task's own [timing] keys over the sport's (task_decl), e.g. a longer
                                  preparation for one track: timing = { start_timeout_s = 7200 }
  [timing] replay_timeout_s,      the sim's limits after the match: the fresh-process replay (default 600 s), then the
           video_timeout_s        spectator video (default 300 s); the verifier's collect waits for both
  [official.hidden_seeds]         sha256 + counts per cell (format x level) of the sport's hidden official seed set (core 0.2.14,
                                  core/seeds.py, tools/seeds.py): contract.json gets them with the public commitments
                                  (sports/<sport>/seed_commitments.json, checked against the sha256); the sim service
                                  takes the seed's salt from RCB_SEED_SALT
  [score]                         the continuous score (core 0.2.14, core/score.py): contract.json and the README
  [modes.high] / [modes.low]      the two modes (framework/skilleval/README.md): a high task's prompt names the skill API; a low
                                  task's prompt gets the engineering task (implement the skill API: deliverable,
                                  toolkit, practice requests, the post-match evaluation) and its task.toml the
                                  deliverable and the evaluation command
  [modes.low] official            the official engineer task (decided 2026-10-18): "open" = open robot
                                  control: the agent's program drives the robot through the low action level at any
                                  time (no prescribed skill); every action goes through /act: no on-board controller,
                                  no skill container ([modes.low.inloop] is ignored; the decision of
                                  2026-10-19); the prompt gets the open section; the deliverable is OPTIONAL and the
                                  post-match hidden-request test an optional diagnostic, not scored; task.toml
                                  engineer_task = "open", skill_deliverable_required = false. The oracle is
                                  [modes.low] oracle_class (default [players] reference_class) with our reference
                                  skill in solution/skill (a library it may use); optional open_note: a prompt line;
                                  optional oracle_files = ["path in sports/<sport>/", ...]: files the oracle's module
                                  loads (e.g. the platform's own learned skills when the seat's toolkit has none),
                                  copied into solution/ at the same relative path (the oracle run only: never the
                                  seat image or the practice sandbox, never in the secret set).
                                  "skill" (default): the skill-contract task of the legacy framework
  legacy (skill contract)         a low task whose [modes.low] official is "skill" is generated by the legacy
                                  framework (tools/legacy/skill_gen.py: the skill API to implement, the post-match
                                  evaluation, and with [modes.low.inloop] the skill in the loop: one skill container
                                  per seat); its task.toml says legacy = true. The new path never calls it
                                  (tools/ci/check-legacy-isolation.sh)
  [options]                       the sport's TaskSpec option defaults (above); a [[tasks]] entry's options = {...}
Play mode: program play only (play = "program"). Direct (no-code) play was removed from main on 2026-10-10 and kept on
branch archive/direct-play; the verifier's no-code audit (players/nocode/nocode_audit.py) is still in tests/ for every
task (the Judge applies it only to play = "direct").
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sportlib  # noqa: E402
from legacy import skill_gen  # noqa: E402  (the skill-contract low tasks only: tools/legacy/skill_gen.py)

REPO = sportlib.REPO
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from framework.task import canon as task_canon  # noqa: E402  (framework/task/: the Task library)
from framework.task import practice as task_practice  # noqa: E402  (practice shows public content only)
from framework.task import defaults as task_defaults  # noqa: E402  (the one place for undecided items)
from framework.task import facts as task_facts  # noqa: E402
from framework.task import images as task_images  # noqa: E402
from framework.task import instruction as task_instruction  # noqa: E402
from framework.task import lock as task_lock  # noqa: E402
from framework.task import release as task_release  # noqa: E402
from framework.task import rules as task_rules  # noqa: E402
from framework.task import secretset  # noqa: E402
from framework.task import spec as task_spec  # noqa: E402
from framework.skilleval import toolkit as task_toolkit  # noqa: E402  (the seat toolkit's declared weights)
from bodies import policies as policy_catalog  # noqa: E402  (the robot library's preset policy catalog)

PINS = REPO / "tools" / "eai_standard" / "client-requirements.txt"
PY_IMAGE = ("docker.io/library/python:3.12.14-slim@sha256:"
            "f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f")
PROTOCOLS = {"realtime": "eai-standard-realtime/1.0", "turn": "eai-standard-turn/1.0"}
PER_SEAT = ("THINK_OPENAI_ROUTE", "THINK_MODEL",       # THINK_MODEL_<seat>: the seat's model lock (think_proxy)
            "THINK_CHATGPT_MODEL")                    # the ChatGPT-backend model a subscription seat is pinned to
GENERATOR = "gen-2"           # TaskSpec `generator`: bump when the form of a generated task changes (gen-2: Task files)
STALE = REPO / "tasks" / "STALE"      # committed tasks not regenerated with this generator (generate.py check reports)
# The framework's decided defaults over core/taskspec.py DEFAULTS. The lead's decision 10-21 (rule 3) reverts fw_pattern
# §7 decision 3 (ii): the review is written by the model itself (review.source = shell, the core's default too)
FRAMEWORK_OPTIONS = {"review.source": "shell"}
SEAT_USER, SEAT_UID = task_defaults.get("seat.user"), task_defaults.get("seat.uid")   # design review D5: the seat's
                                      # non-root user; Harbor runs the agent as it
CONTINUITIES = ("fresh", "persistent")
# What environment/sim/taskspec.json (= tests/taskspec.json) holds, the file the core reads at /srv: the runtime
# options file ro-taskspec/1 (core 0.3.0 reads only it), or the Task's TaskSpec v1 itself once the core reads that
# (core 0.4.0 reads both): set "eo-taskspec/1" then, and the Task has one TaskSpec.
RUNTIME_TASKSPEC = "ro-taskspec/1"
TASK_FILES = ("taskspec.json", "instruction.md", "manifest.json", "manifest.lock.json", "release.json")


# The v1 compose contract: the credential variable NAMES every Task's compose file passes to the sim container's
# metering proxies (COMPOSE_CREDENTIALS), and those passed per seat only (SEAT_ONLY_CREDENTIALS). Frozen at the union of
# players/players.toml as Season 1 and v1.0.1 ran (commit 8ee246ec: 33 rows): the compose file is part of every
# Task's release, so a list read from the rows would change all releases whenever a row leaves or brings a new name.
# A row may use only these names; a new name is a new compose contract, i.e. new Task releases (a later version).
COMPOSE_CREDENTIALS = (
    "AZURE_AI_API_KEY", "AZURE_AI_ENDPOINT", "AZURE_DEPLOYMENTS", "AZURE_SOL_API_KEY", "AZURE_SOL_DEPLOYMENTS",
    "AZURE_SOL_ENDPOINT", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN_2", "CODEX_ACCESS_TOKEN",
    "CODEX_ACCOUNT_ID", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "META_API_KEY", "MOONSHOT_API_KEY",
    "OPENROUTER_API_KEY", "SELFHOST_API_KEY", "XAI_API_KEY")
SEAT_ONLY_CREDENTIALS = frozenset({
    "CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "META_API_KEY",
    "MOONSHOT_API_KEY", "SELFHOST_API_KEY", "XAI_API_KEY"})


def credential_problems(plist: list[dict] | None = None) -> list[str]:
    """players/players.toml rows that leave the v1 compose contract: a credential name outside COMPOSE_CREDENTIALS,
    or a name whose scope differs from the contract's (seat-only names only in account_scope = "seat" rows and the
    other way round). One line per problem, saying what to do."""
    if plist is None:
        import tomllib
        plist = tomllib.loads((REPO / "players" / "players.toml").read_text()).get("player", [])
    out = []
    for p in plist:
        seat = p.get("account_scope") == "seat"
        for v in p.get("account_env", []):
            if v not in COMPOSE_CREDENTIALS:
                out.append(f"players/players.toml {p.get('id')}: account_env {v} is not a credential name of the v1 "
                           f"compose contract (tools/generate.py COMPOSE_CREDENTIALS): use one of its names, or add the "
                           f"name in a new version: it changes every Task's compose file and so every Task release")
            elif seat != (v in SEAT_ONLY_CREDENTIALS):
                out.append(f"players/players.toml {p.get('id')}: {v} is "
                           + ("passed per seat only (SEAT_ONLY_CREDENTIALS): set account_scope = \"seat\"" if not seat
                              else "passed to every seat's proxy in the v1 compose contract: drop account_scope = "
                                   "\"seat\" or use a seat-only name"))
    return out


def credentials() -> list[str]:
    """The credential variable NAMES the sim container passes to its metering proxies (the v1 compose contract,
    COMPOSE_CREDENTIALS); the values stay in the runner's environment. Refuses a players.toml row outside the
    contract (credential_problems)."""
    bad = credential_problems()
    if bad:
        raise ValueError("; ".join(bad))
    return list(COMPOSE_CREDENTIALS)


def seat_only_credentials() -> set[str]:
    """The credential NAMES passed per seat only (e.g. a ChatGPT subscription, account_scope = "seat"): the sim
    container passes them as RO_SEAT_ENV_<VAR>_<seat> from <VAR>_<seat>, never unsuffixed, so in a multi-seat task no
    other seat's metering proxy has them (the v1 compose contract, SEAT_ONLY_CREDENTIALS)."""
    return set(SEAT_ONLY_CREDENTIALS)


def agent_timeout(t) -> int:
    return int(t.get("agent_timeout_s", 7200))


COLLECT_MARGIN_S = 300          # the verifier's wait for the match end: t0 + the wall cap + this + the replay


def verifier_collect(d, t) -> tuple[str, int]:
    """The [[verifier.collect]] hook in the official world's container (TOML-escaped) and its timeout: Harbor's
    verifier runs it after every seat adapter has returned (the seats live until match end + grace,
    players/harnesses/seat_session.py)."""
    replay, video = sportlib.post_match_timeouts(d)  # the collect waits for the sim (90 x 2 s), the replay, the video
    # SIGUSR1 tells the Host that every harness session has ended (core 0.4.0: an event, the match goes on); the
    # collect then waits until the match is over and graded, bounded by t0 + the wall cap + COLLECT_MARGIN_S + the
    # replay; past the bound the platform ends the match (SIGUSR2 with /data/abort.json: a platform fault) and waits
    # for its grading.
    bound = agent_timeout(t) + COLLECT_MARGIN_S + replay
    graded = "grep -q '\\\"graded_ready\\\": true' /data/final.json 2>/dev/null"
    collect = ("for i in $(seq 1 90); do [ -f /data/server.pid ] && break; sleep 2; done; kill -USR1 $(cat "
               "/data/server.pid); t0=$(grep -o '\\\"t0\\\": {\\\"epoch\\\": [0-9]*' /data/final.json "
               f"2>/dev/null | grep -o '[0-9]*$'); end=$(( ${{t0:-$(date +%s)}} + {bound} )); while [ $(date +%s) "
               f"-lt $end ]; do {graded} && break; sleep 2; done; {graded} || {{ printf '%s' "
               "'{\\\"reason\\\": \\\"wall_cap_exceeded\\\", \\\"where\\\": \\\"verifier\\\"}' > "
               f"/data/abort.json; kill -USR2 $(cat /data/server.pid); for i in $(seq 1 {replay}); do {graded} && "
               f"break; sleep 1; done; }}; [ x$RCB_RENDER_VIDEO = x1 ] && for i in $(seq 1 {video}); do "
               "[ -f /data/video.json ] && break; sleep 1; done; cat /data/final.json | head -c 2000")
    return collect, 180 + bound + replay + video


def seat_extras(d, t) -> dict:
    """[seat] (every task) + [seat.<action level>] (that level's tasks): pip pins, files, build commands, a note, and
    the GPU training kit (train_kit, train_kit())."""
    top = d.get("seat") or {}
    lv = top.get(t.get("action_level", "high")) or {}
    files = {**(top.get("files") or {}), **(lv.get("files") or {})}
    return {"pip": list(top.get("pip", [])) + list(lv.get("pip", [])),
            "files": files,
            "run": list(top.get("run", [])) + list(lv.get("run", [])),
            "note": " ".join(x for x in (top.get("note"), lv.get("note")) if x),
            "train_kit": train_kit(d, t)}


# The GPU training kit (bodies/gpu, tools/images/train-kit, docs/gpu_training_kit.md): a sport adopts it with
# [seat.<level>] train_kit = { twins = [{ name, model, chain }], notes = ["..."] } (or train_kit = true; `read_first` is
# the old name of `notes`). The seat image then gets /opt/train (the kit image's venv, the same in both resource
# tiers) and the kit's code under /opt/robot/lib/bodies/gpu, and the instruction's chapter 5 (Resources & Practice)
# the kit's facts (kit_facts).
KIT_CODE = ("__init__.py", "_imports.py", "chain.py", "model.py", "twin.py", "rl.py", "mjlab_compat.py", "parity.py",
            "README.md")
KIT_LIB = ("__init__.py", "servo.py", "limits.py", "sources.py")   # the library files the kit imports (chain.CpuChain,
                                                                    # twin.GpuTwin implicit PD: servo.py, which imports sources.py)


def train_kit(d, t) -> dict | None:
    """The sport's train_kit declaration for this task ({"twins", "world", "notes"}), None when it has none. world:
    the sport's twin of the match world (its bullets come before the robot-only twins: the default is the match)."""
    top = d.get("seat") or {}
    lv = top.get(t.get("action_level", "high")) or {}
    k = lv.get("train_kit", top.get("train_kit"))
    if not k:
        return None
    k = {} if k is True else dict(k)
    return {"twins": list(k.get("twins") or []), "world": list(k.get("world") or []),
            "notes": list(k.get("notes") or k.get("read_first") or [])}


def kit_image() -> str:
    """The kit image's tag (bodies/gpu/__init__.py KIT_IMAGE = tools/images/train-kit/VERSION)."""
    v = (REPO / "tools" / "images" / "train-kit" / "VERSION").read_text().strip()
    return f"ghcr.io/mll-lab-nu/eai-train-kit:{v}"


def kit_base_image() -> str:
    """The base of a seat image with the kit: PY_IMAGE plus the kit's /opt/train as one layer (tools/images/train-base,
    the same VERSION as the kit), so every kit seat image shares that layer instead of copying ~8 GB per build."""
    v = (REPO / "tools" / "images" / "train-base" / "VERSION").read_text().strip()
    return f"ghcr.io/mll-lab-nu/eai-train-base:{v}"


def seat_natives(d) -> bool:
    """core 0.5.41: the sport's world image carries the core's native modules (its pin in tools/images/digests.json
    lists `natives`; tools/images/native/): the seat image then gets the client's native reply reader (_ro_fastdec,
    built against the seat's own Python in a build stage; a failed build fails the image)."""
    return bool(task_images.resolve(d["sport"]["image"]).get("natives"))


SEAT_NATIVE_STAGE = (
    "# the client's native reply reader (core/native/fastdec.c; the same objects as json.loads), built\n"
    "# against this image's Python; ro_client uses it (EO_FASTDEC=0: json)\n"
    f"FROM {PY_IMAGE} AS natives\n"
    "RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev "
    "&& rm -rf /var/lib/apt/lists/*\n"
    "COPY natives/ /tmp/eo-native-src/core/native/\n"
    "RUN mkdir -p /opt/eo-native && python3 /tmp/eo-native-src/core/native/build.py --flat /opt/eo-native "
    "--only _ro_fastdec --strict --cc gcc\n\n")
SEAT_NATIVE_COPY = (
    "COPY --from=natives /opt/eo-native/ /opt/eo-native/\n"
    "RUN cp /opt/eo-native/_ro_fastdec*.so /usr/local/lib/python3.12/site-packages/ && python3 -c "
    "\"import sys, ro_client; sys.exit(0 if ro_client.NATIVE_DECODE else 'ro_client: no native reply reader')\"\n")


def seat_base(d, t) -> str:
    """The FROM of the task's player image: the kit base when the seat has the GPU training kit, else PY_IMAGE."""
    return kit_base_image() if train_kit(d, t) is not None else PY_IMAGE


def kit_facts(d, t) -> dict | None:
    """The GPU training kit's facts for the instruction's chapter 5 (framework/task/instruction.py kit_lines), None
    when the task's seat has no kit: the kit's Python and pinned versions, the match's MuJoCo, the seat paths, the
    sport's twins, the parity test's tolerances (bodies/gpu/parity.py TOLERANCES) and the sport's own notes."""
    kit = train_kit(d, t)
    if kit is None:
        return None
    sys.path.insert(0, str(REPO))
    from bodies import gpu as KIT
    from bodies.gpu import parity as KP
    lib = "/opt/robot/lib"
    return {"python": KIT.TRAIN_PYTHON, "requirements": str(Path(KIT.TRAIN_PYTHON).parents[1] / "requirements.txt"),
            "versions": dict(KIT.VERSIONS), "match_mujoco": KIT.MATCH_MUJOCO, "lib": lib,
            "readme": f"{lib}/bodies/gpu/README.md", "num_envs": 4096,
            "twins": [dict(x) for x in kit["twins"]], "world": list(kit["world"]),
            "tolerances": {k: dict(v) for k, v in KP.TOLERANCES.items()}, "notes": list(kit["notes"])}


def robot_configuration(d) -> str:
    """task.toml's robot_configuration line for a sport declaring [body] (bodies/assembly.py), else nothing"""
    cid = sportlib.configuration_id(d)
    return f'\nrobot_configuration = "{cid}"' if cid else ""


def open_control(d, t=None) -> bool:
    """[modes.low] official = "open": the official engineer task is open robot control (the decision of
    2026-10-18; no skill contract in the match). With t: only for that task's low level."""
    lo = (d.get("modes") or {}).get("low")
    if t is not None and t.get("action_level", "high") != "low":
        return False
    return isinstance(lo, dict) and lo.get("official", "skill") == "open"


def skill_lines(d, t) -> str:
    """task.toml lines of a low task of a two-mode sport: the deliverable and how it is evaluated after the match
    (open control: only the engineer task's kind, nothing is delivered)."""
    lo = (d.get("modes") or {}).get("low")
    if t.get("action_level", "high") != "low" or not isinstance(lo, dict):
        return ""
    if open_control(d, t) and not lo.get("deliverable"):   # open control without a skill diagnostic
        return '\nengineer_task = "open"\nskill_deliverable_required = false'
    if open_control(d, t):                         # open control: the deliverable is optional, its test a diagnostic
        return (f'\nengineer_task = "open"\nskill_deliverable = "{lo["deliverable"]["path"]}"\n'
                f'skill_deliverable_required = false'
                f'\nskill_evaluation = "optional diagnostic (reported separately, not scored): python3 tools/'
                f'skill_eval.py {d["sport"]["name"]} <the trial\'s artifact app/output/skill>"')
    return skill_gen.task_lines(d, t) + "\nlegacy = true"     # the skill contract: the legacy framework


def legacy(d, t) -> bool:
    """A skill-contract low task ([modes.low] official = "skill"): generated by the legacy framework
    (tools/legacy/skill_gen.py; task.toml legacy = true)."""
    return skill_gen.legacy(d, t)


def inloop(d, t) -> dict | None:
    """The skill in the loop ([modes.low.inloop]) of a legacy task, else None (open control and the high level never
    have an on-board controller: every action goes through /act)."""
    return skill_gen.inloop(d, t) if legacy(d, t) else None


def track(d, t) -> str:
    """TaskSpec `track` (athlete | engineer): the task's own declaration ([[tasks]] track), never derived (decided
    10-21, fwspec decision 5: every Task declares its track). The one mapping between a track and the plugin's action
    level is the sport's [tracks] table (eo-world-decl `tracks`: track -> the action level that serves it; a
    single-action-layer sport is assigned by the definition, Athlete = the platform's skills, Engineer = the joint /
    actuator interface); the task's action_level must be the level its track maps to. Anything else fails the
    generation."""
    tid = t.get("id") or t.get("format")
    tr = t.get("track")
    if tr is None:
        raise ValueError(f"[[tasks]] {tid} of {d['sport']['name']}: declare its track (track = \"athlete\" or "
                         "\"engineer\"; decided 10-21: every Task declares its track)")
    if tr not in task_spec.TRACK_LAYER:
        raise ValueError(f"[[tasks]] {tid}: track must be athlete or engineer, not {tr!r}")
    level = track_level(d, tr)
    if t.get("action_level", "high") != level:
        raise ValueError(f"[[tasks]] {tid} of {d['sport']['name']}: track {tr} is served by the action level "
                         f"{level!r} ([tracks] {tr} = \"{level}\"), not {t.get('action_level', 'high')!r}")
    return tr


def track_level(d, tr: str) -> str:
    """The plugin's action level (high | low) that serves track `tr`: the sport's [tracks] table, the one mapping."""
    m = d.get("tracks")
    if not isinstance(m, dict) or not m:
        raise ValueError(f"{d['sport']['name']}: sport.toml declares no [tracks] (the plugin's action level of each "
                         "track it offers, e.g. athlete = \"high\", engineer = \"low\"; decided 10-21, fwspec "
                         "decision 5)")
    bad = {k: v for k, v in m.items() if k not in task_spec.TRACK_LAYER or
           v not in ((d.get("modes") or {}).get("action_levels") or ["high"])}
    if bad:
        raise ValueError(f"{d['sport']['name']}: [tracks] {bad}: a track (athlete | engineer) -> one of the sport's "
                         f"action levels {(d.get('modes') or {}).get('action_levels') or ['high']}")
    if len(set(m.values())) != len(m):
        raise ValueError(f"{d['sport']['name']}: [tracks] {m}: one action level serves one track")
    if tr not in m:
        raise ValueError(f"{d['sport']['name']} offers no {tr} track ([tracks] {m})")
    return m[tr]


def robot_name(d) -> str:
    """the robot named in task.toml / README: the shared body ([body] name), the arm ([arm] body) or the legs ([legs]
    body), else none"""
    return (d.get("body") or {}).get("name") or (d.get("arm") or {}).get("body") or (d.get("legs") or {}).get("body") \
        or ((d.get("models") or {}).get("bodies") or ["none"])[0]


def task_id(d, t) -> str:
    """The task directory name: <sport>-<format>-<track>[-persistent]-standard, the parts of the task key (TaskSpec
    task_key) with the sport's and the format's names as written (the key spells `_` as `-`), and the task protocol's
    mode suffix (-standard). A [[tasks]] entry names no directory of its own."""
    if t.get("id"):
        raise ValueError(f"{d['sport']['name']}: [[tasks]] id = {t['id']!r}: the task directory is derived "
                         f"(<sport>-<format>-<track>[-persistent]-standard); remove the id")
    return task_spec.task_dir(d["sport"]["name"], t["format"], track(d, t), continuity(t))


def task_decl(d, t) -> dict:
    """The sport's declaration as one [[tasks]] entry sees it: the entry's own `timing` table over [timing] (e.g. one
    track's longer preparation) and its own `observation` table over [observation] (e.g. one track's every-step camera
    at x1: camera_model, latency_steps, render_workers ...); the declaration itself when the entry has neither."""
    if not t.get("timing") and not t.get("observation") and not t.get("_seats"):
        return d
    out = dict(d)
    if t.get("_seats"):                            # SEATVAR 11-11: --variant seat=B (a one-seat format's seat renamed)
        f = d["formats"][t["format"]]
        out["formats"] = {**d["formats"], t["format"]: {**f, "seats": list(t["_seats"])}}
    if t.get("timing"):
        out["timing"] = {**(d.get("timing") or {}), **t["timing"]}
    if t.get("observation"):
        out["observation"] = {**(d.get("observation") or {}), **t["observation"]}
    return out


def tasks_of(sport: str) -> list[tuple[str, dict]]:
    d = sportlib.decl(sport)
    return [(task_id(d, t), t) for t in d.get("tasks", [])]


PUBLISHED_TRACKS = ("engineer",)      # the ranked track: its Tasks are committed under tasks/


def out_root(sport: str, t: dict | None = None) -> Path:
    """Where a Task is written: tasks/ for a published sport's Engineer Task (t = its [[tasks]] entry; without t,
    where the sport's published Tasks go), build/tasks/ (gitignored, written on demand) for the Athlete track and for
    every task of an unpublished sport."""
    d = sportlib.decl(sport)
    pub = d["sport"].get("publish") and (t is None or track(d, t) in PUBLISHED_TRACKS)
    return REPO / ("tasks" if pub else "build/tasks")


# ------------------------------------------------------------------------------------------------ text
def shortcuts_of(d, t) -> dict:
    """The `game` shortcuts of the task's action level: sport.toml [actions.cli.<level>] {action: [fields]}."""
    return d.get("actions", {}).get("cli", {}).get(t.get("action_level", "high"), {})


def solo_seat(d, fmt) -> bool:
    """One seat in the format (alone or against a scripted opponent): decided by the seats, not by the format's name,
    so a single-player format may keep a legacy task name such as `match`."""
    return len(d["formats"][fmt]["seats"]) == 1


def one_side(d, fmt) -> bool:
    """Every seat on one side (alone, against a scripted opponent, or several seats of one team against it)."""
    f = d["formats"][fmt]
    return len(set((f.get("sides") or {s: s for s in f["seats"]}).values())) == 1


def many_sides(d, fmt) -> bool:
    """More than two sides (a race: one car or drone per seat, every seat its own side): a side that
    misses a deadline is retired (a DNF, Match.retire) and the others play on, so the prompt says so."""
    f = d["formats"][fmt]
    return len(set((f.get("sides") or {s: s for s in f["seats"]}).values())) > 2


def modes_section(d, t) -> str:
    """The two modes (sport.toml [modes.high] / [modes.low]); "" for a sport that does not declare them."""
    md = d.get("modes") or {}
    hi, lo, level = md.get("high"), md.get("low"), t.get("action_level", "high")
    if level == "high" and isinstance(hi, dict):
        names = ", ".join(f"`{s}`" for s in hi["skills"])
        return (f"\n\nYour actions are the sport's skill API ({names}): the platform executes each one; `game spec` "
                "(`skill_contract`) says exactly what it delivers.")
    if level != "low" or not isinstance(lo, dict):
        return ""
    if open_control(d, t) and not lo.get("deliverable"):
        return open_section(d, lo, None)
    dl = lo["deliverable"]
    fn = "`, `".join(dl.get("functions") or [Path(dl["path"]).stem])
    tl = ", ".join(f"{k} {v} s" for k, v in dl.get("time_limits_s", {}).items())
    opt = "; optional: " + "; ".join(f"`{x}`" for x in dl["optional"]) if dl.get("optional") else ""
    if open_control(d, t):
        return open_section(d, lo, fn)
    return skill_gen.section(d, t, fn, tl, opt)    # the skill contract (legacy)


def open_section(d, lo, fn) -> str:
    """The low task's engineering section under open robot control ([modes.low] official = "open"): the program drives
    the robot through /act (no on-board controller); the skill file is only an optional diagnostic."""
    given = ", ".join(f"`{s}`" for s in (lo.get("forbidden") or lo.get("implements") or []))
    high = " and the Athlete track's controller" if isinstance((d.get("modes") or {}).get("high"), dict) else ""
    extra = f"\n- {lo['open_note']}" if lo.get("open_note") else ""
    out = f"""

## Your engineering task (Engineer track): open robot control
On the Engineer track you are the robotics engineer: the platform gives you no skill ({given}{high} are not
available) and does not prescribe how you split the task into skills. **Your program drives the robot itself** through
the joint-level actions (`game spec`; the robot's real limits apply), at any time during the match: seeing, deciding
and controlling are all yours.

- Toolkit: `{lo['toolkit_path']}` lists everything you are given ({', '.join(lo['tools'])}); every tool but the
  interface is optional, and how you use them is up to you.
- The match result is your score; nothing has to be delivered. Keep your programs in `/app/output/`.{extra}"""
    if not lo.get("deliverable"):                  # open control without a skill diagnostic
        return out
    dl, cs = lo["deliverable"], lo["cases"]
    sdir, mod = str(Path(dl["path"]).parent), Path(dl["path"]).name
    out += f"""

### Optional diagnostic (not scored)
If your final `{sdir}/` holds `{mod}` with `{fn}` (`{dl['signature']}`), the platform also evaluates it after the
match in a separate isolated container on hidden requests of the contract (`skill_contract` in `game spec`; practice
requests: `{cs['practice_path']}`). The result is reported separately and does not change your score."""
    return out


def hidden_note(d) -> str:
    hs = (d.get("official") or {}).get("hidden_seeds")
    if not hs:
        return ""
    counts = ", ".join(f"{c}: {n}" for c, n in hs["counts"].items())
    return (f"Official matches use the sport's hidden seed set (seeds per format x level: {counts}; sha256 "
            f"`{hs['sha256']}`; `sports/" + d["sport"]["name"] + "/seed_commitments.json`): the runner gives the sim "
            "service one seed of the match's cell and its salt (`RCB_SEED_SALT`), the players never see them, no "
            "record shows them (seed -1), and the verifier counts a match as official only when its commitment is in "
            "the registered cell (`hidden_seed`, `hidden_seed_index`).\n")


def score_note(d) -> str:
    sc = d.get("score")
    if not sc:
        return ""
    return (f"Continuous score `{sc['name']}` (larger is better; `<seat>_continuous_score`, and `continuous_score` "
            f"for a single-side format): {sc['text']}; a side that forfeits gets {sc['forfeit']}.\n")


def inloop_note(d, t) -> str:
    """The README's note on the low task's form: open robot control, or the legacy skill contract."""
    if open_control(d, t) and not d["modes"]["low"].get("deliverable"):
        return ("\n\nOpen robot control (`[modes.low] official = \"open\"`): the player's program drives the robot "
                "through the joint-level actions at any time (every action through `/act`, no on-board controller); "
                "nothing is delivered and there is no post-match skill test.")
    if open_control(d, t):
        return ("\n\nOpen robot control (`[modes.low] official = \"open\"`): the player's program drives the robot "
                "through the joint-level actions at any time (every action through `/act`, no on-board controller); `"
                + d['modes']['low']['deliverable']['path'] + "` is optional; the post-match skill test is an optional "
                "diagnostic, not scored.")
    return skill_gen.readme_note(d, t) if legacy(d, t) else ""


def readme_machine(d, t) -> str:
    """The README's compute section: the official machine's parts and the task's declared minimum stable
    world for outside users (informational)."""
    m = machine(d, t)
    if m.get("status") == "not_set":
        return f"## Compute\nMachine: {m['note']}.\n"
    w, mw = m["world"], m["min_world"]
    gpu = f"; seat GPU: {resource(d, t)['gpus']} x `{task_defaults.get('seat.gpu.class')}`" if resource(d, t)["gpus"] else ""
    low = (f"{mw['vcpu']} vCPU" + (f" with render workers {mw['render']['workers']}, render procs "
                                   f"{mw['render']['procs']}, render threads {mw['render']['threads']}"
                                   if mw["render"] else "") + " (the minimum stable world measurement)"
           if mw["vcpu"] else "not measured yet")
    return (f"## Compute\nOfficial machine (vCPU = one hardware thread): {machine_line(m).split(';')[0]}{gpu}. The world "
            f"container is the platform's one cap ({w['vcpu']} vCPU: physics + referee {w['physics_referee']}, "
            f"rendering {w['render']}, plan workers {w['plan']}).\nMinimum stable world (informational, for running "
            f"outside the official setting): {low}. Minimum stable seat (informational): {m['min_seat']['vcpu']} vCPU."
            f"\n")


def readme(d, t, tid) -> str:
    rb = d.get("rulebook", {})
    devs = "\n".join(f"| {x['id']} | {x['rule']} | {x['text']} |" for x in d.get("deviations", [])) or "| - | - | - |"
    fmt = d["formats"][t["format"]]
    return f"""# {tid}

| | |
|---|---|
| Benchmark | Embodied Olympics (v0.2 framework, `sports/{d['sport']['name']}/`) |
| Mode | standard (`{PROTOCOLS[d['sport']['protocol']]}`) |
| Twin | — (standard only) |
| Simulator / robot | `{d['sport']['physics']}` / `{robot_name(d)}` |
| Family / instance | `{d['sport']['name']}_{t['format']}` |
| Oracle | `full` — solution/: the sport's reference player (camera images and /spec only) |
| Agent time budget | {agent_timeout(t)} s; tokens: protocol default (PROTOCOL §5) |
| Base image | `{d['sport']['image']}` |
| Rules | [{rb.get('name', '-')}]({rb.get('url', '')}) version {rb.get('version', '-')} |

## Task
{d['sport']['summary'][0].upper() + d['sport']['summary'][1:]}; format `{t['format']}` (seats {', '.join(fmt['seats'])}),
action level `{t.get('action_level', 'high')}`, {t.get('play', 'program')} play. Generated by `tools/generate.py` from
`sports/{d['sport']['name']}/sport.toml`; do not edit by hand.{inloop_note(d, t)}

Deviations from the rulebook:

| id | rule | deviation |
|---|---|---|
{devs}

{readme_machine(d, t)}
## Difficulty
Set at run time: the seed (`RO_SEED`; it draws the match's random conditions){' and the first player (`FIRST_PLAYER`; play both orders)' if not solo_seat(d, t['format']) else ''}.
{hidden_note(d)}{score_note(d)}
## Reference solution
`solution/solve.sh` runs the sport's reference player (`solution/{d.get('players', {}).get('module', 'builtin_players')}.py`) through the core's client
(`solution/ro_client.py`): camera images and `/spec` only.

## Verification
The `sim` service (the v0.2 core, `environment/sim/core/`) records the match (`episode.jsonl`) and a fresh process
replays it (state hash); the verifier (`tests/grade.py`: the Judge, `tests/eo_judge/` = `framework/judge`, no network)
writes the verdict (`verdict.json`, eo-verdict/1) and, projected from it, the reward fields (`success`, `valid_trial`,
`deterministic`, `<seat>_won`, ...) with the sport's fields (`tests/sport_grade.py`).
"""


# ------------------------------------------------------------------------------------------------ files
def official(d) -> dict:
    """The task's official configurations (contract.json): sport.toml [official]; a registered hidden seed set
    ([official.hidden_seeds] sha256 + count) gets its public commitments (sports/<sport>/seed_commitments.json), which
    must hash to the registered sha256 (core/seeds.py): sha256, counts and commitments per cell (format x level)."""
    off = json.loads(json.dumps(d.get("official", {"seeds": [1, 2, 3], "first_any": True})))
    hs = off.get("hidden_seeds")
    if hs:
        sys.path.insert(0, str(REPO))
        from core import seeds
        name = d["sport"]["name"]
        pub = json.loads((sportlib.SPORTS / name / seeds.COMMITMENTS).read_text())
        hs = {"sha256": hs["sha256"], "counts": dict(hs["counts"]), "cells": pub.get("cells")}
        seeds.registered(name, hs)              # ValueError: the public commitments are not the registered set
        off["hidden_seeds"] = hs
    return off


def sim_env(d, t) -> dict:
    """The sim service's environment of a task (compose values; ${VAR:-default} = chosen at run time). The TaskSpec
    options it carries (core/taskspec.py reads them back as runtime overrides, recorded when they differ from
    taskspec.json): RO_SLOWDOWN (timing.slowdown; RCB_SLOWDOWN at run time), RO_READY_FROM_SHELL (review.source: 1 =
    shell, 0 = seat), RO_T0 (timing.t0; the tools that start no Harbor trial set service_start)."""
    seats, sides = d["formats"][t["format"]]["seats"], d["formats"][t["format"]].get("sides")
    opts = task_options(d, t)
    single = len(seats) == 1
    hosts = f"{seats[0]}=player" if single else ",".join(f"{s}=seat_{s.lower()}" for s in seats)
    seed = "${RCB_SEED:-1}" if single else "${DUEL_SEED:-1}"
    replay, video = sportlib.post_match_timeouts(d)
    env = {"RCB_DATA": "/data", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "RO_PLUGIN": "/srv/sport/plugin.py", "RO_SPORT": d["sport"]["name"],
           "RO_FORMAT": t["format"], "RO_SEATS": ",".join(seats), "RO_SEED": seed,
           "RO_SEED_SALT": "${RCB_SEED_SALT:-}",          # a hidden official seed's salt (core/seeds.py; sim only)
           "RO_SEED_INDEX": "${RCB_SEED_INDEX:-}",        # and its index in the match's cell (information)
           **({"RO_SIDES": ",".join(f"{s}={x}" for s, x in sides.items())} if sides else {}),
           **({"RO_TEAM_CHANNEL": "${RO_TEAM_CHANNEL:-on}"} if d.get("team_channel") else {}),
           **({"RO_TEAM_SPACE": TEAM_SPACE_ROOT, "RO_TEAM_SPACE_UID": str(SEAT_UID)} if team_space(d, t) else {}),
           "RO_FIRST": "${FIRST_PLAYER:-A}", "RO_LEVEL": "${RCB_LEVEL:-}",
           **({"RO_SLOWDOWN": "${RCB_SLOWDOWN:-" + str(jsonable(opts["timing.slowdown"])) + "}"}
              if d["sport"]["protocol"] == "realtime" else {}),
           "RO_RENDERER": "${RO_RENDERER:-" + d.get("observation", {}).get("renderer", "mujoco") + "}",
           "RCB_ACTION_LEVEL": t.get("action_level", "high"), "RCB_PLAY": t.get("play", "program"),
           "RCB_ACT_RULE": "program" if t.get("play", "program") == "program" else "per_response",
           "CLOCK_S": str(d.get("timing", {}).get("clock_s", 3600)),
           "START_TIMEOUT_S": str(d.get("timing", {}).get("start_timeout_s", 1800)),
           "READY_TIMEOUT_S": str(d.get("timing", {}).get("ready_timeout_s", 300)), "THINK_RETRY_WAITS_S": "",
           "AZURE_POOL_WAITS_S": "${AZURE_POOL_WAITS_S:-}",   # think_proxy: wait + retry when every Azure deployment fails
           "EO_SELFHOST_ROUTES": "${EO_SELFHOST_ROUTES:-}",   # think_proxy: the operator's self-hosted model routes
           #                                   (ROUTE=URL,...; the backends pass it from the run host: base.host_env)
           "SEAT_HOSTS": hosts, "RCB_RENDER_VIDEO": "${RCB_RENDER_VIDEO:-1}", "RCB_BROADCAST": "${RCB_BROADCAST:-1}",
           "RO_SEAT_CODES": "${RO_SEAT_CODES:-}",          # the fixture's anonymous codes (the Runner; core/taskspec.py)
           "RO_CONTINUITY": "${RO_CONTINUITY:-}",          # persistent: position, line length, carry, quota (Runner)
           # core 0.5.2: the fixture allows a draw (the Runner; only for a sport with a draw point)
           **({"RO_DRAWS": "${RO_DRAWS:-}"} if (d.get("tiebreaks") or {}).get("draw_after") else {}),
           "RO_REPLAY_TIMEOUT_S": str(replay), "RCB_VIDEO_TIMEOUT_S": "${RCB_VIDEO_TIMEOUT_S:-" + str(video) + "}",
           "RO_VIDEO_RENDERER": "${RO_VIDEO_RENDERER:-}",
           # core 0.5.24: the video's frame rate, size and render processes (a persistent Run's: the Runner,
           # framework/run/series_feed.video_env)
           "RO_VIDEO_FPS": "${RO_VIDEO_FPS:-}", "RO_VIDEO_SIZE": "${RO_VIDEO_SIZE:-}",
           "RO_VIDEO_PROCS": "${RO_VIDEO_PROCS:-1}",
           # core 0.5.25: a persistent series' video is complete (every frame, checked, retried) and the post-match
           # window waits for it (the Runner sets both; series_feed.video_env)
           "RO_VIDEO_COMPLETE": "${RO_VIDEO_COMPLETE:-}", "RO_VIDEO_ATTEMPTS": "${RO_VIDEO_ATTEMPTS:-}",
           "RO_READY_FROM_SHELL": "1" if opts["review.source"] == "shell" else "0",   # review.source (core/sources.py)
           "RO_T0": "${RO_T0:-" + opts["timing.t0"] + "}",   # the start barrier (core/phases.py; tools: service_start)
           **({"LP_NUM_THREADS": str(int(d["observation"]["render_threads"]))}     # llvmpipe threads per render
              if d.get("observation", {}).get("render_threads") else {}),         # process (osmesa)
           **({"RO_CAMERA_PROCS": str(int(d["observation"]["render_procs"]))}      # render processes per seat's
              if int(d.get("observation", {}).get("render_procs") or 1) > 1 else {}),   # camera worker (TilePool)
           **({"RO_CAMERA_WORKERS": str(render_workers(d, t))}                     # the every-step camera: frames
              if render_workers(d, t) > 1 else {}),                                  # drawn at once (core/stream.py)
           **({"RO_PNG_LEVEL": str(int(d["observation"]["png_level"]))}            # zlib level of the images
              if d.get("observation", {}).get("png_level") is not None else {}),
           **({"RO_PLATFORM_CPUS": platform_cpuset(d, t)}                         # core 0.5.6: the platform
              if platform_seat_cpus(d, t) else {}),                                  # seat's own L3 domain
           **({"RO_PLAN_WORKERS": str(plan_layout(d, t)[0]), "RO_PLAN_CPUS": str(plan_layout(d, t)[1])}
              if plan_layout(d, t)[0] else {}),                                      # core 0.5.6: plan workers'
           **({"RO_WORLD_CPU": "first"}                                             # core 0.5.10: the world thread
              if d.get("observation", {}).get("world_cpu") else {})}                 # on its own CPU

    env.update(timing_env(d, t))                   # D2 two-phase timing ({} = unchanged)
    if inloop(d, t) is not None:                   # the skill in the loop: each seat's skill container's socket
        env.update(skill_gen.sim_env(seats))
    creds = credentials()
    for s in seats:
        env[f"PLAYER_MODE_{s}"] = f"${{PLAYER_MODE_{s}:-${{RCB_PLAYER_MODE:-model}}}}"
        env[f"RO_SEAT_SELECT_{s}"] = f"${{RO_SEAT_SELECT_{s}:-}}"      # "VAR=SOURCE,..." (e.g. a second account)
        for k in PER_SEAT + tuple(creds):          # any of them may be set per seat as <VAR>_<SEAT>
            env[f"RO_SEAT_ENV_{k}_{s}"] = f"${{{k}_{s}:-}}"
    seat_only = seat_only_credentials()
    for k in creds:
        if k not in seat_only:                     # seat-scoped credentials: only the per-seat copies above
            env[k] = f"${{{k}:-}}"
    env["THINK_OPENAI_ROUTE"] = "${THINK_OPENAI_ROUTE:-openrouter}"
    return env


# ---------------------------------------------------------------------------------------------- TaskSpec (fw-v1)
# The task's options and its TaskSpec (core/taskspec.py). The options' names,
# choices and defaults are core/taskspec.py's (DEFAULTS, CHOICES, check_option: one source with the core, which reads
# the file back); the generator layers the declarations over them and writes environment/sim/taskspec.json.
OPTION_NAMES = {"practice_package": "practice.package", "devworld_access": "practice.access",
                "practice_access": "practice.access", "slowdown": "timing.slowdown", "t0": "timing.t0",
                "match_cap": "timing.match_cap", "review_source": "review.source", "final_program": "final_program",
                "act_limits": "act.limits", "api_outage_rule": "api.outage_rule"}      # TOML names -> option keys
VARIANT_TAGS = {"practice.package": "package", "practice.access": "access", "timing.slowdown": "slowdown",
                "timing.t0": "t0", "timing.match_cap": "cap", "review.source": "review", "final_program": "final",
                "act.limits": "limits", "api.outage_rule": "outage"}                  # a variant id's part per key


def core_taskspec():
    """core/taskspec.py (standard library only), the core's reader of the TaskSpec."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from core import taskspec
    return taskspec


def core_platform_seat():
    """core/platform_seat.py (standard library only): the platform seat's declaration and budget (core 0.5.6)."""
    core_taskspec()
    from core import platform_seat
    return platform_seat


def request_max_kib(d) -> int:
    """core 0.5.20 (REQLIMIT): the sport's request body limit in KiB (sport.toml [limits]
    request_max_kib, core/spec.py: 64 undeclared, at most 1024, with `measured`); ValueError naming the sport for a
    declaration the core would refuse, so no task of it is generated."""
    core_taskspec()
    from core import spec as core_spec
    try:
        return core_spec.request_max_kib(d)
    except ValueError as e:
        raise ValueError(f"{(d.get('sport') or {}).get('name')}: {e}") from None


def core_version() -> str:
    """The core's VERSION (core/__init__.py), read without importing the package."""
    m = re.search(r'^VERSION = "([^"]+)"', (REPO / "core" / "__init__.py").read_text(), re.M)
    return m.group(1) if m else "?"


def option_layer(raw, where: str) -> dict:
    """One layer of options (sport.toml [options], a task entry's options = {...}, the --variant values) as option
    keys -> checked values: a TOML name (OPTION_NAMES), a quoted dotted key, or nested tables (practice = {package =
    ...}); act.limits keeps its table. ValueError on an unknown key or a value outside the option's choices."""
    ts = core_taskspec()
    out = {}

    def walk(x: dict, pre: str):
        for k, v in x.items():
            key = OPTION_NAMES.get(f"{pre}.{k}" if pre else k, f"{pre}.{k}" if pre else k)
            if isinstance(v, dict) and key not in ts.DEFAULTS:
                walk(v, key)
                continue
            if key not in ts.DEFAULTS:
                raise ValueError(f"{where}: unknown option {key!r} (options: {', '.join(ts.DEFAULTS)}; TOML names: "
                                 f"{', '.join(OPTION_NAMES)})")
            try:
                out[key] = ts.check_option(key, v)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
    walk(raw or {}, "")
    return out


def practice_world(d, t) -> bool:
    """Whether the task has a practice service (sport.toml [devworld], optionally restricted by formats / levels)."""
    dw = d.get("devworld")
    return isinstance(dw, dict) and not ((dw.get("formats") and t.get("format") not in dw["formats"]) or
                                         (dw.get("levels") and t.get("action_level", "high") not in dw["levels"]))


def task_options(d, t) -> dict:
    """The task's TaskSpec options: --variant (t["_variant"]) > the task entry's options = {...} (and its legacy keys
    devworld_access, practice_package, slowdown) > sport.toml [options] > the sport's legacy [devworld] access /
    package and [timing] slowdown > core/taskspec.py DEFAULTS. An option that does not apply keeps its default:
    practice.* without a practice world, timing.slowdown (None) in a turn-based sport; a --variant of such an
    option is an error. A realtime task without a declared slowdown runs at 20."""
    ts = core_taskspec()
    dw = d.get("devworld") if isinstance(d.get("devworld"), dict) else {}
    legacy_sport = {k: v for k, v in (("practice.access", dw.get("access")), ("practice.package", dw.get("package")),
                                      ("timing.slowdown", (d.get("timing") or {}).get("slowdown"))) if v is not None}
    legacy_task = {k: v for k, v in (("practice.access", t.get("devworld_access")),
                                     ("practice.package", t.get("practice_package")),
                                     ("timing.slowdown", t.get("slowdown"))) if v is not None}
    var = option_layer(t.get("_variant"), "--variant")
    opts = {**ts.DEFAULTS, **FRAMEWORK_OPTIONS}    # gen-2: the framework's decided defaults over the core's
    for raw, where in ((legacy_sport, "sport.toml [devworld] / [timing]"), (d.get("options"), "sport.toml [options]"),
                       (legacy_task, "[[tasks]] entry"), (t.get("options"), "[[tasks]] entry options")):
        opts.update(option_layer(raw, where))
    opts.update(var)
    if d["sport"]["protocol"] != "realtime":
        if var.get("timing.slowdown") is not None:
            raise ValueError("--variant timing.slowdown: a turn-based task has no slowdown")
        opts["timing.slowdown"] = None
    elif opts["timing.slowdown"] is None:
        opts["timing.slowdown"] = 20.0
    if not practice_world(d, t):
        bad = sorted(k for k in var if k.startswith("practice."))
        if bad:
            raise ValueError(f"--variant {', '.join(bad)}: the task has no practice world (sport.toml [devworld])")
        opts["practice.package"], opts["practice.access"] = ts.DEFAULTS["practice.package"], ts.DEFAULTS["practice.access"]
    return opts


def jsonable(v):
    """An option value as the TaskSpec writes it: integral numbers as integers (10, not 10.0)."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    return v


VARIANT_SEP = "__"                                   # TID__arm (Harbor-legal; never in a base task id)


def variant_id(tid: str, variant: dict) -> str:
    """TID__<tag>-<value>[__...]: the experiment arm's task id, its parts in the order of the option keys. The separator
    is "__" (it was a tilde): Harbor's task name (task.toml name, "org/name") allows only letters,
    digits, "-", "_" and ".", and refused every tilde variant, so no experiment arm could run."""
    parts = []
    for k in sorted(variant):
        v = jsonable(variant[k])
        val = (f"{v['rate_per_s']}-{v['open_requests']}" if isinstance(v, dict) else f"{v:g}" if isinstance(v, float)
               else str(v))
        parts.append(f"{VARIANT_TAGS[k]}-{val}")
    return tid + "".join(VARIANT_SEP + x for x in parts)


def blas_threads_line(d, t) -> str:
    """The player image's numerical thread defaults: the seat's CPUs (TaskSpec `resource`). Without them numpy's
    OpenBLAS starts one thread per HOST CPU (32 on the 4090s) inside a container held to 2 CPUs by a CFS quota (no
    cpuset, so the affinity it reads is the whole host); its spinning threads then starve each other and a 1.5 s solve
    takes hours (the full-size F1 reference player never reached `start` in 30 min; 1.5 s with the cap).
    A program may set its own values; the simulator already runs with 1 (sim_env)."""
    n = resource(d, t)["cpus"]
    return f"ENV OMP_NUM_THREADS={n} OPENBLAS_NUM_THREADS={n} MKL_NUM_THREADS={n}\n"


def resource(d, t) -> dict:
    """TaskSpec `resource`: the seat's vCPUs (seat_cpus: the track's budget) and the seat's pool's memory
    and GPUs (pool_decl: the track's framework seat over sport.toml [pool]), else the player container's own memory
    limit and no GPU."""
    p = pool_decl(d, t)
    if p is None:
        return {"cpus": seat_cpus(d, t), "memory": "4g", "gpus": 0}
    if int(p["gpus"]) and untuned_team(d, t):      # an untuned per-robot team format gets no GPU yet
        raise ValueError(f"{t.get('id')}: a per-robot Engineer team format has no GPU yet (machine not set)")
    return {"cpus": seat_cpus(d, t), "memory": str(p["memory"]), "gpus": int(p["gpus"])}


def seat_cpus(d, t) -> int:
    """The seat's vCPUs (one vCPU = one hardware thread): the track's seat budget, the same for every sport (
    framework/task/defaults.toml [seat.cpus]: 16 on both tracks). All of the seat's containers share them (one
    cpuset); a platform seat that its sport has not measured gets the same budget (core/platform_seat.py TRACK_CPUS,
    which must agree; a measured one: platform_seat_cpus)."""
    tr = track(d, t)
    n = int(task_defaults.get(f"seat.cpus.{tr}"))
    core_n = core_platform_seat().TRACK_CPUS.get(tr)
    if core_n != n:
        raise ValueError(f"the {tr} seat budget: framework/task/defaults.toml [seat.cpus] {tr} = {n} but "
                         f"core/platform_seat.py TRACK_CPUS gives {core_n}: one budget per track")
    fs = format_size(d, t)
    return fs["seat_vcpu"] if fs else n


FORMAT_SIZE_KEYS = ("seat_vcpu", "world_vcpu", "decided", "seat_memory")   # seat_memory: optional (11-05, 28g)
SEAT_MEMORY_MIN_GIB = 16


def format_size(d, t) -> dict | None:
    """A format's own seat and world size (the six-car race, 8-vCPU seats and a 16-vCPU world on one
    96-vCPU machine): sport.toml [machine.format_size.<format>] {seat_vcpu, world_vcpu, decided, seat_memory?}; None
    when the format declares none (every other task: the track's seat budget, [seat.cpus], and core/machine.py
    WORLD_VCPU, unchanged). Its seat is whole cores from the track's minimum stable seat ([seat.min_cpus]) up to the
    track's budget, its world whole cores from WORLD_VCPU up to one L3 domain for a format of more than [machine.multi]
    seats_over player seats (its own 96-vCPU machine), up to the official machine less the system's vCPUs for a duel
    or a single-seat format (X1 11-05, amfootball: 12-vCPU seats and a 20-vCPU world on the 48-vCPU machine; machine()
    checks that the whole match fits), and `decided` records who decided it. seat_memory (optional; 11-05: the six-car
    race's 28 GiB seats, 6 x 28 + the world's 8 = 176 GiB of the c4d-highcpu-96's 180): the seat pool's memory in whole
    GiB ("28g"), from SEAT_MEMORY_MIN_GIB up to the track's framework seat ([seat.memory]); it replaces that seat memory
    for the format's tasks (seat_floor)."""
    fs = ((d.get("machine") or {}).get("format_size") or {}).get(t["format"])
    if fs is None:
        return None
    cm, tr = core_machine(), track(d, t)
    lo, hi = int(task_defaults.get(f"seat.min_cpus.{tr}")), int(task_defaults.get(f"seat.cpus.{tr}"))
    multi = len(d["formats"][t["format"]]["seats"]) > int(task_defaults.get("machine.multi")["seats_over"])
    w_lo = int(cm.WORLD_VCPU)
    if len(d["formats"][t["format"]]["seats"]) == 1:   # SOLOCARD 11-06: a single-seat format may run its
        mw = min_world(d, t)["vcpu"]                    # world below the cap, never below its measured minimum stable
        if mw:                                          # world (sport.toml [machine] min_world_vcpu), so that it fits
            w_lo = mw + mw % 2                          # one MIG half's slot (half_slot_vcpu)
    w_hi = int(cm.VCPU_PER_L3_DOMAIN) if multi else int(cm.MACHINE_VCPU) - int(cm.SYSTEM_VCPU)
    s, w, why = fs.get("seat_vcpu"), fs.get("world_vcpu"), fs.get("decided")

    def cores(v, a, b) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and a <= v <= b and v % 2 == 0

    def gib(v, top) -> bool:                   # whole GiB from SEAT_MEMORY_MIN_GIB up to the track's seat memory
        try:
            m = pool_mib(v)
        except (ValueError, TypeError, IndexError):
            return False
        return isinstance(v, str) and m % 1024 == 0 and SEAT_MEMORY_MIN_GIB * 1024 <= m <= top

    mem, floor = fs.get("seat_memory"), track_seat(d, t)
    top = pool_mib(floor["memory"]) if floor else pool_mib("32g")
    if set(fs) - set(FORMAT_SIZE_KEYS) or not cores(s, lo, hi) or not cores(w, w_lo, w_hi) \
            or not (isinstance(why, str) and why.strip()) or (mem is not None and not gib(mem, top)):
        raise ValueError(f"{d['sport']['name']}: [machine.format_size.{t['format']}] {fs!r}: keys "
                         f"{', '.join(FORMAT_SIZE_KEYS)}; seat_vcpu even, {lo} to {hi}; world_vcpu even, {w_lo} to "
                         f"{w_hi}; decided: who decided it; seat_memory (optional): whole GiB as \"<n>g\", "
                         f"{SEAT_MEMORY_MIN_GIB} to {top // 1024}")
    return {"seat_vcpu": s, "world_vcpu": w, "decided": why.strip(), **({"seat_memory": mem} if mem else {})}


def world_vcpu(d, t=None) -> int:
    """The world container's vCPUs: core/machine.py WORLD_VCPU, or the format's own (format_size)."""
    fs = format_size(d, t) if t is not None else None
    return fs["world_vcpu"] if fs else int(core_machine().WORLD_VCPU)


def seed_cell(d, t) -> str:
    """The hidden seed cell an official match of the task draws from: "<format>/L<level>" for a format with one level,
    or with several levels and a declared official one (sport.toml [formats.<format>] official_level: the level the
    official board plays; its sub-cell's references carry the level to the Run), else the format's whole cell."""
    fmt = d["formats"][t["format"]]
    levels = [int(x) for x in (fmt.get("levels") or [])]
    lv = fmt.get("official_level")
    if lv is not None:
        if isinstance(lv, bool) or not isinstance(lv, int) or lv not in levels:
            raise ValueError(f"{d['sport']['name']}: [formats.{t['format']}] official_level = {lv!r}: one of its "
                             f"levels {levels}")
        return f"{t['format']}/L{lv}"
    return f"{t['format']}/L{levels[0]}" if len(levels) == 1 else t["format"]


def taskspec(d, t, tid) -> dict:
    """The task's runtime options file for the core (schema ro-taskspec/1, environment/sim/taskspec.json; the Task's
    own TaskSpec v1 is taskspec.json at the task's root, task_files). `timing` holds what the sim service runs with (sim_env): prepare_s
    (PREPARE_TIMEOUT_S, else the start window START_TIMEOUT_S), review_s (READY_TIMEOUT_S, realtime), match_s
    (MATCH_TIMEOUT_S, None = no limit), clock_s (CLOCK_S, turn-based). `level` / `seed_cell`: the format's one level,
    else None / the format (the level is chosen per match, RCB_LEVEL; the MatchRun records it)."""
    fmt = d["formats"][t["format"]]
    proto = d["sport"]["protocol"]
    tm = d.get("timing", {})
    te = timing_env(d, t)
    opts = task_options(d, t)
    dw = devworld(d, t)
    levels = list(fmt.get("levels") or [])
    var = option_layer(t.get("_variant"), "--variant")

    def sec(v):
        return None if v is None else jsonable(float(v))
    # core 0.5.29: the review windows by unit end reason (sport.toml [timing.review_windows], e.g. a
    # 600 s half time), the same values as the Task's TaskSpec review.windows_s; without them the world held every
    # review to review_s
    windows = task_spec.review_windows(d) if proto == "realtime" else {}
    return {"schema": core_taskspec().SCHEMA, "id": tid, "variant_of": t.get("_variant_of"),
            "arm": {k: jsonable(opts[k]) for k in sorted(var)},
            "sport": d["sport"]["name"], "revision": d["sport"]["revision"], "core": core_version(),
            "generator": GENERATOR, "track": track(d, t), "format": t["format"], "seats": list(fmt["seats"]),
            "sides": dict(fmt["sides"]) if fmt.get("sides") else None, "level": levels[0] if len(levels) == 1 else None,
            "protocol": PROTOCOLS[proto], "resource": resource(d, t),
            "timing": {"prepare_s": sec(te.get("PREPARE_TIMEOUT_S") or tm.get("start_timeout_s", 1800)),
                       "review_s": sec(tm.get("ready_timeout_s", 300)) if proto == "realtime" else None,
                       "match_s": sec(te.get("MATCH_TIMEOUT_S")),
                       "clock_s": sec(tm.get("clock_s", 3600)) if proto == "turn" else None},
            **({"review": {"windows_s": {r: sec(w["window_s"]) for r, w in sorted(windows.items())}}}
               if windows else {}),
            # core 0.5.34 (option C): the model access rule's numbers, the same as the Task's TaskSpec
            # integrity.tolerance.model_access_lost; the world gives lost preparation time back up to its cap
            "integrity": {"tolerance": {"model_access_lost": task_spec.model_access_tolerance()}},
            "options": {k: jsonable(v) for k, v in opts.items()},
            # the post-match request the world shows after the final whistle (core 0.4.9; = the Task's TaskSpec)
            "deliverables": task_spec.deliverables(opts["final_program"], persistent=continuity(t) == "persistent"),
            "practice": None if dw is None else {"opponents": list(dw["opponents"]), "max_worlds": dw["max_worlds"],
                                                 "truth": pkg_open(d, t)},
            "seed_cell": seed_cell(d, t),
            # the Engineer seat's preset platform policies ([seat.low] policies; only an Engineer task has the key)
            **({"policies": list(seat_policies(d, t))} if seat_policies(d, t) is not None else {})}


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v))


def taskspec_block(spec: dict, sha: str) -> str:
    """task.toml [metadata.taskspec]: the TaskSpec's id, sha256 and options (an option without a value, e.g.
    timing.slowdown of a turn-based task, is left out: TOML has no null)."""
    opts = ", ".join(f"{json.dumps(k)} = {toml_value(v)}" for k, v in spec["options"].items() if v is not None)
    return (f"\n[metadata.taskspec]\nid = {json.dumps(spec['id'])}\nsha256 = \"{sha}\"\n"
            + (f"variant_of = {json.dumps(spec['variant_of'])}\n" if spec.get("variant_of") else "")
            + f"options = {{ {opts} }}\n")


def write_taskspec(task: Path, spec: dict) -> str:
    """Write a task's TaskSpec: environment/sim/taskspec.json and tests/taskspec.json (the same bytes) and, when
    task.toml exists, its [metadata.taskspec] (replaced). Returns the sha256 of the file. A task built on a generated
    one calls it again with its own id."""
    raw = (json.dumps(spec, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    sha = hashlib.sha256(raw).hexdigest()
    for f in (task / "environment" / "sim" / "taskspec.json", task / "tests" / "taskspec.json"):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(raw)
    toml = task / "task.toml"
    if toml.exists():
        text = toml.read_text()
        block = taskspec_block(spec, sha)
        m = re.search(r"\n\[metadata\.taskspec\]\n(?:[^\[\n][^\n]*\n)*", text)
        if m:
            text = text[:m.start()] + block + text[m.end():]
        else:
            m = re.search(r"\n\[metadata\]\n(?:[^\[\n][^\n]*\n)*", text)
            if not m:
                raise ValueError(f"{toml}: no [metadata] table for the TaskSpec")
            text = text[:m.end()] + block + text[m.end():]
        toml.write_text(text)
    return sha


# ----------------------------------------------------------------------------------------------- the Task (gen-2, 10-20)
# The Task's own files (framework/task/): TaskSpec v1, the instruction, RULES.md, the source manifest, the lock file and
# the candidate release. task_context gathers what the generator has resolved for one task; framework/task builds the
# records from it, so that no sport name and no record layout lives here.
PUBLIC_OPPONENTS = tuple(task_defaults.get("practice.sidecar_opponents"))   # opponents a public world builds


def continuity(t) -> str:
    """fresh (one match) or persistent (a series: the instruction's Series section); a task entry's `continuity` or
    the variant --variant continuity=persistent."""
    c = t.get("_continuity") or t.get("continuity") or "fresh"
    if c not in CONTINUITIES:
        raise ValueError(f"continuity must be one of {CONTINUITIES}, not {c!r}")
    return c


def persistent_seating(d, t) -> None:
    """Decided 10-21 (fwspec decision 13): persistent v1 only for formats with one seat per side (a coach match, one
    seat commanding all of its side's robots, is one seat). A persistent task of another format fails the generation,
    unless its [[tasks]] entry declares `persistent_team = true` (e.g. the HSL team duel; each seat of
    a side is its own persistent line, framework/competition/schedule.py seat_lines)."""
    if continuity(t) != "persistent":
        return
    f = d["formats"][t["format"]]
    side_of = f.get("sides") or {s: s for s in f["seats"]}
    count: dict = {}
    for seat in f["seats"]:
        count[side_of.get(seat, seat)] = count.get(side_of.get(seat, seat), 0) + 1
    multi = sorted(side for side, n in count.items() if n > 1)
    if multi and t.get("persistent_team"):        # declared per task: one line per seat position
        return
    if multi:
        raise ValueError(f"{d['sport']['name']} {t.get('id') or t['format']}: persistent v1 is only for formats with "
                         f"one seat per side; format {t['format']} seats several on side(s) {multi} (a coach match, "
                         "one seat commanding all of its side's robots, is one seat; decided 10-21)")


def task_key_of(d, t) -> str:
    """The Task's readable key (TaskSpec task_key): <sport>-<format>-<track>[-persistent][-arm-<arm>]; the directory
    keeps its legacy id until the directories are renamed (framework.task.spec.task_key)."""
    arm = ""
    if t.get("_variant_id") and t.get("_variant_of"):
        parts = t["_variant_id"][len(t["_variant_of"]):].split(VARIANT_SEP)
        arm = "-".join(x for x in parts if x and not x.startswith("continuity-"))
    return task_spec.task_key(d["sport"]["name"], t["format"], track(d, t), continuity(t), arm)


def practice_runnable(d) -> bool:
    """Whether the sport's public files ([package] shared_physics + public_practice) build its world: a [package] with
    a clean import boundary (tools/gen_package.py). The practice sidecar mounts only those files."""
    import gen_package                             # tools/gen_package.py
    if gen_package.package_decl(d) is None:
        return False
    try:
        return not gen_package.check_boundary(sportlib.SPORTS / d["sport"]["name"], d)
    except gen_package.ManifestError:
        return False


def sidecar_mode() -> str:
    """framework/task/defaults.toml [practice] sidecar_mount: "public" (only the public list), the one value: decided
    10-21 (SIDECAR rule 1), practice shows public content only; the official opponents of a Task (any of its levels)
    are never reachable in practice, testing or training, not even as a black box."""
    mode = task_defaults.get("practice.sidecar_mount")
    if mode != "public":
        raise ValueError(f"defaults.toml [practice] sidecar_mount = {mode!r}: only public (decided 10-21: practice "
                         "shows public content only, no black-box sidecar of the official opponents)")
    return mode


def sidecar_opponents(d, t) -> list[str]:
    """The practice sidecar's opponents: those of the task's practice world that need no official file (none, self;
    a scripted level L1 ... is an official opponent, never offered: decided 10-21, practice shows public content
    only), and only for a sport whose public files build its world. [] = no practice sidecar."""
    dw = devworld(d, t)
    if dw is None:
        return []
    opponents = list(dw.get("opponents") or ["none"])
    sidecar_mode()                                 # the one mount: public
    if not practice_runnable(d):
        return []
    pps = task_practice.practice_player_names(d)            # + the sport's declared non-official black-box practice player (10-21)
    return [x for x in opponents if x in PUBLIC_OPPONENTS or x in pps]    # and its variants (core 0.5.17)


def practice_player_name(d) -> str | None:
    """The sport's black-box practice player (sport.toml [devworld.practice_player] name), None without one."""
    n = task_practice.practice_player_decl(d)
    return None if n is None else n["name"]


def offers_practice_player(d, t) -> bool:
    """The task's practice sidecar offers the practice player or one of its variants (they share one container)."""
    offered = sidecar_opponents(d, t)
    return any(x in offered for x in task_practice.practice_player_names(d))


def practice_player_tree(d, out: Path, t: dict | None = None) -> None:
    """environment/practice_player: what the practice player container mounts (core/practice_player_server.py + the sport's practice player directory), never
    in the seat image, the sim or the practice tree. [devworld.practice_player] toolkit = true: also the seat's toolkit at
    its level ([seat.<level>] files under /opt/robot/, the seat image's own copies) as /srv/robot/<path>."""
    n = task_practice.practice_player_decl(d)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(sportlib.SPORTS / d["sport"]["name"] / n["dir"], out, ignore=sportlib.IGNORE)
    shutil.copy2(REPO / "core" / "practice_player_server.py", out / "practice_player_server.py")
    files = {rel: rel for rel in n.get("files") or []}          # [devworld.practice_player] files: public files it imports
    if n.get("toolkit"):
        level = n.get("level") or (t or {}).get("action_level", "high")
        files.update({"robot/" + dst[len("/opt/robot/"):]: rel for dst, rel in
                      seat_extras(d, {"action_level": level})["files"].items() if dst.startswith("/opt/robot/")})
    for dst, rel in sorted(files.items()):
        src = sportlib.SPORTS / d["sport"]["name"] / rel
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree(src, out / dst, ignore=sportlib.IGNORE) if src.is_dir() else shutil.copy2(src, out / dst))


def practice_player_resources(d) -> dict:
    """The practice player container's limits ([devworld.practice_player] resources over cpus 1, memory 1g, pids 64;
    cpuset "seat" (core 0.5.17): pinned to its seat's own vCPUs, so that its CPU is the seat's, as its practice service's;
    default: no cpuset, the cpus cap only)."""
    n = task_practice.practice_player_decl(d)
    r = {"cpus": 1, "memory": "1g", "pids": 64, **(n.get("resources") or {})}
    if r.get("cpuset") not in (None, "seat"):
        raise ValueError(f"[devworld.practice_player] resources cpuset = {r['cpuset']!r}: only \"seat\" (its seat's vCPUs)")
    return r


def practice_player_image(d) -> str:
    """The practice player container's image as compose names it: [devworld.practice_player] image (a pinned tag of
    tools/images/digests.json, e.g. an internal image that holds a third-party program a variant runs), by its digest;
    default the sport's official image."""
    n = task_practice.practice_player_decl(d)
    tag = (n or {}).get("image")
    return task_images.compose_ref(task_images.resolve(str(tag))) if tag else official_image(d)


def practice_player_service(d, t, s, single) -> list[str]:
    """The compose lines of seat s's practice player container: its image (practice_player_image), its tree read-only, its own internal
    network shared only with that seat's practice service (the seat cannot reach it), small limits."""
    n = task_practice.practice_player_decl(d)
    r = practice_player_resources(d)
    name, net = ("practice_player", "practice_player_net") if single else (f"practice_player_{s.lower()}", f"practice_player_net_{s.lower()}")
    variants = {v: task_practice.practice_player_decl(d, v)["player"] for v in task_practice.practice_player_names(d)
                if v != n["name"]}
    lay = cpu_layout(d, t) if r.get("cpuset") == "seat" else None
    pin = ([f'    cpuset: "{cpuset_var(f"RCB_POOL_CPUS_{s}", None if lay is None else lay["seats"][s], seat_cpus(d, t))}"']
           if r.get("cpuset") == "seat" else [])
    return [f"  {name}:", f"    image: {practice_player_image(d)}", "    volumes:", "      - ./practice_player:/srv:ro",
            "    working_dir: /srv", '    command: ["python3", "/srv/practice_player_server.py", "serve"]',
            f"    cpus: {r['cpus']}", *pin, f"    mem_limit: {r['memory']}", f"    memswap_limit: {r['memory']}",
            f"    pids_limit: {r['pids']}", "    cap_drop: [NET_RAW]", '    security_opt: ["no-new-privileges:true"]',
            "    networks:", f"      {net}:", "        aliases: [practice-player]", "    environment:",
            f"      PRACTICE_PLAYER_CLASS: {json.dumps(n['player'])}", '      PRACTICE_PLAYER_PORT: "8200"', '      OMP_NUM_THREADS: "1"',
            '      OPENBLAS_NUM_THREADS: "1"',
            *([f"      PRACTICE_PLAYER_CLASSES: {json.dumps(json.dumps(variants, sort_keys=True))}"] if variants else [])]


def has_sidecar(d, t) -> bool:
    return bool(sidecar_opponents(d, t))


def sidecar_tree_rel(d, t) -> str | None:
    """What the practice sidecar mounts (environment-relative): the practice tree, built from the public list only;
    None without a sidecar. An Engineer seat's sandbox keeps only its toolkit's learned weights (seat_weights), so the
    sidecar's practice world - which drives the practice player's robots and the other side with the platform's
    skills - gets a full tree of its own, practice_world/ (never in the seat image)."""
    if not has_sidecar(d, t):
        return None
    if pkg_open(d, t) and seat_weights(d, t) is not None:
        return "practice_world"
    return practice_tree_rel(d, t)


def seat_toolkit_source(d, t) -> str | None:
    """The sport file of the toolkit manifest the task's seat image holds (the [seat] / [seat.<level>] file copied to
    a path ending in toolkit.toml, else [modes.low] toolkit), relative to the sport directory; None: no toolkit."""
    for dst, rel in sorted(seat_extras(d, t)["files"].items()):
        if dst.endswith("toolkit.toml"):
            return rel
    lo = (d.get("modes") or {}).get("low")
    if t.get("action_level", "high") == "low" and isinstance(lo, dict) and lo.get("toolkit"):
        return lo["toolkit"]
    return None


def seat_weights(d, t) -> set | None:
    """Weights isolation: the contents (sha256) of the learned weights an Engineer seat may hold - the
    ones its toolkit declares ([[tools]] sha256, the files of a declared directory); an Engineer task without a
    toolkit holds none. None: no filter (an Athlete task)."""
    if track(d, t) != "engineer":
        return None
    rel = seat_toolkit_source(d, t)
    if rel is None:
        return set()
    sd = sportlib.SPORTS / d["sport"]["name"]
    return task_toolkit.declared_sha256(sd / rel, sd)


# The Engineer seat's preset platform policies: one list in sport.toml, checked against the robot library's
# catalog (bodies/policies.toml, bodies/policies.py):
#     [seat.low]
#     policies = []          # default: empty = nothing given
# The seat gets exactly the listed policies' files (the sport's [seat] files copy them; a file of an unlisted policy in
# the seat stops the generation, and framework/task/practice.py refuses it at release, kind "policies"), the Engineer
# action layer offers a command a policy provides only when a listed policy provides it, chapter 5 of the instruction
# states one line per listed policy (its catalog sentence) and nothing about policies for an empty list, and the Task
# records the list (taskspec.json tools.policies, environment/sim/taskspec.json policies, manifest.json
# sources.policies; the verdict's diagnostics.policies). An experiment arm may set the list like any declaration.
def sport_bodies(d) -> list[str]:
    """The robot library entries the sport's robots are: [body] name, [arm] body, [legs] body, [models] bodies."""
    out: list[str] = []
    for sec, key in (("body", "name"), ("arm", "body"), ("legs", "body")):
        v = (d.get(sec) or {}).get(key)
        if v and str(v) not in out:
            out.append(str(v))
    for v in (d.get("models") or {}).get("bodies") or []:
        if str(v) not in out:
            out.append(str(v))
    return out


def seat_policies(d, t):
    """The task's preset platform policies ([seat.<level>] policies, default []); None for an Athlete task."""
    if track(d, t) != "engineer":
        return None
    lv = (d.get("seat") or {}).get(t.get("action_level", "high")) or {}
    v = lv.get("policies", [])
    return list(v) if isinstance(v, list) else v


def seat_file_hashes(d, t) -> dict:
    """{sha256: seat path} of the files the task's [seat] / [seat.<level>] declarations copy into the seat image."""
    sd = sportlib.SPORTS / d["sport"]["name"]
    out: dict = {}
    for dst, rel in sorted(seat_extras(d, t)["files"].items()):
        p = sd / rel
        if p.is_file():
            out.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), dst)
        elif p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.is_file() and "__pycache__" not in q.parts:
                    out.setdefault(hashlib.sha256(q.read_bytes()).hexdigest(),
                                   f"{dst.rstrip('/')}/{q.relative_to(p).as_posix()}")
    return out


def policy_problems(d, t, actions=()) -> list[str]:
    """The task's [seat.<level>] policies against the catalog, the seat's files and the Engineer layer's commands."""
    ids = seat_policies(d, t)
    if ids is None:
        return []
    cat = policy_catalog.load()
    bodies = sport_bodies(d)
    bad = cat.problems(ids, bodies)
    if bad:
        return bad
    seat = seat_file_hashes(d, t)
    listed = set(ids)
    for h, pids in sorted(cat.policy_hashes().items()):
        if h in seat and not pids & listed:
            bad.append(f"seat file {seat[h]} is a file of the platform policy {', '.join(sorted(pids))}, which "
                       "[seat.low] policies does not list: list it, or take the file out of the seat")
    for pid in ids:
        for f in cat.files(pid, bodies):
            if f["sha256"] not in seat:
                bad.append(f"[seat.low] policies lists {pid!r}, but its file {f['path']} is not in the seat "
                           "([seat.low] files)")
    given = cat.commands(ids)
    for e in cat.fitting(bodies):
        for c in (e.get("commands") or {}) if e["id"] not in listed else ():
            if c in (actions or ()) and c not in given:
                bad.append(f"the Engineer action layer offers `{c}`, which only the unlisted policy {e['id']} provides: "
                           "list the policy, or refuse the command in the layer (it is then forbidden on this track)")
    return sorted(set(bad), key=bad.index)


def policy_context(d, t, actions=()) -> dict:
    """ctx keys of the task's policies: `policies` (the ids, None for an Athlete task), `policy_prompts` (chapter 5's
    lines, from the catalog) and `policy_records` (manifest.json sources.policies). ValueError on a problem."""
    ids = seat_policies(d, t)
    if ids is None:
        return {"policies": None, "policy_prompts": [], "policy_records": None}
    bad = policy_problems(d, t, actions)
    if bad:
        raise ValueError(f"{d['sport']['name']} [seat.low] policies: " + "; ".join(bad))
    cat = policy_catalog.load()
    bodies = sport_bodies(d)
    return {"policies": list(ids), "policy_prompts": [cat.get(p)["prompt"] for p in ids],
            "policy_records": [policy_catalog.record(cat.get(p), bodies) for p in ids]}


def policy_shas(d, t) -> tuple[set, set]:
    """(contents of the listed policies' files, contents of the other catalog policies' files, licences left out): an
    Engineer seat's practice sandbox keeps the first and withholds the second."""
    ids = seat_policies(d, t) or []
    cat = policy_catalog.load()
    keep = {f["sha256"] for p in ids for f in cat.files(p)}
    other = {h for h, pids in cat.policy_hashes().items() if not pids & set(ids)}
    return keep, other - keep


def practice_tree_rel(d, t) -> str | None:
    """The task's practice tree (environment-relative): the practice sandbox, built from the public list only. A task
    whose seat has the sandbox (practice.package = open) copies it into the seat image; its sidecar mounts the same
    tree, never the simulator directory. None: neither."""
    single = len(d["formats"][t["format"]]["seats"]) == 1
    if pkg_open(d, t):
        return "practice_sandbox" if single else "seat/practice_sandbox"
    if has_sidecar(d, t):
        return "practice_sandbox"
    return None


def body_text(d) -> str | None:
    """The robot as the instruction names it: the robot library's title and kind (bodies/<body>/body.toml)."""
    import tomllib
    body = task_spec.body_name(d)
    f = REPO / "bodies" / body / "body.toml"
    if not f.is_file():
        return None
    b = tomllib.loads(f.read_text()).get("body") or {}
    title = str(b.get("title") or body)
    return f"a {title}" + (" arm" if b.get("kind") == "arm" and "arm" not in title.lower() else "")


def robot_model_path(d, t) -> str | None:
    """The robot's own model in the seat (a [seat] file named *robot_only.xml), None without one."""
    for dst in sorted(seat_extras(d, t)["files"]):
        if dst.endswith("robot_only.xml"):
            return dst
    return None


def robot_model_src(d, t) -> str | None:
    """The source file of the seat's robot model (robot_model_path), for the instruction's joint count."""
    dst = robot_model_path(d, t)
    if dst is None:
        return None
    src = sportlib.SPORTS / d["sport"]["name"] / seat_extras(d, t)["files"][dst]
    return str(src.resolve()) if src.is_file() else None


def public_closure(d) -> tuple[list[str], list[str]]:
    """The source manifest's public_closure (repository paths): allow = the sport's public files (its [package]
    public groups, its [seat] files) and the platform's seat and practice code; deny = its secret set."""
    import gen_package
    sport = d["sport"]["name"]
    sd = sportlib.SPORTS / sport
    allow = {"core/", "renderers/"}
    if gen_package.package_decl(d) is not None:
        for f, g in gen_package.load_manifest(sd, d)["groups"].items():
            if g != "private_official":
                allow.add(f"sports/{sport}/{f}")
    seat = d.get("seat") or {}
    for sec in [seat, *[v for v in seat.values() if isinstance(v, dict)]]:
        for rel in (sec.get("files") or {}).values():
            allow.add(((sd / rel).resolve().relative_to(REPO)).as_posix())
    deny = sorted(f"sports/{sport}/{f}" for f in secretset.secret_files(sport, d))
    return sorted(allow), deny


def toolkit_kinds(d) -> dict:
    """{tool: kind} from the sport's toolkit manifest ([modes.low] toolkit; framework/skilleval/toolkit.py), {} without
    one: the instruction groups the tools by category."""
    import tomllib
    lo = (d.get("modes") or {}).get("low")
    rel = lo.get("toolkit") if isinstance(lo, dict) else None
    f = sportlib.SPORTS / d["sport"]["name"] / rel if rel else None
    if f is None or not f.is_file():
        return {}
    return {str(x.get("name")): str(x.get("kind")) for x in tomllib.loads(f.read_text()).get("tools") or []
            if x.get("name")}


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def task_context(d, t, tid) -> dict:
    """What framework/task needs to build the Task's records for one task (TaskSpec v1, instruction, lock)."""
    persistent_seating(d, t)
    tm = d.get("timing") or {}
    te = timing_env(d, t)
    opts = task_options(d, t)
    fmt = d["formats"][t["format"]]
    levels = list(fmt.get("levels") or [])
    proto = d["sport"]["protocol"]
    fct = task_facts.task_facts(d["sport"]["name"], t.get("_variant_of") or tid)
    if t.get("_seats") and fct.get("seats"):      # SEATVAR: the base task's one seat probed as A, renamed
        (s0, row), = list(fct["seats"].items())[:1]
        fct = {**fct, "seats": {fmt["seats"][0]: {**row, "side": fmt["seats"][0]}}}
    seat0 = (fct.get("seats") or {}).get(fmt["seats"][0]) or {}
    lo = ((d.get("modes") or {}).get("low") or {}) if isinstance((d.get("modes") or {}).get("low"), dict) else {}
    hi = ((d.get("modes") or {}).get("high") or {}) if isinstance((d.get("modes") or {}).get("high"), dict) else {}
    allow, deny = public_closure(d)
    secret_rows = {}
    for f in secretset.secret_files(d["sport"]["name"], d):
        p = sportlib.SPORTS / d["sport"]["name"] / f
        if p.is_file():
            secret_rows[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "decl": d, "task": t, "tid": tid, "key": task_key_of(d, t), "track": track(d, t), "protocol": proto,
        "continuity": continuity(t), "options": opts,
        "timing": {"prepare_s": float(te.get("PREPARE_TIMEOUT_S") or tm.get("start_timeout_s", 1800)),
                   "review_s": float(tm.get("ready_timeout_s", 300)),
                   "match_s": float(te["MATCH_TIMEOUT_S"]) if te.get("MATCH_TIMEOUT_S") else None,
                   "clock_s": float(tm.get("clock_s", 3600)), "agent_timeout_s": float(agent_timeout(t))},
        "resource": resource(d, t), "pool": pool(d, t), "machine": machine(d, t), "team_space": team_space(d, t), "devworld": devworld(d, t) if has_sidecar(d, t) else None,
        "sidecar_opponents": sidecar_opponents(d, t), "pkg_open": pkg_open(d, t),
        "practice_official": task_practice.declared_official(d, t, has_sidecar(d, t) or pkg_open(d, t)),
        "sandbox_opponents": sandbox_opponents(d, t, devworld(d, t)) if pkg_open(d, t) else [],
        "practice_tree": practice_tree_rel(d, t), "facts": fct,
        "facts_source": (task_facts.load(d["sport"]["name"]) or {}).get("source"),
        "facts_stale": task_facts.stale(d["sport"]["name"]),
        "levels": levels, "seed_cell": seed_cell(d, t),
        "official": official(d), "seats": list(fmt["seats"]), "uses_kit": sportlib.uses_kit(d["sport"]["name"]),
        # the Athlete's skills: [modes.high] skills, else the probed action types, else the skills the low level
        # withholds ([modes.low] forbidden: "the Athlete track's skills")
        "skills": list(hi.get("skills") or []) or [a for a in (seat0.get("actions") or []) if a != "none"]
        or [a for a in (lo.get("forbidden") or []) if a != "none"],
        "actions": list(seat0.get("actions") or []),
        "toolkit": list(lo.get("tools") or []) if track(d, t) == "engineer" else None,
        "toolkit_kinds": toolkit_kinds(d) if track(d, t) == "engineer" else {},
        # the skills `game spec` marks available (a spec section with an `available` list; framework/task/facts.py)
        "skills_available": list(seat0.get("skills_available") or []),
        "toolkit_path": lo.get("toolkit_path") if track(d, t) == "engineer" and lo.get("tools") else None,
        "train_kit": kit_facts(d, t) if track(d, t) == "engineer" else None,
        "robot_model": robot_model_path(d, t), "robot_model_src": robot_model_src(d, t), "body_text": body_text(d),
        "seat_files": sorted(seat_extras(d, t)["files"]),
        "public_allow": allow, "public_deny": deny,
        "opponent_digest": task_canon.digest_files(secret_rows),
        "core_version": core_version(), "generator": GENERATOR,
        # the sport's legal full-load record (sports/<sport>/fullload.json, tools/fullload.py): its passing row for a
        # Task closes the integrity.tolerance gap (framework/task/spec.py fullload_row)
        "fullload": _read_json(sportlib.SPORTS / d["sport"]["name"] / task_spec.FULLLOAD_FILE),
        # the Engineer seat's preset platform policies (sport.toml [seat.low] policies, bodies/policies.toml)
        **policy_context(d, t, list(seat0.get("actions") or [])),
    }


def task_v1(d, t, tid) -> dict:
    """The task's TaskSpec v1 with its context and gaps: {"ctx", "ts", "gaps"} (ValueError on a broken one)."""
    ctx = task_context(d, t, tid)
    ts, gaps = task_spec.build(ctx)
    errs, _ = task_spec.validate(ts, gaps)
    if errs:
        raise ValueError(f"{tid}: TaskSpec: " + "; ".join(errs))
    return {"ctx": ctx, "ts": ts, "gaps": gaps}


def task_records(out: Path, d, t, tid, seat_ctx: Path, v1: dict | None = None) -> dict:
    """The Task's own files of the package at `out`, first half (before the package is normalized): TaskSpec v1
    (taskspec.json), RULES.md into the seat's build context (seat_ctx) and instruction.md. Returns what task_seal
    needs."""
    v1 = v1 or task_v1(d, t, tid)
    ctx, ts, gaps = v1["ctx"], v1["ts"], v1["gaps"]
    (seat_ctx / "RULES.md").write_text(task_rules.rules_md(d, t, ts))
    text = task_instruction.render(ts, d, t, ctx)
    if legacy(d, t):                               # the legacy skill contract: its deliverable is part of the task
        text += "\n## The skill contract (legacy task)\n" + modes_section(d, t).strip() + "\n"
    task_lock.write_json(out / "taskspec.json", ts)
    (out / "instruction.md").write_text(text)
    return v1


def task_seal(out: Path, state: dict) -> dict:
    """Second half, on the finished package: the source manifest, the lock (every component digest of the files as
    written), the candidate release (release.json) and the Judge's copy of the identity files (tests/task/, outside
    the judge's own digest). Returns the candidate release record."""
    ctx, ts, gaps = state["ctx"], state["ts"], state["gaps"]
    text = (out / "instruction.md").read_text()
    lock = task_lock.resolve(out, ctx, ts, text, gaps)
    rec = task_release.candidate(ts, text, lock)
    task_lock.write_json(out / "manifest.json", task_lock.manifest(ctx, ts))
    task_lock.write_json(out / "manifest.lock.json", lock)
    task_lock.write_json(out / "release.json", rec)
    ident = out / "tests" / "task"
    ident.mkdir(parents=True, exist_ok=True)
    for f in ("taskspec.json", "instruction.md", "manifest.lock.json", "release.json"):
        shutil.copy2(out / f, ident / f)
    return rec


# ---------------------------------------------------------------------------------------------------- pilot-1018 hooks
# Integration stubs (PILOTS, 2026-10-18). Each line of work fills only
# its own functions below; with no [devworld] / [pool] / [timing] prepare_timeout_s in sport.toml they change nothing.
#   line A (D1 practice service): devworld, practice_services, devworld_section
#   line B (D2 two-phase timing): timing_env
#   line C (D4 per-seat resource pool): pool, pool_lines


# The Runner's float mode: passed through from the backend's environment to
# the world and the practice services (compose `KEY: null`: set when the Runner sets it, absent otherwise). portable =
# numpy's AVX-512 kernels off, OpenBLAS pinned to Haswell, MKL's conditional bitwise reproducibility COMPATIBLE: the
# same image then plays and replays bit-identically across CPU vendors and generations; native = none of them set.
# The Runner records them in the execution fingerprint (framework/run/fingerprint.py).
FLOAT_ENV = ("NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE", "MKL_CBWR")
PRACTICE_ENV = ("MUJOCO_GL", "PYOPENGL_PLATFORM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RO_PLUGIN", "RO_SPORT",
                "RO_FORMAT", "RO_SEATS", "RO_SIDES", "RO_TEAM_CHANNEL", "RO_FIRST", "RO_LEVEL", "RO_RENDERER", "RO_SLOWDOWN",
                "RCB_ACTION_LEVEL", "RCB_PLAY", "CLOCK_S", "LP_NUM_THREADS")   # never a seed, salt or credential


def devworld(d, t) -> dict | None:
    """The task's development world (sport.toml [devworld]; D1), or None: no practice service. Optional `formats` /
    `levels` (high | low) restrict it to those tasks. Its access window is the TaskSpec option practice.access."""
    if not practice_world(d, t):
        return None
    dw = d["devworld"]
    opp = [str(x) for x in dw.get("opponents") or ["none"]]
    opp = opp if "none" in opp else ["none", *opp]
    by = dw.get("opponents_by_format") or {}       # per task ("format.level" or "format"), explicit list (core/practice.py)
    for key in (f"{t['format']}.{t.get('action_level', 'high')}", t["format"]):
        if key in by:
            opp = [str(x) for x in by[key]]
            break
    access = task_options(d, t)["practice.access"]
    lend = bool(dw.get("lend_world_cpus", False))       # X1RT 11-03 (core/lend.py; lend_share)
    if lend and d["sport"]["protocol"] != "realtime":
        raise ValueError("[devworld] lend_world_cpus: realtime sports only (the world asks its vCPUs back before it "
                         "first runs)")
    return {"opponents": opp, "set": dw.get("set", ""),
            "max_worlds": int(dw.get("max_worlds", 4)), "note": dw.get("note", ""), "access": access, "lend": lend}


def lend_share(d, t) -> int:
    """X1RT 11-03 (core/lend.py): how many of the world's vCPUs each seat's practice service holds in the preparation,
    on top of its seat's (sport.toml [devworld] lend_world_cpus = true, a task with a [pool]: the world's whole cores
    split equally, as tools/pool_alloc.py practice_cpus does); 0 = none lent. The world asks them back before it first
    runs; the seat's own container never holds them."""
    dw = devworld(d, t)
    if dw is None or not dw["lend"] or pool(d, t) is None:
        return 0
    world = sim_cpus(d, t) - int(platform_seat_cpus(d, t) or 0)
    return world // 2 // len(d["formats"][t["format"]]["seats"]) * 2


def world_share(world: str, i: int, n: int) -> list[int]:
    """Seat i's (of n) equal share of a CPU list's whole cores (the official layout's world "1-6,25-30": cores 1-6
    with their siblings 25-30), as tools/pool_alloc.py practice_cpus splits the allocator's world."""
    parts = [core_workers_cpu_list(x) for x in str(world).split(",")]
    cores = list(zip(*parts)) if len(parts) == 2 and len(parts[0]) == len(parts[1]) else \
        [(c,) for c in sorted(c for p in parts for c in p)]
    m = len(cores) // n
    return sorted(c for core in cores[i * m:(i + 1) * m] for c in core)


# The development access window (core 0.2.38, core/practice.py): a task option, sport.toml [devworld] access or a task
# entry's devworld_access = "throughout" (default: the development world is open for the whole trial) | "preparation"
# (it closes when the match starts) | "preparation_review" (realtime only: open in the preparation and in every review,
# paused while the match plays); the sim writes its state to DEVWORLD_GATE on a volume shared with the practice
# services only. A turn sport always has the gate (decided 2026-10-19): its development world is closed
# during the opponent's turn, whatever the access value, so that all development time in the match is charged to the
# seat's own chess clock; on the seat's own turn it follows the value (preparation_review = throughout there).
# The value is the TaskSpec option practice.access; `--variant practice.access=VALUE` (with --out and --task) writes the
# arm of an A/B experiment as a variant of a task, without a new task entry.
DEVWORLD_ACCESS = ("throughout", "preparation", "preparation_review")
DEVWORLD_GATE = "/devgate/state.json"
GATE_VOLUME = "devworld_gate_trusted"     # the sim writes it, the practice services read it, no seat mounts it: a
                                          # *_trusted volume (tools/ci/check-verifier-isolation.sh)


def access_line(d, t) -> str:
    """task.toml [metadata] devworld_access, only when it is not the default (throughout)."""
    dw = devworld(d, t)
    return f'\ndevworld_access = "{dw["access"]}"' if dw is not None and dw["access"] != "throughout" else ""


def devworld_gated(d, t) -> bool:
    dw = devworld(d, t)
    return dw is not None and (dw["access"] != "throughout" or d["sport"]["protocol"] == "turn" or pkg_open(d, t))


# ------------------------------------------------------------------------------------------- package 1 (10-19)
# The practice package (how much access the practice ground gives: two packages; decided 2026-10-19: implement
# package 1 and pilot it), the TaskSpec option practice.package: "api" (the practice service only, the observation of
# the match; the old name "interface" reads the same) | "open" (package 1, fully open practice: the seat's container
# also holds the practice sandbox - the task's simulator directory without the sport's private_official files
# (sport.toml [package], tools/gen_package.py build_sandbox, which checks the import boundary; transitional_cut files
# shipped cut) - importable as `ro_practice` (core/sandbox.py), and the practice service answers with ground truth on
# request (PRACTICE_TRUTH=1)). The sim also writes the gate (the match's phase) so that the pilot's audit
# (tools/pkg1_audit.py) can split the seat's resource use by phase. The opponents the sandbox builds itself: the legacy
# [devworld.sandbox] opponents, default ["none"].
SANDBOX_PIP = ("mujoco==3.3.7", "imageio==2.37.0", "imageio-ffmpeg==0.6.0", "PyOpenGL==3.1.10", "absl-py==2.5.0",
               "etils==1.14.0", "fsspec==2026.9.0", "glfw==2.10.2", "typing_extensions==4.16.0", "zipp==4.1.0")


def practice_package(d, t) -> str:
    return task_options(d, t)["practice.package"]


def pkg_open(d, t) -> bool:
    return practice_world(d, t) and practice_package(d, t) == "open"


def seat_skill_code(d) -> set:
    """The contents of the sport's skill code ([package] skill_code; tools/gen_package.py skill_hashes)."""
    import gen_package                             # tools/gen_package.py
    return gen_package.skill_hashes(sportlib.SPORTS / d["sport"]["name"], d)


def sandbox_tree(d, sim: Path, out: Path, keep_weights: set | None = None, skill_sha: set | None = None) -> dict:
    """environment/seat/practice_sandbox (or environment/practice_sandbox): tools/gen_package.py build_sandbox of the
    task's simulator directory after its import-boundary check (a violation stops the generation: practice.package =
    "open" needs none; transitional_cut files only warn). -> MANIFEST.json."""
    import gen_package                             # tools/gen_package.py (the public module manifest, sport.toml [package])
    src = sportlib.SPORTS / d["sport"]["name"]
    bad = gen_package.check_boundary(src, d)
    if bad:
        raise ValueError(f"{d['sport']['name']}: practice.package = open needs a clean import boundary: "
                         + "; ".join(bad[:8]))
    return gen_package.build_sandbox(sim, d, out, keep_weights=keep_weights, skill_sha=skill_sha)


def sandbox_opponents(d, t, dw) -> list[str]:
    """The opponents the seat's sandbox builds itself (RO_SANDBOX_OPPONENTS; core/sandbox.py: "none", and "self" in a
    duel task): the legacy [devworld.sandbox] opponents, default ["none"]. When the task's practice world does not
    offer "none" (sport.toml [devworld] opponents_by_format, e.g. the high-level table-tennis duel: only "self"), the
    sandbox builds the duel's "self" instead (before, the default ["none"] made the image's build-time smoke
    test - and every sandbox world - refused, so the task's seat image did not build)."""
    sb = (d.get("devworld") or {}).get("sandbox") or {}
    opp = [str(x) for x in sb.get("opponents", ["none"])]
    if "none" not in dw["opponents"] and not sb.get("opponents"):
        opp = [x for x in ("self",) if x in dw["opponents"]]
        if not opp:
            raise ValueError(f"{t['id'] if 'id' in t else t.get('format')}: practice.package = open, but the practice "
                             f"world offers none of the opponents a sandbox can build (none, self): {dw['opponents']}")
    return opp


def sandbox_python(d) -> str | None:
    """The interpreter of the seat's practice sandbox (sport.toml [devworld] sandbox_python): an interpreter the seat's
    own layers build ([seat] run) with the simulator's stack, for a sport whose simulator stack the seat's Python cannot
    hold under the client pins (billiards_g1: pooltool needs an older numpy). None: the seat's Python (`python`), with
    MuJoCo and its closure installed (SANDBOX_PIP)."""
    py = (d.get("devworld") or {}).get("sandbox_python")
    if py is None:
        return None
    if not isinstance(py, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", py) or ".." in py:
        raise ValueError(f"{d['sport']['name']}: [devworld] sandbox_python must be an absolute path, not {py!r}")
    return py


def sandbox_layers(d, t) -> str:
    """The player image's package-1 layers: the rendering libraries and MuJoCo of the sim image, the sandbox tree at
    /opt/practice, `ro_practice`, its environment (the match's configuration without any seed, salt or credential) and
    a smoke test (a practice world is built and stepped at build time). With [devworld] sandbox_python
    (sandbox_python): `ro_practice` goes into that interpreter's site-packages (its own stack has MuJoCo; nothing is
    installed into the seat's Python)."""
    env = {k: v for k, v in sim_env(d, t).items() if k in PRACTICE_ENV and k not in ("RO_PLUGIN", "OMP_NUM_THREADS",
                                                                              "OPENBLAS_NUM_THREADS")}
    dw = devworld(d, t)
    opp = ",".join(sandbox_opponents(d, t, dw))
    envl = " ".join(f"{k}={json.dumps(str(v))}" for k, v in {
        **env, "RO_PRACTICE_HOME": "/opt/practice", "RO_PLUGIN_REL": "sport/plugin.py", "RO_SANDBOX_OPPONENTS": opp,
        "RO_SERVICE_OPPONENTS": ",".join(sidecar_opponents(d, t)),
        "RO_PRACTICE_LOG": "/var/log/ro_practice/usage.jsonl"}.items())
    py = sandbox_python(d)
    if py is None:
        lib = ("COPY ro_practice.py /usr/local/lib/python3.12/site-packages/ro_practice.py\n")
        pip = f"RUN pip install --no-cache-dir -c /opt/client-requirements.txt {' '.join(SANDBOX_PIP)} && pip check\n"
    else:                                          # the sport's own interpreter (its stack built by [seat] run)
        lib = ("COPY ro_practice.py /opt/ro_practice/ro_practice.py\n"
               f"RUN cp /opt/ro_practice/ro_practice.py \"$({py} -c 'import sysconfig; "
               "print(sysconfig.get_path(\"purelib\"))')/\"\n")
        pip = ""
    return ("# package 1 (fully open practice): the practice sandbox (core/sandbox.py; tools/gen_package.py build_sandbox)\n"
            "RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libosmesa6 libgl1 "
            "&& rm -rf /var/lib/apt/lists/*\n"
            + pip +
            "COPY practice_sandbox /opt/practice\n"
            + lib +
            "RUN mkdir -p /var/log/ro_practice && chmod 1777 /var/log/ro_practice\n"
            f"ENV {envl}\n")


def sandbox_smoke(d, t) -> str:
    """The sandbox's build-time self-check, run as the seat's non-root user (design review D5 item 5: build a world,
    step it, read the ground truth): the image does not build unless the sandbox works for the agent's user."""
    opps = sandbox_opponents(d, t, devworld(d, t))
    new_call = "rp.new(0)" if opps[0] == "none" else f"rp.new(0, '{opps[0]}')"   # the build-time smoke world
    step = "w.step([], n=5, truth=True)" if d["sport"]["protocol"] == "realtime" else "w.truth()"
    py = sandbox_python(d) or "python"
    return (f"RUN {py} -c \"import ro_practice as rp; w = {new_call}; {step}; w.close()\" "
            "&& rm -f /var/log/ro_practice/usage.jsonl\n")


def rt_opponents_line(svc, names) -> str:
    """core 0.5.23: the realtime rehearsal's opponents (every opponent of the practice service), for the README."""
    pp = [x for x in svc if x not in ("none", "self")]
    if not pp and "self" not in svc:
        return ""
    out = " Every opponent above plays in a realtime rehearsal too"
    if pp:
        out += (f" ({', '.join('`' + x + '`' for x in pp)}: its program runs in its own container on the same clock, "
                "observes its seat and acts by the same timing rule as you)")
    if "self" in svc:
        out += ("; with `self` every seat is yours: each seat's API is at `/rt/ID/SEAT/...`, and one program may also "
                "send `POST /rt/ID/act {\"acts\": {\"A\": [...], \"B\": [...]}}`, `POST /rt/ID/start` and "
                "`GET /rt/ID/status`")
    return out + "."


def practice_readme(d, t, tree: Path) -> None:
    """README.md of the practice tree (the instruction points the agent to /opt/practice/README.md), added to the
    tree's MANIFEST.json (group platform)."""
    realtime = d["sport"]["protocol"] == "realtime"
    sb = sandbox_opponents(d, t, devworld(d, t)) if pkg_open(d, t) else []
    svc = sidecar_opponents(d, t)
    names = {"none": "`none` (no opponent)", "self": "`self` (every seat of the match is yours)"}
    if practice_player_name(d):
        names[practice_player_name(d)] = (f"`{practice_player_name(d)}` (the practice player: a program of the platform's, "
                                          "not the official opponent)")
    lines = ["# Practice", "",
             "A complete copy of this task's world: the same simulator code, scene, robot, physics, referee and action "
             "interface as the match (`MANIFEST.json` lists every file and its sha256). It is yours: build worlds, "
             "reset them, read their ground truth, change anything in them. Practice seed S plays the world seed "
             "1 000 000 + S, so a practice world never coincides with a match.", ""]
    if sb:
        py = sandbox_python(d)
        lines += ["## In your seat: `/opt/practice`", "",
                  *([f"Run it with `{py}`, the simulator's own Python (the seat's `python` cannot import this "
                     f"world): `{py} your_script.py`.", ""] if py else []),
                  "```python", "import ro_practice as rp",
                  "w = rp.new(seed=0)                    # rp.info() lists what this task offers",
                  ("r = w.step([act, ...], n=10, truth=True)   # the match's act replies, then ground truth" if realtime
                   else "r = w.step([act], truth=True)         # your action; the world plays to your next turn"),
                  "o = w.observe(truth=True)             # the match's observation, plus ground truth",
                  "w.truth(); w.reset(); w.close()",
                  "w.match                               # the world object itself (its MuJoCo model and data, its referee)",
                  *(["r = rp.rehearsal(seed=0, slowdown=1, cameras=False)   # a world on the wall clock at your pace",
                     "# then run your program with SIM_URL=r.url SEAT=r.seat; r.set(...), r.truth(), r.close()"]
                    if realtime else []),
                  "```", "",
                  *(["Speed: `w.step()` runs as fast as your CPUs allow (images only when you observe; ground truth "
                     "any time). `rp.rehearsal(...)` runs the match's own service code on the wall clock at the "
                     "slowdown you choose (1 = real time, 2 = half speed, ...). The match's cameras draw a frame at "
                     "every control step, which at real time needs more CPUs than your seat has: rehearse real time "
                     "with `cameras=False` (state only), or with cameras at a slowdown your CPUs keep up with (frames "
                     "marked `late` mean they do not); a real-time rehearsal with cameras runs in the practice service "
                     "below.", ""] if realtime else []),
                  f"Opponents here: {', '.join(names.get(x, '`' + x + '`') for x in sb)}. The code: "
                  "`/opt/practice/core/sandbox.py`. Every call is logged to `/var/log/ro_practice/usage.jsonl` "
                  "(a record for the platform's audit; it changes nothing in what you may do).", ""]
    if svc:
        lines += ["## The practice service: `http://practice:8100/`", "",
                  "`game practice new SEED [OPPONENT]`, `game practice step ID ...`, `game practice observe ID`, "
                  "`game practice set ID JSON`, `game practice close ID`, `game practice worlds`; `GET /` explains every "
                  f"call. Opponents: {', '.join(names.get(x, '`' + x + '`') for x in svc)}."
                  + (" A realtime rehearsal runs at the match's pace: `game practice new '{\"seed\": S, \"realtime\": "
                     "true}'` (add `\"slowdown\": S` for 1/S of real time, `\"cameras\": false` for no images; "
                     "`game practice help` explains), then point your program at `SIM_URL=http://practice:8100/rt/ID`. The step-based worlds "
                     "have no wall clock (an act there returns at once); in the match and the realtime rehearsal an "
                     "act's reply comes only once it has taken effect, so try your loop's timing there."
                     + rt_opponents_line(svc, names) if realtime else ""),
                  ""]
    lines += ["## Not here", "",
              "The official opponents' code and parameters, the reference player, the hidden seeds and the platform's "
              "private data are not in this tree" + (" nor in the practice service" + (
                  "; the practice player is a separate program in its own container (a black box: you see its "
                  "play, never its code)" if offers_practice_player(d, t) else "") if sidecar_mode() == "public" else
                                                     "; the practice service plays the official opponents as black "
                                                     "boxes (you see their behaviour, never their code)") + ".", ""]
    (tree / "README.md").write_text("\n".join(lines))
    man = json.loads((tree / "MANIFEST.json").read_text())
    man["files"]["README.md"] = {"group": "platform",
                                 "sha256": hashlib.sha256((tree / "README.md").read_bytes()).hexdigest()}
    (tree / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")


RO_PRACTICE = '''"""ro_practice: your practice sandbox (package 1; the code: /opt/practice/core/sandbox.py, the world: /opt/practice)."""
import os as _os
import sys as _sys

_home = _os.environ.get("RO_PRACTICE_HOME", "/opt/practice")
if _home not in _sys.path:
    _sys.path.insert(0, _home)
from core.sandbox import *  # noqa: E402,F401,F403
from core.sandbox import World, info, new, opponents  # noqa: E402,F401
'''


def practice_services(d, t, seats, single) -> list[str]:
    """Compose lines of the seats' practice services (D1): one per seat, on that seat's network only (alias
    `practice`, port 8100), the official image (by digest) with the task's practice tree read-only - the public list,
    never the simulator directory (gen-2: no official opponent, reference player or private data in a sidecar) - the
    match's configuration without its seed, salt or credentials, and the opponents a public world builds
    (PRACTICE_OPPONENTS, core/practice.py)."""
    if not has_sidecar(d, t):
        return []
    dw = devworld(d, t)
    env = {k: v for k, v in sim_env(d, t).items() if k in PRACTICE_ENV}
    tree = sidecar_tree_rel(d, t)
    lines = []
    for s in seats:
        name, net = ("practice", "play") if single else (f"practice_{s.lower()}", f"net_{s.lower()}")
        pp_net = ("practice_player_net" if single else f"practice_player_net_{s.lower()}") if offers_practice_player(d, t) else None
        lines += [f"  {name}:", f"    image: {official_image(d)}", "    volumes:", f"      - ./{tree}:/srv:ro",
                  *([f"      - {GATE_VOLUME}:{DEVWORLD_GATE.rsplit('/', 1)[0]}:ro"] if devworld_gated(d, t)
                    else []),
                  "    working_dir: /srv", '    command: ["python3", "-m", "core.practice"]',
                  *pool_lines(d, t, "practice", s, [f"    cpus: {seat_cpus(d, t)}", "    mem_limit: 4g",
                                                     "    pids_limit: 256"], lend=lend_share(d, t)),
                  "    cap_drop: [NET_RAW]", '    security_opt: ["no-new-privileges:true"]', "    networks:",
                  f"      {net}:", "        aliases: [practice]", *([f"      {pp_net}: {{}}"] if pp_net else []),
                  "    environment:"]
        lines += [f"      {k}: {json.dumps(v)}" for k, v in env.items()]
        lines += [f"      {k}: null" for k in FLOAT_ENV]      # the Runner's float mode (the same as the world's)
        lines += [f"      PRACTICE_SEAT: {json.dumps(s)}", '      PRACTICE_PORT: "8100"',
                  f"      PRACTICE_WORLDS: {json.dumps(str(dw['max_worlds']))}",
                  f"      PRACTICE_OPPONENTS: {json.dumps(','.join(sidecar_opponents(d, t)))}"]
        if pp_net:                                # the black-box practice player's container (core/practice_player.py)
            lines.append('      PRACTICE_PLAYER_URL: "http://practice-player:8200"')
        if pkg_open(d, t):
            lines.append('      PRACTICE_TRUTH: "1"')
        if lend_share(d, t):                      # X1RT 11-03: its seat's own vCPUs (core/lend.py)
            lines.append(f"      PRACTICE_OWN_CPUS: {json.dumps(seat_cpuset(d, t, s))}")
        if devworld_gated(d, t):
            lines += [f"      DEVWORLD_ACCESS: {json.dumps(dw['access'])}", f"      DEVWORLD_GATE: {json.dumps(DEVWORLD_GATE)}"]
            if d["sport"]["protocol"] == "turn":
                lines.append('      DEVWORLD_PROTOCOL: "turn"')
        if pp_net:
            lines += practice_player_service(d, t, s, single)
    return lines


def timing_env(d, t) -> dict:
    """Extra sim environment of the two-phase timing (D2): PREPARE_TIMEOUT_S, MATCH_TIMEOUT_S; {} = unchanged.
    sport.toml [timing] prepare_timeout_s (the preparation, from the service start, the same moment for every seat)
    and match_timeout_s (from the match start; default with a prepare_timeout_s, realtime only: the task's agent time
    budget minus the preparation, N9; a turn sport's match phase is bounded by its chess clocks, no default; 0 = no
    match limit). Neither key: {} (the old start window, START_TIMEOUT_S)."""
    tm = d.get("timing", {})
    if "prepare_timeout_s" not in tm and "match_timeout_s" not in tm:
        return {}
    env = {}
    if "prepare_timeout_s" in tm:
        env["PREPARE_TIMEOUT_S"] = str(tm["prepare_timeout_s"])
    match = tm.get("match_timeout_s")
    if match is None and d["sport"]["protocol"] == "realtime":
        match = max(0, agent_timeout(t) - int(tm["prepare_timeout_s"]))
    if match:
        env["MATCH_TIMEOUT_S"] = str(match)
    return env


def seat_floor(d, t) -> dict | None:
    """The task's framework seat size: the track's (track_seat), with the memory a multi-seat format declares in
    [machine.format_size.<format>] seat_memory (11-05: the six-car race's 28 GiB seats) instead of the track's."""
    floor = track_seat(d, t)
    fs = format_size(d, t)
    if floor is not None and fs and fs.get("seat_memory"):
        floor = {**floor, "memory": str(fs["seat_memory"])}
    return floor


def track_seat(d, t) -> dict | None:
    """The track's framework seat size (SEATRES): {"memory": the seat pool's memory, "pids": the player
    container's pids limit} from framework/task/defaults.toml [seat.memory] / [seat.pids] (Engineer: 32g, 8192 for
    every sport), None for a track without one (Athlete: the sport's [pool], else the player container's own)."""
    tr = track(d, t)
    seat = task_defaults.load()["seat"]
    mem, pids = (seat.get("memory") or {}).get(tr), (seat.get("pids") or {}).get(tr)
    if (mem is None) != (pids is None):
        raise ValueError(f"framework/task/defaults.toml: [seat.memory] and [seat.pids] name the {tr} track together")
    return None if mem is None else {"memory": str(mem), "pids": int(pids)}


def pool_mib(v) -> int:
    """A [pool] memory size ("16g", "512m") in MiB."""
    s = str(v).strip().lower().rstrip("b")
    mult = {"g": 1024, "m": 1}
    if s[-1:] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    raise ValueError(f"[pool] memory {v!r}: write it as <n>g or <n>m")


def pool_decl(d, t) -> dict | None:
    """The seat pool's declaration: the track's framework seat (seat_floor; an Engineer seat always has a pool), under
    sport.toml [pool] and the task entry's `pool = {...}` over the defaults (memory 16g, no GPU); None: no pool (the
    player container's own limits, an Athlete task without [pool]). A memory below the track's is refused."""
    floor = seat_floor(d, t)
    if d.get("pool") is None and t.get("pool") is None and floor is None:
        return None
    p = {"memory": floor["memory"] if floor else "16g", "gpus": 0, **(d.get("pool") or {}), **(t.get("pool") or {})}
    if floor and pool_mib(p["memory"]) < pool_mib(floor["memory"]):
        raise ValueError(f"[pool] memory = {p['memory']!r}: the {track(d, t)} seat's is {floor['memory']} for every "
                         "sport (framework/task/defaults.toml [seat.memory]); raise it or delete it")
    return p


def pool(d, t) -> dict | None:
    """The per-seat resource pool (D4; sport.toml [pool] over the defaults), or None: the old per-container limits.

    One pool per seat, shared by the seat's containers (player, its practice service, its skill container): the seat's
    vCPUs (seat_cpus, the track's budget: a [pool] declares no cpus) as ONE cpuset (all of the
    seat's containers pinned to the same CPUs, disjoint from the other seats'
    and the sim's; chosen at run time: RCB_POOL_CPUS_<SEAT>, RCB_SIM_CPUS, tools/pool_alloc.py), `memory` split per
    container (docker has no shared memory limit without a parent cgroup, which needs root: see
    pilot D4), `gpus` = 1: the GPU tier, one GPU (RCB_POOL_GPU_<SEAT>) seen by the
    player and its practice service. sport.toml [pool] (a task entry's `pool = {...}` over it):
        memory = "16g", gpus = 0,
        split = {player = "10g", practice = "4g", skill = "2g"}   # memory; a role the task lacks gives its share to
                                                                  # the player; default practice 4g, skill = inloop's
        pids = {player = 512, practice = 256, skill = 64}
    An Engineer seat always has a pool, of the track's framework size (seat_floor: memory 32g and player
    pids 8192 for every sport); a sport's [pool] may raise those, never lower them.
    Returns {"cpus", "gpus", "memory_mib": {role: MiB}, "pids": {role: n}, "roles": [...]} for the task's roles."""
    p = pool_decl(d, t)
    if p is None:
        return None
    mib = pool_mib
    if "cpus" in p:                                # one seat budget per track for every sport
        raise ValueError(f"[pool] cpus = {p['cpus']}: a seat's vCPUs are its track's budget (framework/task/"
                         f"defaults.toml [seat.cpus]: {seat_cpus(d, t)} on the {track(d, t)} track), never a "
                         "sport's; delete cpus")
    unknown = set(p) - {"memory", "gpus", "split", "pids"}
    if unknown:
        raise ValueError(f"[pool]: unknown keys {sorted(unknown)}")
    il = inloop(d, t)
    roles = ["player"] + (["practice"] if has_sidecar(d, t) else []) + (["skill"] if il is not None else [])
    split = {"practice": "4g", "skill": (il or {}).get("memory", "2g"), **(p.get("split") or {})}
    floor = seat_floor(d, t)
    pids = {"player": floor["pids"] if floor else 512, "practice": 256, "skill": 64, **(p.get("pids") or {})}
    for k in (set(split) | set(pids)) - {"player", "practice", "skill"}:
        raise ValueError(f"[pool] split/pids: unknown role {k!r} (player | practice | skill)")
    if floor and int(pids["player"]) < floor["pids"]:
        raise ValueError(f"[pool] pids player = {pids['player']}: the {track(d, t)} seat's is {floor['pids']} for "
                         "every sport (framework/task/defaults.toml [seat.pids]); raise it or delete it")
    total = mib(p["memory"])
    mem = {r: mib(split[r]) for r in roles if r != "player"}
    mem["player"] = mib(split["player"]) if "player" in split else total - sum(mem.values())
    if mem["player"] <= 0 or sum(mem.values()) > total:
        raise ValueError(f"[pool] split {mem} MiB does not fit the pool's {p['memory']}")
    cpus, gpus = seat_cpus(d, t), int(p["gpus"])
    if cpus < 1 or gpus not in (0, 1):
        raise ValueError(f"[pool]: cpus >= 1 and gpus 0 or 1 (got {cpus}, {gpus})")
    return {"cpus": cpus, "gpus": gpus, "memory_mib": {r: mem[r] for r in roles},
            "pids": {r: int(pids[r]) for r in roles}, "roles": roles}


def cpu_layout(d, t) -> dict | None:
    """The compose default cpusets on the official machine (framework/task/defaults.toml [machine.layout]):
    {"world", "platform" (None without a platform seat), "seats": {seat: cpus}} with every player seat and the
    platform seat a whole L3 domain of its own and the world on core 0's domain; None when the task needs more
    domains than the machine has (no default: the allocator must run)."""
    lay = task_defaults.get("machine.layout")
    cm = core_machine()
    parse = core_workers_cpu_list
    if len(parse(lay["world"])) != cm.WORLD_VCPU or any(len(parse(x)) != cm.VCPU_PER_L3_DOMAIN for x in lay["domains"]):
        raise ValueError("framework/task/defaults.toml [machine.layout] does not match core/machine.py (world "
                         f"{cm.WORLD_VCPU}, domains of {cm.VCPU_PER_L3_DOMAIN})")
    seats = d["formats"][t["format"]]["seats"]
    plat = int(platform_seat_cpus(d, t) or 0)
    if seat_cpus(d, t) != cm.VCPU_PER_L3_DOMAIN or plat > cm.VCPU_PER_L3_DOMAIN:
        return None
    need = len(seats) + (1 if plat else 0)
    if need > len(lay["domains"]):
        return None
    doms = list(lay["domains"])
    return {"world": lay["world"], "platform": domain_head(doms[len(seats)], plat) if plat else None,
            "seats": {s: doms[i] for i, s in enumerate(seats)}}


def domain_head(dom: str, n: int) -> str:
    """The first `n` vCPUs of an L3 domain's CPU list as whole cores (a platform seat smaller than a
    domain keeps the domain to itself and uses its first cores): a domain listed as its cores' first threads then
    their siblings ("16-23,40-47") gives both threads of each core in turn ("16-17,40-41" for 4)."""
    parts = [core_workers_cpu_list(x) for x in str(dom).split(",")]
    if len(parts) == 2 and len(parts[0]) == len(parts[1]):
        order = [c for pair in zip(*parts) for c in pair]
    else:
        order = sorted(c for p in parts for c in p)
    if n >= len(order):
        return dom
    return cpu_list_str(sorted(order[:n]))


def cpu_list_str(cpus: list[int]) -> str:
    """CPU numbers as a CPU list ("16-17,40-41")."""
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def core_workers_cpu_list(spec: str) -> list[int]:
    """A CPU list ("1-6,25-30") as numbers."""
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.strip().partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def cpuset_var(name: str, default: str | None, n: int) -> str:
    """A compose cpuset value: the allocator's ${NAME}, else the official layout's default, else a stop (compose
    refuses to start: no default fits the official machine)."""
    if default is None:
        return f"${{{name}:?{n} vCPU: no default cpuset fits the official machine, run tools/pool_alloc.py}}"
    return f"${{{name}:-{default}}}"


def sim_cpuset(d, t) -> str:
    """The world's container's cpuset: the world's CPUs plus the platform seat's own domain (RCB_SIM_CPUS)."""
    lay = cpu_layout(d, t)
    default = None if lay is None else (lay["world"] + ("," + lay["platform"] if lay["platform"] else ""))
    return cpuset_var("RCB_SIM_CPUS", default, sim_cpus(d, t))


def platform_cpuset(d, t) -> str | None:
    """RO_PLATFORM_CPUS: the platform seat's own L3 domain inside the world's container (RCB_PLATFORM_CPUS from the
    allocator), None without a platform seat."""
    n = platform_seat_cpus(d, t)
    if not n:
        return None
    lay = cpu_layout(d, t)
    return cpuset_var("RCB_PLATFORM_CPUS", None if lay is None else lay["platform"], int(n))


def seat_cpuset(d, t, s: str) -> str:
    """Seat s's pool cpuset as compose writes it (the allocator's RCB_POOL_CPUS_<seat>, else the official layout's)."""
    lay = cpu_layout(d, t)
    return cpuset_var(f"RCB_POOL_CPUS_{s}", None if lay is None else lay["seats"][s], seat_cpus(d, t))


def pool_lines(d, t, role: str, seat: str, default: list[str], lend: int = 0) -> list[str]:
    """Compose limit lines of one container of `seat`'s pool (role: player | practice | skill); `default` = the old
    per-container lines (cpus / mem_limit / pids_limit). role "sim": the sim's own lines (`default`, unchanged) plus
    its cpuset, so that no seat's load lands on the simulator's CPUs.

    Default cpusets (no allocator) follow the official machine's layout (cpu_layout: the world on core 0's L3 domain,
    every player seat and the platform seat a whole domain of its own); a task that needs more domains has none and
    compose stops. The runner overrides them per trial (tools/pool_alloc.py, the same layout from the host's sysfs L3
    domains). A task without a pool keeps its per-container limits and is pinned the same way. `lend` (role practice,
    lend_share): the practice service also holds that many of the world's vCPUs in the preparation."""
    p = pool(d, t)
    seats = d["formats"][t["format"]]["seats"]
    lay = cpu_layout(d, t)

    if role == "sim":
        return [*default, f'    cpuset: "{sim_cpuset(d, t)}"']
    if p is None:                                  # no [pool]: the old per-container limits, pinned the same way
        return [*default, f'    cpuset: "{seat_cpuset(d, t, seat)}"']   # (HarborBackend runs the compose as it is)
    if role not in p["roles"]:
        raise ValueError(f"pool_lines: role {role!r} is not in this task's pool {p['roles']}")
    m = p["memory_mib"][role]
    mem = f"{m // 1024}g" if m % 1024 == 0 else f"{m}m"
    cpuset = seat_cpuset(d, t, seat)
    if role == "practice" and lend:                # X1RT 11-03 (lend_share): the seat's pool + its share of the world's
        n = len(seats)
        fallback = None if lay is None else cpu_list_str(sorted(set(core_workers_cpu_list(lay["seats"][seat])) |
                                                                set(world_share(lay["world"], seats.index(seat), n))))
        cpuset = cpuset_var(f"RCB_PRACTICE_CPUS_{seat}", fallback, p["cpus"] + lend)
    lines = [f"    cpus: {p['cpus'] + (lend if role == 'practice' else 0)}",   # a cap if the cpuset is ever left out;
             f'    cpuset: "{cpuset}"',                                       # the cpuset is the shared limit
             f"    mem_limit: {mem}", f"    memswap_limit: {mem}",       # no swap beyond the limit
             f"    pids_limit: {p['pids'][role]}"]
    if p["gpus"] and role in ("player", "practice"):          # the GPU tier: the same single GPU for both
        lines += ["    deploy:", "      resources:", "        reservations:", "          devices:",
                  "            - driver: nvidia", f'              device_ids: ["${{RCB_POOL_GPU_{seat}:-0}}"]',
                  "              capabilities: [gpu]"]
    return lines


def official_image(d) -> str:
    """The official world's image as compose names it: by its pinned digest (tools/images/digests.json), never by tag."""
    return task_images.compose_ref(task_images.resolve(d["sport"]["image"]))


def render_workers(d, t=None) -> int:
    """The every-step camera's frames drawn at once per seat (core/stream.py, RO_CAMERA_WORKERS): the task's format's
    own render_workers (sport.toml [formats.<f>]), else [observation] render_workers, else 1."""
    if t is not None:
        own = (d.get("formats", {}).get(t.get("format"), {}) or {}).get("render_workers")
        if own is not None:
            return int(own)
    return int(d.get("observation", {}).get("render_workers") or 1)


def core_machine():
    """core/machine.py (standard library only): the official match machine and the world's fixed split."""
    core_taskspec()
    from core import machine as core_machine_mod
    return core_machine_mod


def sim_cpus(d, t=None) -> int:
    """The sim container's CPUs: the official world container (core/machine.py WORLD_VCPU, the same for every sport;
    its plan workers inside it) plus, for a task, its platform seat's (core 0.5.6: exclusive CPUs inside the world's
    container, core/workers.py). sport.toml declares no world size (world_size_problem)."""
    world_size_problem(d)
    n = world_vcpu(d, t)
    if t is not None:
        n += int(platform_seat_cpus(d, t) or 0)
    return n


def sim_memory(d, t) -> str:
    """The world container's memory: 8g, or the task's own `sim = { memory = ... }` (the 6-seat HSL
    team world was OOM-killed at 8 GB within 15 s of the start: ~100 processes, per seat its relays, camera and
    observation workers)."""
    return str((t.get("sim") or {}).get("memory") or "8g")


def sim_pids(d, t) -> int:
    """The world container's pids limit: 256, or the task's own `sim = { pids = ... }`."""
    return int((t.get("sim") or {}).get("pids") or 256)


def world_size_problem(d) -> None:
    """one world cap for every sport; a sport.toml sim_cpus (anywhere) or plan_cpus is refused."""
    name = d["sport"]["name"]
    srcs = [("[observation]", d.get("observation") or {})] + \
           [(f"[formats.{f}]", v) for f, v in (d.get("formats") or {}).items() if isinstance(v, dict)] + \
           [(f"[[tasks]] {x.get('format')} {x.get('track')}", x) for x in d.get("tasks") or []
            if isinstance(x, dict)] + \
           [(f"[[tasks]] {x.get('format')} {x.get('track')} observation", x.get("observation") or {})
            for x in d.get("tasks") or [] if isinstance(x, dict)]
    for where, src in srcs:
        for key in ("sim_cpus", "plan_cpus"):
            if isinstance(src, dict) and src.get(key) is not None:
                raise ValueError(f"{name}: {where} {key} = {src[key]}: the world container is the platform's one cap "
                                 "for every sport (core/machine.py): delete it; the sport's own minimum "
                                 "goes in [machine] min_world_vcpu")


MIN_WORLD_PLACEHOLDER = "VCPUMIN"      # sport.toml [machine] min_world_vcpu: not measured yet


def _by_task(v, d, t):
    """A [machine] value for a task: the value itself, or a table's "<format>.<track>", else "<format>", else
    `default` entry (None when none applies)."""
    if isinstance(v, dict) and not {"workers", "procs", "threads"} & set(v):
        return v.get(f"{t['format']}.{track(d, t)}", v.get(t["format"], v.get("default")))
    return v


def min_world(d, t) -> dict:
    """The task's declared minimum stable world (informational, for outside users, never the official
    setting): sport.toml [machine] min_world_vcpu (the minimum stable world measurement's fewest vCPU;
    "VCPUMIN" = not measured) and min_render ({workers, procs, threads}: RO_CAMERA_WORKERS, RO_CAMERA_PROCS,
    LP_NUM_THREADS at that minimum; absent for a world without player cameras).
    {"vcpu": n | None, "render": {...} | None, "status"}."""
    m = d.get("machine")
    name = d["sport"]["name"]
    if not isinstance(m, dict) or "min_world_vcpu" not in m:
        raise ValueError(f"{name}: sport.toml [machine] min_world_vcpu is missing (every sport declares its "
                         f"minimum stable world vCPU; {MIN_WORLD_PLACEHOLDER!r} until it is measured)")
    unknown = set(m) - {"min_world_vcpu", "min_render", "min_seat_vcpu", "format_size"}
    if unknown:                                    # format_size: a multi-seat format's own size
        raise ValueError(f"{name}: [machine]: unknown keys {sorted(unknown)} (the world's size is the platform's cap)")
    v = _by_task(m["min_world_vcpu"], d, t)
    if v is None or v == MIN_WORLD_PLACEHOLDER:
        return {"vcpu": None, "render": None, "status": "not_measured"}
    cap = int(core_machine().WORLD_VCPU)
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= cap:
        raise ValueError(f"{name}: [machine] min_world_vcpu for {t['format']} / {track(d, t)} is {v!r}: a whole "
                         f"number of vCPUs from 1 to the official world cap {cap}, or {MIN_WORLD_PLACEHOLDER!r}")
    r = _by_task(m.get("min_render"), d, t)
    if r is not None:
        if not isinstance(r, dict) or set(r) != {"workers", "procs", "threads"} or \
                not all(isinstance(x, int) and x >= 1 for x in r.values()):
            raise ValueError(f"{name}: [machine] min_render for {t['format']} / {track(d, t)} is {r!r}: "
                             "{workers, procs, threads}, each >= 1")
        r = {k: int(r[k]) for k in ("workers", "procs", "threads")}
    return {"vcpu": v, "render": r, "status": "measured"}


def min_seat(d, t) -> dict:
    """The task's declared minimum stable seat (informational, for outside users, never the
    official seat): sport.toml [machine] min_seat_vcpu ("<format>.<track>", "<track>" or default in a table), else
    framework/task/defaults.toml [seat.min_cpus] for the track. {"vcpu", "source"}."""
    tr = track(d, t)
    v = (d.get("machine") or {}).get("min_seat_vcpu")
    if isinstance(v, dict):
        v = v.get(f"{t['format']}.{tr}", v.get(tr, v.get("default")))
    src = "sport"
    if v is None:
        v, src = task_defaults.get(f"seat.min_cpus.{tr}"), "platform"
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= seat_cpus(d, t):
        raise ValueError(f"{d['sport']['name']}: min_seat_vcpu for {t['format']} / {tr} is {v!r}: a whole number of "
                         f"vCPUs from 1 to the official seat {seat_cpus(d, t)}")
    return {"vcpu": int(v), "source": src}


def machine(d, t) -> dict:
    """The match machine's vCPUs (one vCPU = one hardware thread), each part on its own (one cap for every
    sport, core/machine.py): the player seats (seat_cpus each: the track's budget), the world container (WORLD_VCPU,
    its fixed split: physics + referee, rendering, the Athlete seats' plan workers), the platform seat (core 0.5.6: a
    scripted opponent's program; its size the sport's measured one, else a player seat's: platform_seat_cpus), the
    system's vCPUs and the practice players' containers (one
    per seat whose practice offers one; vcpu_each = the vCPUs each adds to the machine: 0 for one pinned inside its
    seat's own vCPUs, [devworld.practice_player] resources cpuset = "seat", core 0.5.17, whose cpus is only a cap
    within the seat). The task's declared minimum stable world (min_world) rides along, for
    outside users. The TaskSpec's `machine` block records it all."""
    cm = core_machine()
    seats = d["formats"][t["format"]]["seats"]
    if untuned_team(d, t):                         # left blank (never tuned)
        return {"status": "not_set", "note": MACHINE_NOT_SET}
    pw, pc = plan_layout(d, t)
    split = cm.world_split(len(seats) if pw else 0)
    pp = has_sidecar(d, t) and offers_practice_player(d, t)
    ppr = practice_player_resources(d) if pp else {}
    m = {"unit": "vCPU", "unit_is": "one hardware thread (a logical CPU)",
         "seats": {"count": len(seats), "vcpu_each": seat_cpus(d, t),
                   "l3_domain": seat_cpus(d, t) == int(cm.VCPU_PER_L3_DOMAIN)},
         **({"format_size": format_size(d, t)} if format_size(d, t) else {}),
         "world": {"vcpu": world_vcpu(d, t), "physics_referee": split["physics_referee"],
                   "render": split["render"] + world_vcpu(d, t) - int(cm.WORLD_VCPU),
                   "plan": split["plan"], "plan_workers_per_seat": pw, "plan_vcpu_per_seat": split["plan_per_seat"]},
         "platform_seat": {"vcpu": int(platform_seat_cpus(d, t) or 0),
                           **({"basis": platform_seat_basis(d, t)} if platform_seat_cpus(d, t) else {}),
                           **({"by_level": platform_seat_by_level(d, t)} if platform_seat_by_level(d, t) else {})},
         "system": {"vcpu": int(cm.SYSTEM_VCPU)},
         "practice_players": {"count": len(seats) if pp else 0,
                              "vcpu_each": int(ppr["cpus"]) if pp and ppr.get("cpuset") != "seat" else 0},
         "machine_vcpu": int(cm.MACHINE_VCPU),
         "min_world": min_world(d, t), "min_seat": min_seat(d, t)}
    m["total_vcpu"] = sum(task_spec.machine_parts(m).values())
    m["fits"] = cm.fits([m["seats"]["vcpu_each"]] * len(seats), m["platform_seat"]["vcpu"],
                        m["practice_players"]["count"] * m["practice_players"]["vcpu_each"])
    if format_size(d, t):                          # X1 11-05: a format's own world size: the parts as they are
        m["fits"] = m["total_vcpu"] <= m["machine_vcpu"]
    if format_size(d, t) and len(seats) == 1 and int(resource(d, t).get("gpus") or 0):   # SOLOCARD 11-06
        half = half_slot_vcpu()
        m["mig_half_slot"] = {"vcpu": half, "fits": m["total_vcpu"] <= half, "rule": MACHINE_HALF_RULE}
    multi = task_defaults.get("machine.multi")
    if len(seats) > int(multi["seats_over"]):      # more than 2 player seats -> one 96-vCPU machine
        gpu = int(resource(d, t).get("gpus") or 0)
        m.update(machine_vcpu=int(multi["vcpu"]), machine_class=str(multi["gpu_class" if gpu else "class"]),
                 machine_rule=MACHINE_MULTI_RULE, fits=m["total_vcpu"] <= int(multi["vcpu"]))
        if gpu:                                    # one GPU half per seat on a 2-card machine
            halves = int(multi["gpu_halves"])
            if gpu * len(seats) > halves and multi.get("gpu_class_large"):   # the six seats
                halves = int(multi["gpu_halves_large"])                     # of the team duel: a 4-card machine
                m.update(machine_vcpu=int(multi["vcpu_large"]), machine_class=str(multi["gpu_class_large"]),
                         fits=m["total_vcpu"] <= int(multi["vcpu_large"]))
            m["gpu_halves"] = {"needed": gpu * len(seats), "machine": halves}
            m["fits"] = m["fits"] and gpu * len(seats) <= halves
    return {"status": "set", **m}


MACHINE_MULTI_RULE = ("formats with more than 2 player seats use one 96-vCPU machine (c4d-highcpu-96 class, "
                      "6 L3 domains x 16 vCPU; with GPU seats the g4-standard-96 class, 2 RTX PRO 6000 = 4 MIG "
                      "halves; more than 4 GPU seats the g4-standard-192 class, 4 cards = 8 halves); "
                      "every seat keeps its 16 vCPU, the world its 12; duels and single-seat "
                      "formats use the 48-vCPU machine")


def half_slot_vcpu() -> int:
    """SOLOCARD 11-06: one MIG half's slot on the official machine (24 vCPU): the seat one whole L3 domain, the world
    and the system half of the card's third domain (its cores split in two), so two single-seat matches share a card
    (core/machine.py: MACHINE_VCPU = 2 slots). Kept here, not in core/machine.py: the core's files are in every Task's
    runtime, the slot is the scheduler's (the evalops xcell half:K.J slot)."""
    cm = core_machine()
    return int(cm.VCPU_PER_L3_DOMAIN) + int(cm.VCPU_PER_L3_DOMAIN) // 2


MACHINE_HALF_RULE = ("a single-seat GPU format whose own size fits 24 vCPU runs on one MIG half's slot: its seat one "
                     "whole L3 domain of the card and that half, its world and the system half of the card's third "
                     "domain; two such matches share one card (g4-standard-48: 2, -96: 4, -192: 8)")


MACHINE_NOT_SET = ("not set (untuned): an Engineer team format with one seat per robot; no such match has been tuned, "
                   "so it has no machine and no GPU yet. Team play today is the coach format (one seat per "
                   "team)")


def untuned_team(d, t) -> bool:
    """A per-robot Engineer team task whose machine is still left blank: every per-robot team task but one
    whose [[tasks]] entry declares `per_robot_machine = true` (the Engineer team_match: three
    seats with one GPU half each on one 96-vCPU two-card machine)."""
    return per_robot_team(d, t) and not t.get("per_robot_machine")


def per_robot_team(d, t) -> bool:
    """An Engineer task whose format gives a side more than one seat (one seat per robot): its machine is left blank
    (never tuned; no GPU)."""
    f = d["formats"][t["format"]]
    sides = f.get("sides") or {x: x for x in f.get("seats", [])}
    return track(d, t) == "engineer" and any(list(sides.values()).count(v) > 1 for v in set(sides.values()))


TEAM_SPACE_ROOT = "/teamspace"       # the world's mount of every seat's team workspace copy (core/teamspace.py)


def team_space(d, t) -> str | None:
    """The seat path of the team workspace (core 0.5.30, sport.toml [team_space] path, e.g. "/team") when the task's
    format gives a side more than one seat and the task's track is listed ([team_space] tracks), else None. Each seat
    mounts its own volume there; the world syncs the copies of a side until the kick-off and again in every review
    window (core 0.5.33; core/teamspace.py)."""
    ts_decl = d.get("team_space")
    if not isinstance(ts_decl, dict) or not ts_decl.get("path"):
        return None
    if ts_decl.get("tracks") and track(d, t) not in ts_decl["tracks"]:
        return None
    if ts_decl.get("formats") and t["format"] not in ts_decl["formats"]:
        return None
    f = d["formats"][t["format"]]
    sides = f.get("sides") or {x: x for x in f.get("seats", [])}
    if not any(list(sides.values()).count(v) > 1 for v in set(sides.values())):
        return None
    path = str(ts_decl["path"])
    if not path.startswith("/") or path.rstrip("/") in ("", "/app", "/app/output", "/opt", "/tmp", "/home"):
        raise ValueError(f"{d['sport']['name']}: [team_space] path = {path!r}: an absolute folder of its own")
    return path.rstrip("/")


def team_space_seats(d, t) -> list:
    """The seats with a team workspace copy: the seats of every side with more than one seat."""
    f = d["formats"][t["format"]]
    sides = f.get("sides") or {x: x for x in f.get("seats", [])}
    vals = list(sides.values())
    return [s for s in f["seats"] if vals.count(sides[s]) > 1]


def machine_line(m: dict) -> str:
    """One line of a task's machine: its parts, the total and the declared minimum world (tools/generate.py prints it
    for every task written)."""
    if m.get("status") == "not_set":
        return m["note"]
    w = m["world"]
    parts = [f"{m['seats']['count']} seat(s) x {m['seats']['vcpu_each']}",
             f"world {w['vcpu']} (physics+referee {w['physics_referee']}, render {w['render']}, plan {w['plan']})",
             f"platform seat {m['platform_seat']['vcpu']}", f"system {m['system']['vcpu']}"]
    if m["practice_players"]["count"] and m["practice_players"]["vcpu_each"]:
        parts.append(f"practice players {m['practice_players']['count']} x {m['practice_players']['vcpu_each']}")
    elif m["practice_players"]["count"]:                # cpuset "seat": inside the seats' vCPUs, nothing extra
        parts.append(f"practice players {m['practice_players']['count']} (inside their seats)")
    mw = m["min_world"]
    low = (f"min world {mw['vcpu']}" + (f" (K{mw['render']['workers']} P{mw['render']['procs']} "
                                        f"LP{mw['render']['threads']})" if mw["render"] else "")
           if mw["vcpu"] else "min world not measured")
    return (" + ".join(parts) + f" = {m['total_vcpu']} vCPU of {m['machine_vcpu']}"
            + (f" ({m['machine_class']}, more than 2 player seats)" if m.get("machine_class") else "")
            + ("" if m["fits"] else " (DOES NOT FIT)")
            + (f"; one MIG half's slot {m['mig_half_slot']['vcpu']}: "
               + ("fits" if m["mig_half_slot"]["fits"] else "DOES NOT FIT") if m.get("mig_half_slot") else "")
            + f"; {low}; min seat {m['min_seat']['vcpu']}")


def _task_obs(d, t, key):
    """A world setting of a task: its [[tasks]] entry's own (or its `observation` table's), else [formats.<f>], else
    [observation]; None when none declares it."""
    for src in (t, t.get("observation") or {}, (d.get("formats", {}).get(t.get("format"), {}) or {}),
                d.get("observation", {}) or {}):
        if isinstance(src, dict) and src.get(key) is not None:
            return src[key]
    return None


def plan_layout(d, t) -> tuple[int, int]:
    """core 0.5.6: (plan workers per seat, CPUs per seat) of the task's platform skill planning: sport.toml
    plan_workers (like render_workers; [[tasks]], [formats.<f>] or [observation]); the CPUs per seat are the official
    split's (core/machine.py PLAN_VCPU_PER_SEAT, inside the world container); the Engineer track has none (0, 0), nor a
    sport that declares none (a layer without a planner: 0)."""
    if track(d, t) != "athlete":
        return 0, 0
    w = int(_task_obs(d, t, "plan_workers") or 0)
    if w <= 0:
        return 0, 0
    return w, int(core_machine().PLAN_VCPU_PER_SEAT)


def platform_seat_cpus(d, t) -> int | None:
    """core 0.5.6 (core/platform_seat.py): the CPUs of the task's platform seat (its scripted opponent's program), None
    without one. A sport declares them from a measurement (sport.toml [platform_seat] cpus, with `measured`
    naming the measurement: at most a player seat's size); a sport that has not measured keeps the track's seat size
    (core/platform_seat.py TRACK_CPUS = seat_cpus). core 0.5.13 (PLATCPU): [platform_seat] level_cpus =
    {"L" = N} sizes a level of its own (also measured); the task is sized for the largest of the levels its format
    names (core/platform_seat.cpus_for), a run of another level sizes its own (TaskSpec machine.platform_seat.by_level;
    tools/pool_alloc.py alloc --platform N)."""
    n = core_platform_seat().cpus_for(d, t["format"], track(d, t))
    if n is None:
        return None
    ps = d.get("platform_seat") or {}
    name = d["sport"]["name"]
    sizes = ([("cpus", ps["cpus"])] if ps.get("cpus") is not None else []) + \
        [(f"level_cpus.{k}", v) for k, v in (ps.get("level_cpus") or {}).items()]
    if ps.get("level_cpus") is not None and not isinstance(ps["level_cpus"], dict):
        raise ValueError(f"{name}: [platform_seat] level_cpus must be a table {{\"L\" = N}}")
    for k in (ps.get("level_cpus") or {}):
        if not str(k).isdigit():
            raise ValueError(f"{name}: [platform_seat] level_cpus key {k!r}: a level number")
    for key, v in sizes:
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= seat_cpus(d, t):
            raise ValueError(f"{name}: [platform_seat] {key} = {v!r}: a whole number of vCPUs from 1 to a "
                             f"player seat's size ({seat_cpus(d, t)} on the {track(d, t)} track)")
        if not str(ps.get("measured") or "").strip():
            raise ValueError(f"{name}: [platform_seat] {key} = {v} needs `measured` (where the measurement is: "
                             "the program's time per step and its late replies at this size); without a "
                             "measurement leave cpus out (the track's seat size)")
    return int(n)


def platform_seat_by_level(d, t) -> dict:
    """core 0.5.13: {level (str): vCPUs} of the levels with a size of their own (sport.toml [platform_seat]
    level_cpus) that differs from the task's (TaskSpec machine.platform_seat.by_level), {} without them."""
    n = platform_seat_cpus(d, t)
    if not n:
        return {}
    by = core_platform_seat().level_cpus(core_platform_seat().declared(d, t["format"]))
    return {str(k): int(v) for k, v in sorted(by.items()) if int(v) != int(n)}


def platform_seat_basis(d, t) -> str | None:
    """Where the task's platform seat size comes from (TaskSpec machine.platform_seat.basis): the sport's measurement
    ([platform_seat] measured) or the track's seat size (not measured); None without a platform seat."""
    if not platform_seat_cpus(d, t):
        return None
    ps = d.get("platform_seat") or {}
    if ps.get("cpus") is not None:
        return "measured: " + " ".join(str(ps["measured"]).split())
    return f"the {track(d, t)} track's seat size (not measured)"


def compose(d, t) -> str:
    fmt = d["formats"][t["format"]]
    seats = fmt["seats"]
    single = len(seats) == 1
    env = {k: json.dumps(v) for k, v in sim_env(d, t).items()}
    nets = ["default"] + (["play"] if single else [f"net_{s.lower()}" for s in seats])
    lines = ["# Generated by tools/generate.py from the sport's sport.toml (do not edit). The sim sidecar runs the",
             "# v0.2 core (one metering proxy per seat on 18090 + i; the model credentials live only here); each seat",
             "# shares a network only with sim (internal: no internet), plus egress while Harbor installs its agent.",
             "# Anti-cheat (audit 2026-10-08): the seat networks run with an isolated gateway (no route to the host's",
             "# services), seats and sim drop NET_RAW (no raw sockets, no SO_MARK) and sim does not forward packets.",
             "services:", "  main:", "    depends_on: [sim]"]
    if single:
        lines.append("    volumes: [agent_output:/app/output]")
    command = "python3 /srv/core/launch.py"
    il = inloop(d, t)
    lines += ["  sim:", f"    image: {official_image(d)}   # {d['sport']['image']} (tools/images/digests.json)"]
    if il is not None:
        lines.append(f"    depends_on: [{', '.join(f'skill_{s.lower()}' for s in seats)}]")
    lines += ["    volumes:", "      - ./sim:/srv:ro"]
    gated = devworld_gated(d, t)
    if gated:                                       # devworld_access = preparation: the gate (core/practice.py)
        lines.append(f"      - {GATE_VOLUME}:{DEVWORLD_GATE.rsplit('/', 1)[0]}")
        env["RO_DEVWORLD_GATE"] = json.dumps(DEVWORLD_GATE)
    if lend_share(d, t):                            # X1RT 11-03 (core/lend.py): the practice services to ask back
        env["RO_LEND_PRACTICE"] = json.dumps(",".join(
            f"{s}=http://{'practice' if single else 'practice_' + s.lower()}:8100" for s in seats))
    if il is not None:
        lines += [f"      - skillipc_{s.lower()}_trusted:/skillipc/{s}" for s in seats]
    tsp = team_space(d, t)                          # core 0.5.30: every seat's team workspace copy, synced by the world
    ts_seats = team_space_seats(d, t) if tsp else []
    lines += [f"      - team_{s.lower()}:{TEAM_SPACE_ROOT}/{s}" for s in ts_seats]
    lines += ["    working_dir: /srv", f"    command: {command}",
              *pool_lines(d, t, "sim", "", [f"    cpus: {sim_cpus(d, t)}", f"    mem_limit: {sim_memory(d, t)}",
                                            f"    pids_limit: {sim_pids(d, t)}"]),
              "    cap_drop: [NET_RAW]", "    sysctls:", '      net.ipv4.ip_forward: "0"',
              f"    networks: [{', '.join(nets)}]", "    environment:"]
    lines += [f"      {k}: {v}" for k, v in env.items()]
    lines += [f"      {k}: null" for k in FLOAT_ENV]          # the Runner's float mode, passed through when set
    sim_url = core_taskspec().ENV["SIM_URL"].default    # the seat's match address (the compose service `sim`)
    for s in seats:
        name = "player" if single else f"seat_{s.lower()}"
        lines += [f"  {name}:", "    build:", f"      context: {'.' if single else './seat'}", "    depends_on: [sim]",
                  '    command: ["sh", "-c", "sleep infinity"]',
                  *pool_lines(d, t, "player", s, [f"    cpus: {seat_cpus(d, t)}", "    mem_limit: 4g",
                                                   "    pids_limit: 128"]),
                  "    cap_drop: [NET_RAW]", '    security_opt: ["no-new-privileges:true"]']
        if single:
            lines += ["    volumes: [agent_output:/app/output]", "    networks: [play, egress]"]
        else:
            vols = ([f"output_{s.lower()}:/app/output"] if il is not None else []) + \
                ([f"team_{s.lower()}:{tsp}"] if s in ts_seats else [])   # its own team workspace copy (core 0.5.30)
            if vols:                                # the seat's output (read by its skill container), its team copy
                lines.append(f"    volumes: [{', '.join(vols)}]")
            lines += [f"    networks: [net_{s.lower()}, egress_{s.lower()}]"]
        lines += ["    environment:", f"      SEAT: {s}",
                  f"      SIM_URL: {json.dumps(sim_url)}",     # the match service, as `game` and ro_client reach it:
                                                               # a program reads it from $SIM_URL (core/taskspec.py ENV)
                  f'      RO_AGENT_SHELLS: "${{RO_AGENT_SHELLS_{s}:-}}"']   # the harness's shell markers (core/client.py;
                                                                             # the runner: players/adapters.toml)
    if il is not None:
        lines += skill_gen.skill_services(d, il, seats, single, t, pool_lines)
    lines += practice_services(d, t, seats, single)
    lines.append("networks:")
    isolated = ["    driver_opts:", "      com.docker.network.bridge.gateway_mode_ipv4: isolated"]
    ipc = [f"  skillipc_{s.lower()}_trusted: {{}}" for s in seats] if il is not None else []
    ipc += [f"  {GATE_VOLUME}: {{}}"] if gated else []
    pp_nets = (["practice_player_net"] if single else [f"practice_player_net_{s.lower()}" for s in seats]) if offers_practice_player(d, t) else []
    pp_lines = [line for n in pp_nets for line in (f"  {n}:", "    internal: true", *isolated)]
    if single:
        lines += ["  play:", "    internal: true", *isolated, *pp_lines, "  egress: {}", "volumes:",
                  "  agent_output: {}", *ipc]
    else:
        lines += [line for s in seats for line in (f"  net_{s.lower()}:", "    internal: true", *isolated)]
        lines += pp_lines
        lines += [f"  egress_{s.lower()}: {{}}" for s in seats]
        if il is not None or gated or ts_seats:
            lines += ["volumes:", *([f"  output_{s.lower()}: {{}}" for s in seats] if il is not None else []), *ipc,
                      *[f"  team_{s.lower()}: {{}}" for s in ts_seats]]
    return "\n".join(lines) + "\n"


def task_toml(d, t, tid, taskspec_lines: str = "") -> str:
    seats = d["formats"][t["format"]]["seats"]
    single = len(seats) == 1
    arts = ['"/app/output/"']
    if not single:                                 # every seat's own /app/output (its program, logs, notes): one
        arts += [f'{{ source = "/app/output/", service = "seat_{s.lower()}", destination = "seats/{s}/app/output" }}'
                 for s in seats]                   # entry per seat service, to its own place (Harbor destination)
    arts += [f'{{ source = "/data/{f}", service = "sim" }}' for f in
                                 ("final.json", "episode.jsonl", "replay_check.json", "replay.mp4", "video.json",
                                  "broadcast.jsonl")]
    for s in seats:
        arts += [f'{{ source = "/data/think_usage_{s}.json", service = "sim" }}',
                 f'{{ source = "/data/think_calls_{s}.jsonl", service = "sim" }}']
    if inloop(d, t) is not None:                   # every call of the skill in the loop (framework/skilleval/inloop.py)
        arts += skill_gen.artifacts(seats)
    port = 18090
    seat_rows = "".join(
        f'\n[[seats]]\nname = "{s}"\nservice = "{"player" if single else "seat_" + s.lower()}"\n'
        f'agent_kwargs = {{ think_proxy_url = "http://sim:{port + i}/v1" }}\n'
        f'setup_networks = ["{"egress" if single else "egress_" + s.lower()}"]\n' for i, s in enumerate(seats))
    collect, collect_timeout = verifier_collect(d, t)
    desc = (f"{d['sport']['title']}, PROGRAM PLAY, {t['format']}, action level {t.get('action_level', 'high')} "
            f"({PROTOCOLS[d['sport']['protocol']]}): {d['sport']['summary']}. Generated from sports/"
            f"{d['sport']['name']}/sport.toml by tools/generate.py on the v0.2 core.")
    return f"""schema_version = "1.3"
artifacts = [
  {(','.join(chr(10) + '  ' + a for a in arts)).strip()},
]

[task]
name = "robot-coding-bench/{tid}"
description = {json.dumps(desc)}
authors = [{{ name = "Embodied Olympics" }}]
keywords = ["program-play", "{d['sport']['name']}", "sports", "{d['sport']['protocol']}", "vision", "roboolympics-v0.2"]

[metadata]
revision = "{d['sport']['revision']}"
author_name = "Embodied Olympics"
category = "{d['sport'].get('category', 'robotics-sports-arena')}"
task_type = "trajectory"
simulator = "{d['sport']['physics']}"
robot = "{robot_name(d)}"{robot_configuration(d)}
family = "{d['sport']['name']}_{t['format']}"
mode = "standard"
protocol = "{PROTOCOLS[d['sport']['protocol']]}"
play = "{t.get('play', 'program')}"
action_level = "{t.get('action_level', 'high')}"
oracle = "full"
oracle_evidence = "solution/: the sport's reference player (camera images and /spec only); tools/check runs it live and it wins the default configuration"
parameters = "{'RCB_SEED' if single else 'DUEL_SEED, FIRST_PLAYER'}, RO_RENDERER (the players' image renderer)"
expert_time_estimate_hours = 0.5{skill_lines(d, t)}{access_line(d, t)}
{taskspec_lines}{seat_rows}
[verifier]
timeout_sec = 900.0
environment_mode = "separate"
network_mode = "no-network"

[[verifier.collect]]
service = "sim"
command = "{collect}"
timeout_sec = {collect_timeout}

[agent]
timeout_sec = {agent_timeout(t)}.0
user = "{SEAT_USER}"

[environment]
build_timeout_sec = 1200.0
cpus = 1
memory_mb = 1024
"""


# core 0.5.3: the seat's `game` command is a short launcher of ro_game (core/game.py with the task's
# shortcuts and the seat settings' defaults filled in), and the client modules are compiled once in the image (the seat
# user cannot write site-packages: before, every call compiled game, ro_client and ro_taskspec again). The launcher
# runs the image's interpreter with -S (no site: ~3-5 ms of a call) and adds the client modules' directory itself.
SEAT_PYTHON, SEAT_SITE = "/usr/local/bin/python3", "/usr/local/lib/python3.12/site-packages"     # PY_IMAGE's
GAME_LAUNCHER = (                         # @PYTHON@, @SITE@: game_launcher()
    "#!@PYTHON@ -S\n"
    '"""game - your seat in the match (`game` alone lists the commands). The command is ro_game (core/game.py),\n'
    'compiled in the image; -S: no site at the start, its directory is added here."""\n'
    "import sys\n\nsys.path.append('@SITE@')\nfrom ro_game import main  # noqa: E402\n\nmain(sys.argv[1:])\n")


def game_launcher(python: str = SEAT_PYTHON, site: str = SEAT_SITE) -> str:
    return GAME_LAUNCHER.replace("@PYTHON@", python).replace("@SITE@", site)


GAME_COMPILE = (f"RUN python3 -m compileall -q {SEAT_SITE}/ro_game.py {SEAT_SITE}/ro_client.py "
                f"{SEAT_SITE}/ro_taskspec.py\n")


def seat_env_literal() -> str:
    """core/game.py SEAT_ENV: the declared defaults of the seat's settings (core/taskspec.py seat_defaults), as JSON
    inside the source's single quotes."""
    from core import taskspec
    text = json.dumps(taskspec.seat_defaults(), sort_keys=True)
    if "'" in text or "\\" in text:
        raise ValueError(f"a seat default does not fit core/game.py SEAT_ENV: {text}")
    return text


def seat_layers(src: Path, d, t, player: Path) -> str:
    """The player image's extra layers ([seat], [seat.<level>]); "" if there are none."""
    ex, out = seat_extras(d, t), []
    for dst, rel in sorted(ex["files"].items()):
        ctx = Path("seat_files") / dst.lstrip("/")
        (player / ctx).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (src / rel).is_dir() else shutil.copy2)(src / rel, player / ctx)
        out.append(f"COPY {ctx.as_posix()} {dst}\n")
    if ex["pip"]:
        out.append(f"RUN pip install --no-cache-dir -c /opt/client-requirements.txt {' '.join(ex['pip'])} && pip check\n")
    out += [f"RUN {cmd}\n" for cmd in ex["run"]]
    if ex["train_kit"] is not None:                # the GPU training kit (train_kit())
        out.append("# the GPU training kit (docs/gpu_training_kit.md): /opt/train and the kit's code\n")
        lib = REPO / "bodies"
        for f in KIT_LIB:
            dst = f"/opt/robot/lib/bodies/{f}"
            if dst not in ex["files"]:
                ctx = Path("seat_files") / dst.lstrip("/")
                (player / ctx).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lib / f, player / ctx)
                out.append(f"COPY {ctx.as_posix()} {dst}\n")
        for f in KIT_CODE:
            ctx = Path("seat_files") / "opt/robot/lib/bodies/gpu" / f
            (player / ctx).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lib / "gpu" / f, player / ctx)
            out.append(f"COPY {ctx.as_posix()} /opt/robot/lib/bodies/gpu/{f}\n")
        # /opt/train itself comes with the image's base (seat_base(): FROM eai-train-base)
        out.append('ENV WARP_CACHE_PATH="/tmp/warp-cache" GIT_PYTHON_REFRESH="quiet"\n')
        out.append("RUN /opt/train/bin/python /opt/train/kitcheck.py && cd /opt/robot/lib && /opt/train/bin/python -c "
                   "\"import bodies.gpu.twin, bodies.gpu.rl, bodies.gpu.mjlab_compat, bodies.servo\"\n")
    if out:
        out.insert(0, f"# sport.toml [seat] / [seat.{t.get('action_level', 'high')}]: the "
                   "player image's extras for this task\n")
    return "".join(out)


def _conventions():
    """tools/task_conventions.py (README, task.toml and tests/test.sh in the protocol v1.0 layout)."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "task_conventions.py"
    spec = importlib.util.spec_from_file_location("task_conventions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KEPT_MARK = "KEPT_OLD_TASK"                  # a staging directory that holds a Task the writer could not put back
STALE_STAGING_S = 3600                       # a writer's staging directory this old is a killed writer's leftover


def _sweep_staging(base: Path, tid: str) -> None:
    """Remove the leftovers of killed writers of Task `tid` (each a full package): its staging directories older
    than STALE_STAGING_S, never one marked KEPT_MARK. Called under the Task's lock."""
    import time  # noqa: PLC0415
    now = time.time()
    for d in Path(base).glob(f"{tid}-*"):
        try:
            if d.is_dir() and not (d / KEPT_MARK).exists() and now - d.stat().st_mtime > STALE_STAGING_S:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            continue


def _staging_base(root: Path) -> Path:
    """Where write_task builds: outside the Tasks' directory, so no lister of it ever sees a half-built Task or a
    leftover. build/.staging for a directory in this repository (tasks/, build/tasks/), else a sibling dot-directory
    of ROOT (.<name>.staging); on ROOT's file system (a rename into place needs it), else the sibling."""
    root = Path(root).resolve()
    sib = root.parent / f".{root.name}.staging"
    try:
        root.relative_to(REPO.resolve())
    except ValueError:
        return sib
    base = REPO / "build" / ".staging"
    try:
        base.mkdir(parents=True, exist_ok=True)
        if base.stat().st_dev == root.stat().st_dev:
            return base
    except OSError:
        pass
    return sib


def _exchange(a: Path, b: Path) -> bool:
    """Swap two paths atomically (Linux renameat2 RENAME_EXCHANGE). False where the platform or file system has no
    exchange (the caller falls back); any other failure raises."""
    import ctypes  # noqa: PLC0415
    import errno  # noqa: PLC0415
    import os  # noqa: PLC0415
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return False
    at_fdcwd, rename_exchange = -100, 2
    if fn(at_fdcwd, os.fsencode(str(a)), at_fdcwd, os.fsencode(str(b)), rename_exchange) == 0:
        return True
    e = ctypes.get_errno()
    if e in (errno.ENOSYS, errno.EINVAL, getattr(errno, "ENOTSUP", -1), getattr(errno, "EOPNOTSUPP", -1)):
        return False
    raise OSError(e, os.strerror(e), str(b))


def _lock(path: Path):
    """An exclusive lock on PATH (created as needed), held by the returned open file. The lock file is removed by
    _unlock while held; a waiter that then gets the lock of the removed file sees it is no longer at PATH and locks
    the new one (so two writers never both hold "the" lock)."""
    import fcntl  # noqa: PLC0415
    import os  # noqa: PLC0415
    while True:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            f = open(path, "a+")
        except FileNotFoundError:          # the base removed in between: make it again
            continue
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if os.stat(path).st_ino == os.fstat(f.fileno()).st_ino:
                return f
        except FileNotFoundError:
            pass
        f.close()                          # the file we locked was removed by its previous holder: again


def _unlock(f, path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    f.close()


class ReleaseChanged(RuntimeError):
    """write_task(expect=...): the generator writes other frozen files than the committed ones; nothing replaced."""

    def __init__(self, tid: str, changed: list[str]):
        super().__init__(f"{tid}: the generator writes another release than the committed one ({', '.join(changed)}); "
                         "the committed Task is left as it is")
        self.changed = changed


def _in_place(out: Path, want: dict) -> bool:
    """The Task at OUT holds exactly the frozen files just built (WANT: name -> bytes)."""
    try:
        return all((out / f).read_bytes() == b for f, b in want.items())
    except OSError:
        return False


def write_task(sport: str, tid: str, t: dict, root: Path, expect: dict | None = None) -> Path:
    """Write Task `tid` into root/tid. It is built in a staging directory outside ROOT (_staging_base: build/.staging
    in this repository) and put in place only when complete, under a per-Task lock beside the staging directory
    (<base>/<tid>.lock, shared by every writer whatever its TMPDIR; removed when the write ends).

    EXPECT (name -> bytes of the committed frozen files): the built files are compared with it BEFORE anything is
    replaced; any difference raises ReleaseChanged and leaves the committed Task untouched. An existing Task is
    replaced atomically (renameat2 exchange: a reader sees the old or the new Task, never none); where the platform
    has no exchange the old Task is moved aside into the staging directory first. The old Task is removed only after
    the new one is verified in place (its frozen files read back); otherwise the old one is put back. When even that
    fails, the staging directory is kept and the error names where the old Task is: it is never deleted. ROOT never
    holds anything of the writer's; listers of ROOT ignore dot-entries (framework/task/listing.py)."""
    import os  # noqa: PLC0415
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = root / tid
    base = _staging_base(root)
    lock_p = base / f"{tid}.{hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:12]}.lock"
    lk = _lock(lock_p)
    keep = False
    try:
        _sweep_staging(base, tid)
        stage_root = Path(tempfile.mkdtemp(prefix=f"{tid}-", dir=base))
        try:
            built = _write_task_into(sport, tid, t, stage_root / tid)
            want = {f: (built / f).read_bytes() for f in TASK_FILES if (built / f).is_file()}
            if expect:
                changed = sorted(f for f, b in expect.items() if want.get(f) != b)
                if changed:
                    raise ReleaseChanged(tid, changed)
            if not out.exists():
                os.rename(built, out)
                if not _in_place(out, want):
                    raise OSError(f"{out}: the new Task does not read back as written")
            elif _exchange(built, out):                # BUILT now holds the old Task
                keep = True                            # kept on every path until the new Task reads back or the old
                if not _in_place(out, want):           # one is back in place
                    try:
                        back = _exchange(built, out)
                    except OSError as e:
                        back, why = False, f" ({e})"
                    else:
                        why = ""
                    if not back:
                        raise OSError(f"{tid}: the new Task did not read back in place and the old one could not be "
                                      f"swapped back{why}: the old Task is kept at {built}; move it to {out}")
                    keep = False
                    raise OSError(f"{tid}: the new Task did not read back in place; the old one is back")
                keep = False
            else:
                aside = stage_root / ".old"
                os.rename(out, aside)
                try:
                    os.rename(built, out)
                    if not _in_place(out, want):
                        raise OSError(f"{out}: the new Task does not read back as written")
                except BaseException:
                    try:
                        if out.exists():
                            os.rename(out, stage_root / ".new-failed")
                        os.rename(aside, out)            # the old Task back in place
                    except BaseException as e2:
                        keep = True
                        raise OSError(f"{tid}: the new Task could not be put in place and the old one could not be "
                                      f"moved back ({e2}): the old Task is kept at {aside}; move it to {out}") from None
                    raise
        finally:
            if not keep:
                shutil.rmtree(stage_root, ignore_errors=True)
            else:                                    # the old Task is in it: never swept as a leftover
                try:
                    (stage_root / KEPT_MARK).write_text(f"{tid}: the old Task is kept here; move it back to {out}\n")
                except OSError:
                    pass
    finally:
        _unlock(lk, lock_p)
        try:
            base.rmdir()                             # gone when no writer uses it
        except OSError:
            pass
    return out


def _write_task_into(sport: str, tid: str, t: dict, out: Path) -> Path:
    """write_task's body: the Task's files and package into `out` (a fresh directory named tid)."""
    d = task_decl(sportlib.decl(sport), t)
    request_max_kib(d)                             # core 0.5.20: refuse a [limits] declaration the core refuses
    src = sportlib.SPORTS / sport
    if out.exists():
        shutil.rmtree(out)
    env = out / "environment"
    sportlib.assemble_sim(sport, env / "sim")
    spec = taskspec(d, t, tid)
    v1 = task_v1(d, t, tid)                        # the Task's TaskSpec v1 (taskspec.json at the task's root)
    runtime = v1["ts"] if RUNTIME_TASKSPEC == "eo-taskspec/1" else spec
    if runtime is spec and t.get("observation"):   # core 0.5.5: a [[tasks]] entry's own cameras (e.g. one track's
        spec["sensors"] = v1["ts"]["sensors"]      # every-step camera at x1) reach the world: ro-taskspec/1 sensors
    sha = write_taskspec(out, runtime)             # environment/sim/taskspec.json = tests/taskspec.json (core/taskspec.py)
    seats = d["formats"][t["format"]]["seats"]
    single = len(seats) == 1
    player = env if single else env / "seat"
    player.mkdir(parents=True, exist_ok=True)
    cli = shortcuts_of(d, t)
    game = (REPO / "core" / "game.py").read_text()
    game = game.replace("@@COMMANDS@@", json.dumps({k: [k, *v] for k, v in cli.items()}))
    game = game.replace("@@SHORTCUTS@@", "\n".join(f"  game {k} {' '.join(x.upper() for x in v)}" for k, v in
                                                   cli.items()) or "  (none)")
    (player / "ro_game.py").write_text(game.replace("@@SEAT_ENV@@", seat_env_literal()))
    (player / "game").write_text(game_launcher())   # core 0.5.3: the command is ro_game, compiled in the image
    (player / "game").chmod(0o755)
    shutil.copy2(REPO / "core" / "client.py", player / "ro_client.py")    # the platform's client module (import ro_client)
    shutil.copy2(REPO / "core" / "taskspec.py", player / "ro_taskspec.py")   # its settings reader (core 0.4.0)
    shutil.copy2(PINS, player / "client-requirements.txt")
    natives = seat_natives(d)
    if natives:                                    # the build stage's sources (SEAT_NATIVE_STAGE)
        (player / "natives").mkdir(exist_ok=True)
        for f in ("fastdec.c", "build.py"):
            shutil.copy2(REPO / "core" / "native" / f, player / "natives" / f)
    (player / "Dockerfile").write_text(
        (SEAT_NATIVE_STAGE if natives else "") +
        "# The player's container: no simulator, only Python with the standard client pins, the generic `game`\n"
        "# command of the core (core/game.py, the sport's shortcuts filled in by tools/generate.py), the rules\n"
        "# (RULES.md, `game rules`) and the task's public list (toolkit, practice sandbox); it runs as the non-root\n"
        f"# user {SEAT_USER} (gen-2, design review D5).\n"
        f"FROM {seat_base(d, t)}\nCOPY client-requirements.txt /opt/client-requirements.txt\n"
        "RUN pip install --no-cache-dir -r /opt/client-requirements.txt\nCOPY game /usr/local/bin/game\n"
        "COPY ro_client.py /usr/local/lib/python3.12/site-packages/ro_client.py\n"
        "COPY RULES.md /opt/rules/RULES.md\n"
        "COPY ro_taskspec.py /usr/local/lib/python3.12/site-packages/ro_taskspec.py\n"
        "COPY ro_game.py /usr/local/lib/python3.12/site-packages/ro_game.py\n" + GAME_COMPILE +
        (SEAT_NATIVE_COPY if natives else "") +
        "RUN chmod +x /usr/local/bin/game && mkdir -p /app/output\n" + seat_layers(src, d, t, player) +
        (sandbox_layers(d, t) if pkg_open(d, t) else "") + blas_threads_line(d, t) + f"ENV SEAT={seats[0]}\n"
        f"RUN useradd -m -u {SEAT_UID} -U -s /bin/bash {SEAT_USER} && chown -R {SEAT_USER}:{SEAT_USER} /app\n"
        f"USER {SEAT_USER}\n" + (sandbox_smoke(d, t) if pkg_open(d, t) else "") + "WORKDIR /app\n")
    tree = practice_tree_rel(d, t)
    if tree is not None:                           # the practice tree: the seat's sandbox and the sidecar's mount
        keep = seat_weights(d, t) if pkg_open(d, t) else None
        skill_sha = seat_skill_code(d) if keep is not None else None
        if keep is not None and seat_policies(d, t) is not None:   # the listed policies stay, the others never
            listed, other = policy_shas(d, t)
            keep, skill_sha = (keep - other) | listed, skill_sha | other
        sandbox_tree(d, env / "sim", env / tree, keep_weights=keep, skill_sha=skill_sha)
        practice_readme(d, t, env / tree)
    world_tree = sidecar_tree_rel(d, t)
    if world_tree is not None and world_tree != tree:   # weights isolation: the sidecar's full tree, never the seat's
        sandbox_tree(d, env / "sim", env / world_tree)
    if offers_practice_player(d, t):                           # the practice player's container mount (never the seat's)
        practice_player_tree(d, env / "practice_player", t)
    if pkg_open(d, t):
        (player / "ro_practice.py").write_text(RO_PRACTICE)
    if not single:
        (env / "Dockerfile").write_text("# `main` idles in this multi-seat task: the players run in the seat "
                                        f"containers (docker-compose.yaml).\nFROM {PY_IMAGE}\nWORKDIR /app\n")
    (env / "docker-compose.yaml").write_text(compose(d, t))
    il = inloop(d, t)
    if il is not None:
        skill_gen.skill_context(d, t, src, env / "skill", seat_extras)
    tests = out / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    # the verifier: tests/grade.py runs the Judge (framework/judge, copied as tests/eo_judge/ with core/seeds.py)
    shutil.copy2(REPO / "framework" / "judge" / "verifier_entry.py", tests / "grade.py")
    shutil.copytree(REPO / "framework" / "judge", tests / "eo_judge",
                    ignore=shutil.ignore_patterns("tests", "schema", "__pycache__", "verifier_entry.py", "cli.py",
                                                  "compare.py", "__main__.py"))
    shutil.copy2(REPO / "core" / "seeds.py", tests / "eo_judge" / "seeds.py")
    shutil.copy2(src / d["sport"].get("grade", "grade.py"), tests / "sport_grade.py")
    shutil.copy2(REPO / "players" / "nocode" / "nocode_audit.py", tests / "nocode_audit.py")
    contract = {"sport": d["sport"]["name"], "protocol": d["sport"]["protocol"], "task": tid, "format": t["format"],
                "formats": d["formats"], "official": official(d)}
    if d.get("score"):
        contract["score"] = d["score"]
    (tests / "contract.json").write_text(json.dumps(contract, indent=1, sort_keys=True) + "\n")
    (tests / "test.sh").write_text("#!/bin/bash\n# Verifier (separate sandbox): the sim sidecar's artifacts were "
                                   "uploaded to /data by Harbor.\nmkdir -p /logs/verifier\nrm -rf /logs/verifier/*\n"
                                   "python /tests/grade.py 2> /logs/verifier/grade.log\n")
    (tests / "test.sh").chmod(0o755)
    (tests / "Dockerfile").write_text(
        "# Separate verifier sandbox: grades the sim service's artifacts; needs nothing but Python.\n"
        f"FROM {PY_IMAGE}\nCOPY test.sh /tests/test.sh\nCOPY grade.py /tests/grade.py\n"
        "COPY eo_judge /tests/eo_judge\nCOPY sport_grade.py /tests/sport_grade.py\n"
        "COPY contract.json /tests/contract.json\nCOPY nocode_audit.py /tests/nocode_audit.py\n"
        "COPY taskspec.json /tests/taskspec.json\nRUN chmod +x /tests/test.sh\n")
    sol = out / "solution"
    sol.mkdir()
    ref = il["reference_class"] if il is not None else d.get("players", {}).get("reference_class",
                                                                                  "builtin_players:Reference")
    opened = open_control(d, t)
    if opened:                                     # open control: the low task's own oracle (our reference program)
        ref = d["modes"]["low"].get("oracle_class") or d.get("players", {}).get("reference_class",
                                                                                 "builtin_players:Reference")
    mod = ref.split(":")[0]
    ppd = sportlib.practice_player_dir(d)          # an oracle that is also the sport's practice player lives in its
    msrc = src / f"{mod}.py"                       # directory (e.g. badminton_g1): its files are copied
    if not msrc.exists() and ppd and (src / ppd / f"{mod}.py").exists():   # beside the oracle module, flat
        msrc = src / ppd / f"{mod}.py"
    shutil.copy2(msrc, sol / f"{mod}.py")
    install = ""
    if opened and d["modes"]["low"].get("reference"):    # our reference skill: a library the open oracle may use
        shutil.copytree(src / d["modes"]["low"]["reference"], sol / "skill", ignore=sportlib.IGNORE)
    elif il is not None:                           # legacy: the oracle's skill in the loop (our reference skill)
        install = skill_gen.oracle_skill(d, src, sol, sportlib.IGNORE)
    for rel in (d["modes"]["low"].get("oracle_files") or []) if opened else []:   # the files the open oracle's
        dst = rel[len(ppd) + 1:] if ppd and rel.startswith(ppd + "/") else rel  # module loads, at their sport-relative
        (sol / dst).parent.mkdir(parents=True, exist_ok=True)                   # path (never the seat image; the practice
        shutil.copy2(src / rel, sol / dst)                                      # player's directory flattened)
    shutil.copy2(REPO / "core" / "client.py", sol / "ro_client.py")
    shutil.copy2(REPO / "core" / "taskspec.py", sol / "ro_taskspec.py")     # ro_client's settings reader (core 0.4.0)
    (sol / "oracle_play.py").write_text(
        f'"""Harbor oracle on any seat: the sport\'s reference player ({ref}, camera images and /spec only) over\n'
        'HTTP through the core\'s client loop (ro_client.py = core/client.py)."""\nimport ro_client\n\n'
        f'ro_client.main(["{ref}"])\n')
    (sol / "solve.sh").write_text("#!/bin/bash\n# Oracle on any seat: the sport's reference player.\nset -e\n"
                                  + SESSION_LINE + "mkdir -p /app/output\n" + install + "python3 -c \"import numpy, PIL\" 2>/dev/null || "
                                  "pip install -q "
                                  "--no-cache-dir -r /opt/client-requirements.txt\ncd /solution && python3 "
                                  "oracle_play.py\n")
    (sol / "solve.sh").chmod(0o755)
    (out / "task.toml").write_text(task_toml(d, t, tid, taskspec_block(spec, sha)))
    state = task_records(out, d, t, tid, player, v1)   # taskspec.json (TaskSpec v1), RULES.md, instruction.md
    (out / "README.md").write_text(readme(d, t, tid))
    normalize(out)                         # protocol v1.0 conventions, as every generator does (CI checks them)
    task_seal(out, state)                  # the lock and the release over the files as written
    return out


# The oracle seat's first step (Harbor runs solve.sh in the seat): its session, i.e. its arrival at the start barrier
# (core 0.3.0, POST /<seat>/session; the harness adapters do the same before a model's harness starts). It blocks until
# the match opens; a task without the endpoint only logs the failure.
SESSION_LINE = ("python3 -m ro_client --session || echo \"solve.sh: ro_client --session failed (no start barrier); "
                "playing on\" >&2\n")


def normalize(out: Path):
    """tools/task_conventions.py on a written task. The conventions read the mode from the directory's suffix
    (-standard): a variant (TID__arm) is normalized under its base id, then its own id is put back in task.toml and the
    README title."""
    conv = _conventions()
    if out.name.endswith(("-standard", "-privileged")):
        conv.normalize(out)
        return
    base = out.name.split(VARIANT_SEP, 1)[0]
    with tempfile.TemporaryDirectory() as tmp:
        link = Path(tmp) / base
        link.symlink_to(out.resolve(), target_is_directory=True)
        conv.normalize(link)
    toml = out / "task.toml"
    toml.write_text(re.sub(r'^name = "robot-coding-bench/[^"]*"', f'name = "robot-coding-bench/{out.name}"',
                           toml.read_text(), count=1, flags=re.M))
    rd = out / "README.md"
    rd.write_text(re.sub(rf"^# {re.escape(base)}$", f"# {out.name}", rd.read_text(), count=1, flags=re.M))


def generated_sports(names):
    return [s for s in (names or sportlib.names()) if sportlib.decl(s)["sport"].get("status", "sport") == "sport"]


def same_tree(a: Path, b: Path) -> list[str]:
    cmp = filecmp.dircmp(a, b, ignore=["__pycache__"])
    diffs = [str(a / x) for x in cmp.left_only + cmp.right_only + cmp.funny_files]
    diffs += [str(a / x) for x in cmp.common_files if not filecmp.cmp(a / x, b / x, shallow=False)]
    for sub in cmp.common_dirs:
        diffs += same_tree(a / sub, b / sub)
    return diffs


def stale_ids(path: Path = STALE) -> set[str]:
    """tasks/STALE: committed tasks not regenerated with this generator (one task id per line; # comments). They keep
    their own core copy and run as they are; `check` reports them and does not fail on them."""
    if not path.is_file():
        return set()
    return {ln.split("#", 1)[0].strip() for ln in path.read_text().splitlines()} - {""}


def package_present(task: Path) -> bool:
    """Whether a task directory holds its Harbor package (task.toml and environment/), besides the Task's own files:
    the package is a build product (gen-2), written by this generator and checked against the lock."""
    return (task / "task.toml").is_file() and (task / "environment").is_dir()


def task_diff(old: Path, new: Path) -> list[str]:
    """What differs between a task directory and a freshly written one: the Task's own files always (TASK_FILES: they
    are committed); the package too when the directory holds one (the lock pins every package file by digest, so
    equal Task files mean an equal package)."""
    if package_present(old):
        return same_tree(old, new)
    return [str(old / f) for f in TASK_FILES if not (old / f).is_file()
            or (old / f).read_bytes() != (new / f).read_bytes()]


def check(names: list[str], stale: set[str]) -> int:
    """Exit status of `generate.py check`: 1 if a committed task outside tasks/STALE differs from what this generator
    writes (or is missing). A STALE task is only reported (differs / up to date: remove it from the list)."""
    bad, seen = 0, set()
    n = {"ok": 0, "diff": 0, "stale": 0}
    with tempfile.TemporaryDirectory() as tmp:
        for s in generated_sports(names):
            for tid, t in tasks_of(s):
                root = out_root(s, t)
                if root.name == "tasks" and root.parent.name == "build":
                    continue                       # not committed (an Athlete Task, the example sport): no comparison
                new = write_task(s, tid, t, Path(tmp))
                diff = task_diff(root / tid, new) if (root / tid).is_dir() else ["missing"]
                shutil.rmtree(new)
                if tid in stale:
                    seen.add(tid)
                    n["stale"] += 1
                    print(f"STALE {tid}: " + ("differs (listed in tasks/STALE: not regenerated this round)" if diff
                                              else "up to date: remove it from tasks/STALE"))
                    continue
                if diff:
                    bad = 1
                    n["diff"] += 1
                    print(f"DIFF {tid}: {diff[:5]}")
                else:
                    n["ok"] += 1
    if not names:
        for tid in sorted(stale - seen):
            print(f"STALE {tid}: no such task of any sport (remove it from tasks/STALE)")
    print(f"generator {GENERATOR}: {n['ok']} task(s) match, {n['diff']} differ, {n['stale']} stale (tasks/STALE) - "
          + ("tasks match" if not bad else "run tools/generate.py"))
    return bad


def parse_variant(items: list[str]) -> dict:
    """--variant KEY=VALUE values: JSON when it parses (numbers, true / false, an act.limits object), else the text."""
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not k.strip():
            raise SystemExit(f"--variant {it!r}: give KEY=VALUE (a TaskSpec option)")
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def ensure(tids: list[str]) -> int:
    """`generate.py ensure TID [TID ...]`: the Runner's step before a match (gen-2) - write the task's package if the
    directory holds none or the package does not match the task's lock (framework/task/verify.py), then check it
    again; exit 1 when it still does not match (the Runner must not start)."""
    from framework.task import verify
    by_id = {}
    for s in generated_sports([]):
        d = sportlib.decl(s)
        for tid, t in tasks_of(s):
            by_id[tid] = (s, tid, t)
            by_id.setdefault(task_key_of(d, t), (s, tid, t))     # the public task key names the same Task
    bad = 0
    for ref in tids:
        if ref not in by_id:
            print(f"{ref}: no such task (a task directory id or task key: tools/generate.py machine lists them)")
            bad = 1
            continue
        s, tid, t = by_id[ref]
        task = out_root(s, t) / tid
        if not (package_present(task) and (task / "manifest.lock.json").is_file() and verify.verify_package(task)["ok"]):
            committed = {f: (task / f).read_bytes() for f in TASK_FILES if (task / f).is_file()}
            try:                                   # compared before anything is replaced: a frozen file never moves
                write_task(s, tid, t, out_root(s, t), expect=committed or None)
            except ReleaseChanged as e:            # the sources moved on since the committed release
                print(str(e))
                bad = 1
                continue
        rep = verify.verify_package(task)
        print(f"{tid}: {rep['release']} " + ("ok" if rep["ok"] else "MISMATCH " + "; ".join(rep["problems"][:3])))
        bad |= not rep["ok"]
    return 1 if bad else 0


def machine_table(names) -> int:
    """`tools/generate.py machine [SPORT ...]`: every task's match machine, one row per task (player seats,
    the world container and its split, platform seat, system, practice players, the total against the machine, and
    the task's declared minimum stable world; unit vCPU)."""
    print(f"{'task':62} {'track':8} {'seats':>6} {'world(p/r/pl)':>13} {'platf':>5} {'sys':>3} {'pplay':>5} "
          f"{'total':>5} {'of':>3} {'fits':>4}  min world")
    for s in generated_sports(names):
        d = sportlib.decl(s)
        for tid, t in tasks_of(s):
            m = machine(d, t)
            if m.get("status") == "not_set":
                print(f"{tid:62} {track(d, t):8} machine not set (untuned per-robot team format)")
                continue
            w, mw = m["world"], m["min_world"]
            low = (f"{mw['vcpu']}" + (f" K{mw['render']['workers']} P{mw['render']['procs']} LP{mw['render']['threads']}"
                                      if mw["render"] else "") if mw["vcpu"] else "-")
            print(f"{tid:62} {track(d, t):8} {m['seats']['count']}x{m['seats']['vcpu_each']:<4} "
                  f"{w['vcpu']:>3} ({w['physics_referee']}/{w['render']}/{w['plan']}) {m['platform_seat']['vcpu']:>5} "
                  f"{m['system']['vcpu']:>3} {m['practice_players']['count'] * m['practice_players']['vcpu_each']:>5} "
                  f"{m['total_vcpu']:>5} {m['machine_vcpu']:>3} {'yes' if m['fits'] else 'NO':>4}  {low}")
    print("vCPU = one hardware thread; of = the machine's vCPUs (48; more than 2 player seats: 96, "
          "framework/task/defaults.toml [machine.multi]); world = the official cap (core/machine.py), split "
          "physics+referee / render / plan; min world = the sport's declared fewest stable world vCPU ('-' = not measured), "
          "informational")
    return 0


def main(argv):
    out = None
    if argv[:1] == ["--out"]:
        out, argv = Path(argv[1]), argv[2:]
    if argv[:1] == ["check"]:
        return check(argv[1:], stale_ids())
    if argv[:1] == ["ensure"]:
        return ensure(argv[1:])
    if argv[:1] == ["machine"]:
        return machine_table(argv[1:])
    raw = []
    for flag, key in (("--variant", None), ("--devworld-access", "practice.access"),
                      ("--practice-package", "practice.package")):
        while flag in argv:                        # an experiment arm: a variant of a task (never committed)
            i = argv.index(flag)
            if i + 1 >= len(argv):
                raise SystemExit(f"{flag} needs a value")
            raw.append(argv[i + 1] if key is None else f"{key}={argv[i + 1]}")
            argv = argv[:i] + argv[i + 2:]
    variant = parse_variant(raw)
    only = None
    if "--task" in argv:                           # regenerate only the named task ids (pilot-1018: the pilot tasks)
        i = argv.index("--task")
        only, argv = set(argv[i + 1].split(",")), argv[:i] + argv[i + 2:]
    seat = variant.pop("seat", None)              # SEATVAR 11-11: --variant seat=B: a one-seat format (a match against
    if seat is not None and str(seat) not in ("A", "B"):     # the platform's team) with its seat on side B; the
        raise SystemExit(f"--variant seat={seat}: A or B")  # platform side takes A (framework/task/spec.py slots_of)
    cont = variant.pop("continuity", None)        # gen-2: --variant continuity=persistent (the Series release)
    if cont is not None and cont not in CONTINUITIES:
        raise SystemExit(f"--variant continuity={cont}: one of {', '.join(CONTINUITIES)}")
    if variant or cont or seat:
        if out is None or only is None:
            raise SystemExit("--variant needs --out DIR and --task TID: variants are never written into tasks/")
        try:
            canon = option_layer(variant, "--variant")
        except ValueError as e:
            raise SystemExit(str(e)) from None
    found = set()
    for s in generated_sports(argv):
        for tid, t in tasks_of(s):
            if only is not None and tid not in only:
                continue
            found.add(tid)
            try:
                if variant or cont or seat:
                    if seat and len(sportlib.decl(s)["formats"][t["format"]]["seats"]) != 1:
                        raise ValueError(f"--variant seat={seat}: only for a one-seat format")
                    vid = variant_id(tid, canon) + (f"{VARIANT_SEP}continuity-{cont}" if cont else "") + \
                        (f"{VARIANT_SEP}seat-{seat}" if seat else "")
                    vt = {**t, "_variant": variant, "_variant_of": tid, "_variant_id": vid,
                          **({"_continuity": cont} if cont else {}), **({"_seats": [str(seat)]} if seat else {})}
                    print("wrote", write_task(s, vid, vt, out))
                else:
                    print("wrote", write_task(s, tid, t, out or out_root(s, t)))
                    print(f"  machine: {machine_line(machine(sportlib.decl(s), t))}")   # the parts
            except ValueError as e:                # a declaration or a --variant the task cannot take
                raise SystemExit(f"{tid}: {e}") from None
    if only is not None and only - found:
        raise SystemExit(f"no such task: {', '.join(sorted(only - found))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
