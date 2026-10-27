"""The skill-contract generation (legacy, fw-v1): the parts of a generated task that only a skill-contract low task has
([modes.low] official = "skill", the default of a two-mode sport's low level; task.toml legacy = true):

  - the instruction's engineering section: implement the skill API (deliverable, toolkit, practice requests, the
    post-match evaluation), and with [modes.low.inloop] the skill in the loop (framework/skilleval/inloop.py);
  - task.toml's deliverable lines and the post-match evaluation command (tools/skill_eval.py);
  - the skill in the loop: one skill container per seat (environment/skill/: the sim image without the simulator,
    [modes.low] eval_pip, the toolkit at the seat's paths, skilleval's host; no network, read-only, nobody) that runs
    the player's /app/output/<skill dir> for the sim over a Unix socket (volume skillipc_<seat>_trusted); the sim gets
    RCB_SKILL_INLOOP_<seat>;
  - the oracle's reference skill (solution/skill, installed by solve.sh).

Moved unchanged from tools/generate.py (fw-v1, "纯搬移"); tools/generate.py calls these functions only for a legacy
task (legacy(d, t)). Open robot control ([modes.low] official = "open") and the high level never reach them: every
action goes through /act, there is no on-board controller (the user's decision of 2026-10-19). Discus and javelin low
(skill contract + the skill in the loop) and basketball 3x3 (skill contract) are such tasks until their sports move to
open control (the framework's roll-out, deferred). Standard library only.
"""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def legacy(d, t) -> bool:
    """A skill-contract low task: the low level of a two-mode sport whose [modes.low] official is "skill" (default)."""
    lo = (d.get("modes") or {}).get("low")
    return (t.get("action_level", "high") == "low" and isinstance(lo, dict)
            and lo.get("official", "skill") == "skill")


def inloop(d, t) -> dict | None:
    """[modes.low.inloop] of a low task of a two-mode sport (the skill in the loop), else None. Open robot control
    (the new framework) has no on-board controller (the user's decision of 2026-10-19: every action goes through /act;
    no skill container, no step() called by the sim): None there. The skill-contract tasks (official = "skill") keep
    it; tasks already exported or frozen keep their own copies."""
    lo = (d.get("modes") or {}).get("low")
    if t.get("action_level", "high") != "low" or not isinstance(lo, dict) or not isinstance(lo.get("inloop"), dict):
        return None
    if lo.get("official", "skill") == "open":
        return None
    return lo["inloop"]


def skill_subdir(d) -> str:
    """The deliverable's directory relative to /app/output (e.g. "skill")."""
    return str(Path(d["modes"]["low"]["deliverable"]["path"]).parent.relative_to("/app/output"))


def task_lines(d, t) -> str:
    """task.toml lines of a skill-contract low task: the deliverable and how it is evaluated after the match."""
    lo = (d.get("modes") or {}).get("low")
    if isinstance(lo.get("inloop"), dict):
        return (f'\nskill_deliverable = "{lo["deliverable"]["path"]}"\nskill_in_loop = true\nskill_evaluation = '
                f'"python3 tools/skill_eval.py {d["sport"]["name"]} <the trial\'s artifact app/output/skill> '
                f'--inloop-log <the trial\'s artifact inloop_<seat>.jsonl>"')
    return (f'\nskill_deliverable = "{lo["deliverable"]["path"]}"\nskill_evaluation = "python3 tools/skill_eval.py '
            f'{d["sport"]["name"]} <the trial\'s artifact app/output/skill>"')


def section(d, t, fn, tl, opt) -> str:
    """The instruction's engineering section of a skill-contract low task (the skill in the loop, or the skill
    delivered and evaluated after the match)."""
    lo = d["modes"]["low"]
    dl, cs = lo["deliverable"], lo["cases"]
    il = inloop(d, t)
    if il is not None:
        return inloop_section(d, lo, il, fn, tl, opt)
    return f"""

## Your engineering task (Engineer track)
On the Engineer track you are the robotics engineer: the platform does not give you the skill {', '.join(f'`{s}`' for s in lo['implements'])} (the
Athlete track's action); you implement it yourself from your toolkit, and you play the match as usual with your own strategy
and your own commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `{dl['path']}` (plus any files it needs in `{str(Path(dl['path']).parent)}/`) with
  `{dl['signature']}`{opt}. It may use {dl['allowed']}. It must be deterministic; time limits per call: {tl}.
- Toolkit: `{lo['toolkit_path']}` lists everything you are given ({', '.join(lo['tools'])}); not given: {', '.join(lo['forbidden'])}.
- Practice requests: `{cs['practice_path']}` (public; the evaluation uses hidden requests of the same kind).
- After the match the platform takes your FINAL `{str(Path(dl['path']).parent)}/` and evaluates it in a separate isolated
  container (no network, its own process): the API test (hidden requests: the success rate under the contract) and
  the competition test (our fixed reference strategy calls your `{fn}`). The match itself is graded as before; improve
  your skill and your strategy after every review."""


def inloop_section(d, lo, il, fn, tl, opt) -> str:
    """The low task's engineering section when the skill is in the loop ([modes.low.inloop])."""
    dl, cs = lo["deliverable"], lo["cases"]
    sk = list(il.get("skills") or lo["implements"])
    names = ", ".join(f"`{s}`" for s in sk)
    sdir = str(Path(dl["path"]).parent)
    free = il.get("free") or []
    mod = Path(dl["path"]).name                    # the deliverable (one file, possibly several skill functions)
    step = next((x.split(")")[0] + ")" for x in dl.get("optional") or [] if str(x).startswith("step(")),
                "step(*, state, spec)")
    state = il.get("state") or "your observation\n  without images"
    given = (" (the Athlete\ntrack's action);" if isinstance((d.get("modes") or {}).get("high"), dict) else
             " (no track\ngives it):")
    return f"""

## Your engineering task (Engineer track): your skill plays the match
On the Engineer track you are the robotics engineer: the platform does not give you the skill {names}{given} you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `{dl['path']}` (plus any files it needs in `{sdir}/`) with
  `{dl['signature']}`{opt}. It may use {dl['allowed']}. It must be deterministic; time limits per call: {tl}.
- Toolkit: `{lo['toolkit_path']}` lists everything you are given ({', '.join(lo['tools'])}); not given: {', '.join(lo['forbidden'])}.
- Practice requests: `{cs['practice_path']}` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play {names}, send it as an action: `game act '{{"type": "{sk[0]}", ...}}'` with the fields of `skill_contract`. The
  simulator calls your `{mod}` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `{sdir}/`, the toolkit at the same paths as in your container) with `state` = {state} (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the joint-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `{step}`, it is called every {int(il.get('step_every', 2))} control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Joint-level commands that bypass the skill are refused (HTTP 409) {il.get('raw_rule', 'while the sport says the core skill is in play (see `game spec`)')}{(';' + ' ' + ', '.join(f'`{x}`' for x in free) + ' at any time') if free else ''}.
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `{dl['path']}` in place before you send
  `game start`.
- After the match the platform takes your FINAL `{sdir}/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `{fn}`). The match itself is graded as before."""


def readme_note(d, t) -> str:
    """The README's note of a skill-contract low task with the skill in the loop ("" without it)."""
    if inloop(d, t) is None:
        return ""
    return ("\n\nSkill in the loop (`[modes.low.inloop]`, `framework/skilleval/inloop.py`): the player's own skill "
            f"(`{d['modes']['low']['deliverable']['path']}`) plays the match from a skill container per seat "
            "(`skill_<seat>`, built from `environment/skill/`: no network, read-only, no simulator files); every call "
            "is logged in `inloop_<seat>.jsonl`.")


def sim_env(seats) -> dict:
    """The sim's environment of the skill in the loop: each seat's skill container's socket."""
    env = {f"RCB_SKILL_INLOOP_{s}": f"unix:/skillipc/{s}/skill.sock" for s in seats}
    env["RCB_SKILL_INLOOP_LOG"] = "/data"
    return env


def skill_services(d, il, seats, single, t, pool_lines) -> list[str]:
    """The seats' skill containers (the skill in the loop): the player's skill directory read-only, the socket on a
    volume shared with the sim only; no network, read-only root, no capability but the host's (start the skill as
    nobody, read the player's files), small tmpfs for the private copy (at the seat's own path) and /tmp.
    pool_lines: tools/generate.py pool_lines (the seat's resource pool)."""
    sub = skill_subdir(d)
    out = []
    for s in seats:
        vol = "agent_output" if single else f"output_{s.lower()}"
        out += [f"  skill_{s.lower()}:", "    build:", "      context: ./skill",
                f'    command: ["python3", "/opt/skilleval/skillhost.py", "serve", "--socket", "/ipc/skill.sock", '
                f'"--skill", "/player_output/{sub}", "--copy-to", "/app/output/{sub}"]',
                "    network_mode: none", "    read_only: true", "    tmpfs:", "      - /tmp:size=256m",
                "      - /app/output:size=320m,mode=755", "    cap_drop: [ALL]",
                "    cap_add: [SETUID, SETGID, DAC_READ_SEARCH]", '    security_opt: ["no-new-privileges:true"]',
                *pool_lines(d, t, "skill", s, [f"    cpus: {il.get('cpus', 1)}", f"    mem_limit: {il.get('memory', '2g')}",
                                                 "    pids_limit: 64"]),
                "    volumes:", f"      - {vol}:/player_output:ro", f"      - skillipc_{s.lower()}_trusted:/ipc",
                "    environment:", f"      SEAT: {s}", "      HOME: /tmp", "      MUJOCO_GL: osmesa",
                "      PYOPENGL_PLATFORM: osmesa"]
    return out


def artifacts(seats) -> list[str]:
    """task.toml artifacts of the skill in the loop: every call of each seat's skill (framework/skilleval/inloop.py)."""
    return [f'{{ source = "/data/inloop_{s}.jsonl", service = "sim" }}' for s in seats]


def skill_context(d, t, src: Path, out: Path, seat_extras):
    """environment/skill/ (the skill in the loop): the seat's skill container's image = the simulator's image without
    the simulator, the packages the seat promises a skill ([modes.low] eval_pip, as the post-match evaluation's image),
    skilleval's host (skillhost.py, sandbox.py, host.py) and the low level's toolkit at the seat's paths.
    seat_extras: tools/generate.py seat_extras."""
    lo = d["modes"]["low"]
    (out / "skilleval").mkdir(parents=True)
    for f in ("host.py", "sandbox.py", "skillhost.py"):
        shutil.copy2(REPO / "framework" / "skilleval" / f, out / "skilleval" / f)
    layers = []
    for dst, rel in sorted(seat_extras(d, t)["files"].items()):
        ctx = Path("files") / dst.lstrip("/")
        (out / ctx).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (src / rel).is_dir() else shutil.copy2)(src / rel, out / ctx)
        layers.append(f"COPY {ctx.as_posix()} {dst}\n")
    pip = list(lo.get("eval_pip") or [])
    (out / "Dockerfile").write_text(
        "# The seat's skill container (the skill in the loop: sport.toml [modes.low.inloop], framework/skilleval/inloop.py): the\n"
        "# simulator's image without the simulator, the packages the seat promises a skill ([modes.low] eval_pip), the\n"
        "# low level's toolkit at the seat's paths and skilleval's host, which runs the player's skill as nobody.\n"
        f"FROM {d['sport']['image']}\n" + (f"RUN pip install --no-cache-dir {' '.join(pip)}\n" if pip else "")
        + "COPY skilleval /opt/skilleval\n" + "".join(layers) + "WORKDIR /tmp\n")


def oracle_skill(d, src: Path, sol: Path, ignore) -> str:
    """The oracle's skill of a task with the skill in the loop: our reference implementation (toolkit only) copied to
    solution/skill; returns solve.sh's lines that install it at the seat's skill directory."""
    sub = skill_subdir(d)
    shutil.copytree(src / d["modes"]["low"]["reference"], sol / "skill", ignore=ignore)
    return (f"mkdir -p /app/output/{sub}\ncp -r /solution/skill/. /app/output/{sub}/   # the reference skill: it "
            "plays the match in the loop\n")
