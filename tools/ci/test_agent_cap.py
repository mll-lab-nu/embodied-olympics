"""check-task-fields.sh's agent-limit cap and its per-sport exceptions (tools/ci/agent_cap.py,
tools/ci/agent_cap_exceptions.toml): an unlisted sport keeps 5 h + the preparation beyond 30 min; a listed sport gets
its own cap, never more; an entry without a reason, or one that does not raise the cap, is refused. Every task here is
made up in a temporary directory.
    python3 tools/ci/test_agent_cap.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = HERE / "check-task-fields.sh"
sys.path.insert(0, str(HERE))
import agent_cap  # noqa: E402

TOML = """artifacts = ["/app/output/"]
[task]
name = "robot-coding-bench/{name}"
[metadata]
author_name = "x"
task_type = "policy"
simulator = "mujoco"
robot = "x"
family = "x"
expert_time_estimate_hours = 1
mode = "standard"
[agent]
timeout_sec = {timeout}
"""


def task(root: Path, sport: str, timeout: float, prepare_s: float = 7200.0) -> Path:
    t = root / f"{sport}-duel-program-lowlevel-standard"
    t.mkdir(parents=True, exist_ok=True)
    (t / "task.toml").write_text(TOML.format(name=t.name, timeout=timeout))
    (t / "taskspec.json").write_text(json.dumps({"sport": sport, "timing": {"prepare_s": prepare_s}}))
    return t


def check(t: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(CHECK), str(t)], capture_output=True, text=True)


def main():
    ex = agent_cap.exceptions()
    assert ex, "agent_cap_exceptions.toml: no entry (drop the file and this test's listed-sport cases together)"
    for sport, e in ex.items():                       # every entry raises the cap of a 2 h preparation and says why
        assert e["cap_s"] > agent_cap.general_cap(7200) and e["reason"].strip(), (sport, e)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        assert agent_cap.cap_for(task(root, "nosuchsport", 1)) == (23400.0, None)
        assert agent_cap.cap_for(task(root, "nosuchsport", 1, prepare_s=1800)) == (18000.0, None)
        r = check(task(root, "nosuchsport", 23400))
        assert r.returncode == 0, r.stdout + r.stderr
        r = check(task(root, "nosuchsport", 23401))
        assert r.returncode == 1 and "6.5h cap (5 h + preparation" in r.stdout, r.stdout
        print("ok: an unlisted sport keeps 5 h + the preparation beyond 30 min")
        sport, e = "billiards_g1", ex.get("billiards_g1")
        assert e is not None and "120 s x 60 shots" in e["reason"], e
        assert agent_cap.cap_for(task(root, sport, 1)) == (float(e["cap_s"]), e["reason"])
        r = check(task(root, sport, e["cap_s"]))
        assert r.returncode == 0, r.stdout + r.stderr
        r = check(task(root, sport, e["cap_s"] + 1))
        assert r.returncode == 1 and "the sport's exception: per-shot 120 s x 60 shots" in r.stdout, r.stdout
        print(f"ok: {sport} gets its own cap {e['cap_s']} s, not more")
        bad = root / "bad.toml"
        for text, why in (('[x]\ncap_s = 30000\n', "reason missing"),
                          ('[x]\ncap_s = 0\nreason = "r"\n', "cap_s must be"),
                          ('[nosuchsport]\ncap_s = 20000\nreason = "r"\n', "not above the general cap")):
            bad.write_text(text)
            try:
                agent_cap.cap_for(task(root, "nosuchsport", 1), bad)
            except ValueError as err:
                assert why in str(err), (text, err)
            else:
                raise AssertionError(f"accepted: {text!r}")
        print("ok: an entry without a reason, a cap, or one that does not raise the cap is refused")
    print("agent cap tests passed")


if __name__ == "__main__":
    main()
