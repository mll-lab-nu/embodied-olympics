"""billiards_g1's practice world: the test of [[exploits]] E13 (tools/check runs it through core/testkit.py). Run alone:
python3 -m pytest sports/billiards_g1/tests/test_practice.py (in the sport's image)."""
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
DECL = tomllib.loads((HERE / "sport.toml").read_text())


def cut_names() -> list:
    """The names eightball.py defines inside its `# >>> sandbox-cut` regions (none since billiards_g1-11: the scripted
    opponent is eightball_opponent.py)."""
    out, cut = [], False
    for line in (HERE / "eightball.py").read_text().splitlines():
        if line.startswith("# >>> sandbox-cut"):
            cut = True
        elif line.startswith("# <<< sandbox-cut"):
            cut = False
        elif cut:
            m = re.match(r"^(?:def |class )?([A-Za-z_]\w*)\s*(?:\(|=|:)", line)
            if m and not line.startswith((" ", "#")):
                out.append(m.group(1))
    return sorted(set(out))


def test_exploit_practice_world_public_only():
    """E13: the practice world offers public content only (decided 10-21): opponents none, self and our own practice
    player on the practice seed (its own rack); never a scripted level or the BOSS (refused). A practice world runs without the private files
    (a fresh process with eightball.py's cut names removed, as in the sandbox: skill.py, builtin_players.py and the
    scripted opponent never used); /set replies {ok} only and no reply or observation holds a ball coordinate. The
    platform skill's public facts (robot_facts.json) are its current ones."""
    from core.episode import load_plugin
    from core.sport import MatchConfig, Refused
    sport = load_plugin(PLUGIN)
    import skill                                             # (the plugin's directory is on sys.path now)
    dw, pk = DECL["devworld"], DECL["package"]
    assert dw["opponents"] == ["none", "practice_player", "self"] and dw["practice_player"]["official"] is False
    assert dw["opponents_by_format"] == {"eightball": ["none", "practice_player"], "duel": ["self", "practice_player"]}
    for f in ("eightball_opponent.py", "skill.py", "reach_hand.npz", "reach_rest.npz", "stroke_calibration.json", "builtin_players.py",
              "lowlevel/reference", "lowlevel/cases/hidden.jsonl"):
        assert f in pk["private_official"] and f not in pk["shared_physics"] + pk["public_practice"], f
    assert pk["transitional_cut"] == [] and cut_names() == []          # billiards_g1-11: the opponent's own module
    import eightball_opponent as EO                          # (the plugin's directory is on sys.path now)
    assert {"LEVELS", "opponent_decision", "boss_decision"} <= set(vars(EO))
    facts = {"bridges": list(skill.BRIDGES), "speed_cap_m_s": {b: skill.speed_cap(b) for b in skill.BRIDGES},
             "break": {"bridge": "cloth", "speed_cap_m_s": skill.BREAK_V}, "reach": skill.reach_table()}
    assert json.loads(json.dumps(facts)) == json.loads((HERE / "robot_facts.json").read_text()), \
        "robot_facts.json is stale: python3 sports/billiards_g1/lowlevel/evaluator.py make-facts"
    match = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=4021, first="A",
                        action_level="low", level=2)
    for opp, fmt, seats, mine in (("none", "eightball", ("A",), ("A",)), ("self", "duel", ("A", "B"), ("A", "B")),
                                  ("practice_player", "duel", ("A", "B"), ("A",))):
        cfg = sport.practice_config(match, "A", opp, 4021, None)
        assert (cfg.format, cfg.seats, cfg.seed, cfg.level) == (fmt, seats, 1_004_021, None), cfg
        assert sport.practice_seats(cfg, "A", opponent=opp) == mine
    for seed, opp in ((1, "L1"), (1, "L2"), (1, "L3"), (1, "L4"), (1, "boss"), (1, "opponent"),
                      (-1, "none"), (1_000_000, "none"), (True, "none"), (3.0, "none")):
        try:
            sport.practice_config(match, "A", opp, seed, None)
            raise AssertionError(f"accepted {seed, opp}")
        except Refused:
            pass
    # a practice world plays without the private files: a fresh process where the scripted opponent's module
    # (eightball_opponent.py, private since billiards_g1-11) cannot be imported, as in the practice sandbox
    import stage
    hold = {"type": "stroke", "stance": [-0.8, 1.0, 0.0], "bridge": "rest",
            "rows": [[round(float(q), 6) for q in stage.carry("rest")]]}          # held: a shot-clock foul
    code = ("import json, sys; sys.path[:0] = %r\n"
            "sys.modules['eightball_opponent'] = None\n"
            "import eightball\n"
            "assert not %r, 'eightball.py has sandbox-cut regions again'\n"
            "from core.episode import load_plugin\nfrom core.sport import MatchConfig\n"
            "S = load_plugin(%r)\n"
            "c = MatchConfig(sport='billiards_g1', format='eightball', seats=('A',), seed=4021, first='A', "
            "action_level='low', level=4)\n"
            "out = {}\n"
            "for opp, first in (('none', None), ('self', 'B')):\n"
            "    m = S.build(S.practice_config(c, 'A', opp, 9, None, first=first))\n"
            "    lay = S.action_layer('low')\n"
            "    s = m.to_move()\n"
            "    cmd = lay.parse(s, %r, m, {'clock_left_s': {}})\n"
            "    info = m.apply(s, lay.lower(s, cmd, None, m)[0])\n"
            "    out[opp] = [s, m.to_move(), info['rec']['foul'] is not None, [('pass' in r) for r in info['opp']],\n"
            "                m.observe(m.to_move())['ball_in_hand'], lay.reply(s, cmd, info, m).get('opponent_shots')]\n"
            "print(json.dumps(out))\n"
            "print(sorted(x for x in sys.modules if x in ('skill', 'builtin_players') or (x == 'eightball_opponent' and sys.modules[x] is not None)))\n"
            % ([str(HERE.parents[1]), str(HERE)], cut_names(), PLUGIN, hold))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "[]", (r.stdout[-800:], r.stderr[-2000:])
    out = json.loads(r.stdout.strip().splitlines()[-2])
    assert out["none"][:4] == ["A", "A", True, [True]] and out["none"][4], out   # you break, foul (the carry
    assert out["none"][5] == [{"pass": "no opponent in this practice world: its turn passes"}], out  # (the reply)
    assert out["self"][:3] == ["B", "A", True] and out["self"][4], out   # held); the opponent's turn passes: ball in
                                                                         # hand is yours. self: B breaks (first), A next
    # /set: {ok} only, no coordinates anywhere; refusals change nothing; none worlds only
    m = sport.build(sport.practice_config(match, "A", "none", 7, None))
    balls = {"8": [0.4953, 1.4859], "3": [0.3017, 1.2021], "12": [0.7123, 0.9017]}
    d0 = m.state_digest()
    for bad in ({"balls": {"3": [0.3, 1.2]}}, {"balls": {**balls, "16": [0.2, 0.2]}},
                {"balls": {**balls, "1": [0.3017, 1.2021]}}, {"balls": {**balls, "1": [0.0, 0.0]}},
                {"balls": balls, "groups": {"you": "plaids"}}, {"balls": balls, "jump": 1}):
        try:
            sport.practice_set(m, "A", bad)
            raise AssertionError(f"accepted {bad}")
        except Refused:
            pass
        assert m.state_digest() == d0
    assert sport.practice_set(m, "A", {"balls": balls, "groups": {"you": "solids"}}) == {"ok": True}
    ob = m.observe("A")
    assert m.to_move() == "A" and ob["ball_in_hand"] == "anywhere" and ob["your_group"] == "solids", ob
    text = json.dumps(ob)
    assert not [x for v in balls.values() for x in v if f"{x:.3f}" in text], text[:400]
    duel = sport.build(sport.practice_config(match, "A", "self", 7, None))
    try:
        sport.practice_set(duel, "A", {"balls": balls})
        raise AssertionError("set a duel world")
    except Refused:
        pass


def test_practice_service_warms_the_table():
    """PRACFIX 11-06 (billiards_g1-11): the practice service's own process (python3 -m core.practice) starts one
    background process that plays plugin.WARM_SHOTS, so pooltool's numba kernels are compiled (and cached) before the
    seat's first practice shot; any other process that imports the plugin (a world, a match, this test) starts none.
    WARM_SHOTS itself runs in the sport's image."""
    import os
    sys.path.insert(0, str(HERE))
    import plugin
    started = []
    real = subprocess.Popen
    subprocess.Popen = lambda *a, **k: started.append(a)
    old = os.environ.get("PRACTICE_PORT")
    os.environ["PRACTICE_PORT"] = "8100"
    try:
        plugin._warm_table()                         # __main__ is not core.practice here: nothing started
    finally:
        subprocess.Popen = real
        if old is None:
            os.environ.pop("PRACTICE_PORT", None)
        else:
            os.environ["PRACTICE_PORT"] = old
    assert started == []
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); {plugin.WARM_SHOTS}"],
                       cwd=str(HERE), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
