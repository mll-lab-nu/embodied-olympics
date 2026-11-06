"""Regenerate the practice player's own copies of the playbook and the rule constants (it imports none of the sport's
files): python3 practice_player/sync.py (from sports/amfootball). tests/test_af_ws3.py checks that they are in step."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
HEAD = "# A copy of the sport's {} for the practice player (it imports none of the sport's files; practice_player/sync.py).\n"


def plays_text():
    src = (SPORT / "af_playbook.py").read_text()
    assert src.count("import afconst as FC\n") == 1
    return HEAD.format("af_playbook.py") + src.replace("import afconst as FC\n", "import afrules as FC\n")


def rules_text():
    return HEAD.format("afconst.py") + (SPORT / "afconst.py").read_text()


if __name__ == "__main__":
    (HERE / "af_plays.py").write_text(plays_text())
    (HERE / "afrules.py").write_text(rules_text())
    print("written af_plays.py, afrules.py")
