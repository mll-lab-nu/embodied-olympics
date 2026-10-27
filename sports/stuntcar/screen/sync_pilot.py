"""Regenerate builtin_players.py's player-side copy of the platform's skill controller (Pilot) from skills.py
(Platform), so that the low-level reference flies exactly the platform's controller. Run after any change to skills.py:
    python3 screen/sync_pilot.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
START, END = "# ===== pilot: generated from skills.py by screen/sync_pilot.py; do not edit =====", "# ===== end pilot ====="


def main():
    sk = (HERE / "skills.py").read_text()

    def grab(start, end):
        i = sk.index(start)
        return sk[i:sk.index(end, i + 1)] if end else sk[i:]
    body = 'AIR_SKILLS = ("boost", "attitude", "roll", "land", "line", "main")\n\n\n'
    body += grab("def nnls_box(", "def min_jerk(") + grab("def min_jerk(", "class Platform:")
    plat = grab("class Platform:", "DT = S.DT")
    plat = plat.replace("class Platform:", "class Pilot:\n    \"\"\"A copy of the platform's skill controller (skills.Platform) for the low-level reference: it runs in the\n"
                        "    player's program and turns the same skill requests into thrust commands (the player's own controller).\"\"\"\n", 1)
    for a, b in (("S.GAM_FN", "GAM_FN"), ("S.R_AIR", "R_AIR"), ("CO.obstacle_height(self.course, x)", "obstacle_height(self.course, x)"),
                 ("CO.slope(self.course, xa)", "slope_at(self.course, xa)"), ("CO.slope(self.course, xt)", "slope_at(self.course, xt)"),
                 ("dt = DT if self.t_prev is None", "dt = 0.01 if self.t_prev is None"),
                 ("if self.line_y is not None and R[2, 2] > 0.5:", "if self.lat_on and self.line_y is not None and R[2, 2] > 0.5:"),
                 ("if self.line_y is not None and self.roll_prof is None and R[2, 2] > 0.5:",
                  "if self.lat_on and self.line_y is not None and self.roll_prof is None and R[2, 2] > 0.5:"),
                 ("    LEAD = 0.08\n", "    LEAD = 0.08\n    lat_on = True\n")):
        assert a in plat, a
        plat = plat.replace(a, b)
    assert "CO." not in plat and "S." not in plat.replace("self.", "")
    body += plat.rstrip() + "\n\n\n" + grab("def quat_mat(q):", None).rstrip() + "\n"
    bp = (HERE / "builtin_players.py").read_text()
    i, j = bp.index(START), bp.index(END)
    bp = bp[:i] + START + "\n" + body + bp[j:]
    (HERE / "builtin_players.py").write_text(bp)


if __name__ == "__main__":
    main()
