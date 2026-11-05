"""SPECLEAK (11-02, core 0.5.15): nothing a seat reads during play gives a ball's true position (sport.toml: the
observation never holds a ball's coordinates; only the head camera's image shows the table). billiards_g1 draws its
own images (Match.camera_job) and has no Match.cameras(), so the core's camera path never served a pose in /spec: its
`cameras` is the head camera's mount on the G1's trunk (Sport.spec), never a world pose; this test keeps it so. Six
shots of the duel and of the eightball format at the high level; after every shot each seat's /spec, its whitelisted
observation and its image's meta (the head camera's pose, which follows its own robot's stance) are compared with every
ball's true position (table frame, metres and millimetres; W - x and L - y as well)."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):   # framework/: skilleval (the skill contracts the plugin imports)
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import local, testkit  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.observe import filter_fields  # noqa: E402
from core.service import CAMERA_POSE  # noqa: E402
from core.sport import MatchConfig, Refused  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
import eightball as E8  # noqa: E402  (the plugin's directory is on sys.path now)

DUEL = MatchConfig(sport="billiards_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
SINGLE = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=2, first="A", action_level="high",
                     level=1)
BREAK = {"type": "shoot", "aim_deg": 90.0, "speed": 1.5, "cue_x": 0.4953, "cue_y": 0.25, "bridge": "hand"}


def shoot(m, seat, body):
    layer = SPORT.action_layer("high")
    cmd = layer.parse(seat, body, m, {"clock_left_s": {s: 3600.0 for s in m.cfg.seats}})
    return m.apply(seat, layer.lower(seat, cmd, None, m)[0])


def playable(m, seat, i):
    """A safety the robot can play from where the cue ball lies (the first of a 10-degree sweep the high level
    accepts)."""
    for aim in (30.0 + 37.0 * i + 10.0 * k for k in range(36)):
        for bridge in ("hand", "rest"):
            body = {"type": "shoot", "aim_deg": aim % 360.0, "speed": 1.2, "bridge": bridge, "call": "safety"}
            try:
                SPORT.action_layer("high").parse(seat, body, m, {"clock_left_s": {}})
                return body
            except Refused:
                continue
    raise AssertionError("no playable stroke")


def truth(m):
    """Every ball on the table, table frame, and mirrored (W - x, L - y: following() tries only the negative)."""
    out = {}
    for k, (x, y) in m.g.pos.items():
        out[f"{k}.x"], out[f"{k}.y"] = float(x), float(y)
        out[f"{k}.W-x"], out[f"{k}.L-y"] = E8.W - float(x), E8.L - float(y)
    return out


def check(cfg, shots=6):
    m = SPORT.build(cfg)
    allowed = spec_mod.whitelist(spec_mod.load(PLUGIN))
    reads, truths = {s: [] for s in cfg.seats}, []

    def sample():
        for s in cfg.seats:
            obs, _ = filter_fields(m.observe(s, None), allowed)
            spec = local.seat_spec(SPORT, cfg, s, m, plugin=PLUGIN)
            for c in spec.get("cameras") or []:          # the mount only: no world pose
                assert not any(k in c for k in (*CAMERA_POSE, "position_world")), c
            reads[s].append(testkit.json_numbers({"spec": spec, "observe": obs, "image": m.camera_job(s, None)[1]}))
        truths.append(truth(m))

    sample()
    for i in range(shots):
        seat = m.to_move()
        if seat is None:
            break
        shoot(m, seat, BREAK if not m.g.break_done else playable(m, seat, i))
        sample()
    assert len(truths) >= 5 and testkit.moved(truths, 0.3), (len(truths), testkit.moved(truths, 0.1))
    for s in cfg.seats:
        leaks = testkit.following(reads[s], truths, tol=0.02, min_range=0.3, scales=(1.0, 1000.0))   # m, mm
        assert not leaks, (s, leaks)


def test_no_ball_position_in_what_a_seat_reads_duel():
    check(DUEL)


def test_no_ball_position_in_what_a_seat_reads_eightball():
    check(SINGLE)


def test_spec_head_camera_is_the_mount():
    m = SPORT.build(DUEL)
    cams = local.seat_spec(SPORT, DUEL, "A", m, plugin=PLUGIN)["cameras"]
    assert [c["name"] for c in cams] == ["head"], cams
    assert not any(k in cams[0] for k in (*CAMERA_POSE, "position_world")), cams[0]
    assert "torso_link" in cams[0]["body"] and cams[0]["width"] > 0 and cams[0]["fovy_deg"] > 0, cams[0]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
