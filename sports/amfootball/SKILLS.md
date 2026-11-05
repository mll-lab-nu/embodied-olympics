# amfootball platform contact skills (WS2)

The skill layer's tackle, block and ball-carrier protection for the scripted levels and the practice player. These are
platform skills: no Engineer seat gets them (seat kits hold no skill code or weights). Code: `af_skills.py`
(INTERFACES §4); measurements: `tests/scenes.py`; unit tests: `tests/test_af_ws2.py`.

## What they do

| kind | call | behaviour |
|---|---|---|
| `tackle` | `step(quat, w_b, q, qd, want, rel)`, `done()` | approach (pursue the lead point) -> gather (match the target's velocity + 1 m/s closing; arms forward and open unless the target runs at the tackler) -> wrap (side / behind: arms close; head-on: a shoulder hit without arms) and drive 1.5 m/s for 0.8 s -> release (arms back, step back 0.5 s) -> done |
| `block` | `step(quat, w_b, q, qd, want)` | walk `want` with the hands at the chest (upper arms down, forearms forward) |
| `protect` | `step(quat, w_b, q, qd, want, hold_side, stiff_arm)` | tuck as the world's hold (the free arm stays the walking policy's); `stiff_arm` = the free side holds that arm straight out |
| `loco`, `getup` | as `skills.py` | gait v1 / get-up v1 (`loco_contact.npz`, `getup_pile.npz`, `tackle.npz` are picked up if present; none shipped yet) |

All are scripted state machines over the robot's own walking policy (one call per 20 ms control step, NumPy,
deterministic). `rel = (dx, dy, vx, vy)`: the target's trunk position and ground velocity in the tackler's heading
frame. The caller's estimate goes stale between decisions: the world should extrapolate `to + tv * age` before it
rotates it into `rel` (the measurements below with an old estimate assume it). The skills hide held arms from
gait v1 themselves (it falls far more often when it sees them); the world must not hide them again.

## Measured (tests/scenes.py tackle, 8 pairs per world x 12 trials = 32 starts of each kind, gait v1, tucked carrier)

Mixed starts (the default since 11-05 06:00): head-on (the tackler 4-5.5 m ahead), side (2.5-4.5 m ahead along the
carrier's path, 1.5-2.5 m to a side) or from behind (1-1.5 m), the carrier already running at 1.0-1.8 m/s (behind:
0.8-1.2) when the tackler starts. Cells: head-on / side / behind.

| tackler | carrier down or stopped | tackler falls | both down in contact 10 s later |
|---|---|---|---|
| tackle, estimate 100 ms old (extrapolated; seeds 1 + 2, 64 starts each) | 42 % / 27 % / 6 % | 27 % / 36 % / 16 % | 0 % / 3 % / 3 % |
| tackle, true state | 53 % / 28 % / 9 % | 16 % / 38 % / 19 % | 3 % / 3 % / 3 % |
| tackle through the world's dispatch (`tackle` commands every 100 ms, 140 ms old) | 47 % / 28 % / 6 % | 31 % / 50 % / 22 % | 0 % / 0 % / 3 % |
| tackle vs a stiff-arming carrier (100 ms) | 38 % / 6 % / 16 % | 12 % / 47 % / 19 % | 6 % / 0 % / 9 % |
| AMFOOTBALL spike pursuit (walking into the carrier, no arms) | 53 % / 6 % / 0 % | 22 % / 0 % / 0 % | 6 % / 0 % / 0 % |
| spike WRAP (arms forward inside 1.2 m, not hidden) | 28 % / 6 % / 3 % | 44 % / 28 % / 25 % | 6 % / 0 % / 3 % |

Head-on the tackle hits without arms (the plain pursuit downs about as often); from the side it closes faster and
wraps, and downs four to five times as often as walking into the carrier, at the cost of the tackler falling a third
to half of the time; one tackler rarely brings a running carrier down from behind. Seed-to-seed spread of these
cells is about +-10 points. The first version's fixed starts (carrier starting
from rest: easier) gave head-on 62 % / side 59 % downs at 100 ms.

"Stopped" = the referee's forward-progress rule (in contact for 1 s, < 0.15 m beyond the second's start); it almost
never decides these runs, the rest are downs (a geom other than feet / hands on the floor). A carrier's free arm
matters: held at rest it was downed 92 % head-on, left to the walking policy (as the world's tuck) 56 %; the
stiff-arm stops nearly every side tackle.
Block (pairs pushing into each other 4 s): 4.7 % falls (hands-at-chest pose; arms forward at full reach: 20 %; arms at
rest: 0 %). Get-up v1 from a pile (20 s): under a robot lying across / along it 63-100 % within 10 s, all but one in
20 s; side by side on their sides touching (<= 0.6 m apart): 0 % (the referee's un-piling after the dead ball and the
20 s take-off handle it). Cost per call (1 core, 8 v 8 world): walking skill 145-157 us, protect ~170 us, tackle
~175-186 us, block ~185 us.

Run: `python3 sport/tests/scenes.py tackle 6 [CARRIER=tuck|stiff|walk] [TACKLER=skill|walk|spikewrap] [LAT=5 EXTRAP=1]`
inside an assembled sim (`AMFOOTBALL_TEAM_SIZE=8` until afconst reads it; `AMFB_SKILLS_EXPERIMENT=1` lets the
environment override the tackle's parameters for sweeps).

## Learned skills (work in progress)

- Tackle: `af_skills.LearnedTackle` (a residual over gait v1 + a correction of a pursuit command, trained against a
  second full T1 running gait v1 with the world's tuck; trainer /data/user/amfb-ws2/gpu/train_tackle.py, mjlab, the
  match's implicit PD). When `rl/skills/booster_t1_23dof/tackle.npz` ships (and was trained over the shipped loco.npz),
  `tackle` becomes `HybridTackle`: the scripted hit for a carrier running at the tackler, the learned tackle otherwise.
  Not shipped yet: the first runs, trained on carriers starting from rest, did not transfer to running carriers.
- Walking under contact (train_loco_ct.py: an opponent proxy body + held-arm overlays) and get-up from piles
  (train_getup_pile.py: debris bodies): fine-tunes of gait v1 / get-up v1; none beat v1 on these scenes (the walk
  crouches and slows with held arms in view; the get-up lost success on CPU), so v1 + hidden held arms stays.
