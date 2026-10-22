"""kit.throwing: the throwing events (shot put, discus, hammer, javelin) as one sport with configurations.
The thrower is the robot library's Unitree G1 (kit.throwing.robot); at the low level the players drive all its joints, at the high level they ask
for a stance and a release.

A sport's plugin builds a ThrowEvent from its sport.toml [spec] and calls make_sport; everything else is here:
  event.py   the event as data (implement, venue, robot, wind, scatter, scripted levels and techniques)
  venue.py   the throwing area (and the shot put's stop board) and the landing rules, one function per rule
  style.py   rules on how the implement is thrown (the shot put from the neck, the javelin over the shoulder)
  series.py  the series of trials of a final (World Athletics TR 25)
  world.py   one trial in MuJoCo: the robot on its feet, release, flight, first contact
  technique.py  a technique as data (key poses, release, stance) -> a low-level command
  library.py the high level's throws: each technique's release as its release time shifts
  field.py   the scripted athletes of the single format
  boss.py    its BOSS level: privileged scripted athletes (the true wind, a table of their throws, rehearsals)
  scene.py   markings, windsocks, the landing peg and the athlete's cameras
  sport.py   the match, the action layers and the sport (contract ②)
"""
from kit.throwing.event import Implement, ThrowEvent, disc, hammer, javelin, shot  # noqa: F401
from kit.throwing.sport import make_sport  # noqa: F401
from kit.throwing.venue import Venue  # noqa: F401
