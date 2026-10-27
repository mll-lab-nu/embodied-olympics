import os, time, json
os.environ["RO_INLINE_PLATFORM"] = "1"
from core.sport import MatchConfig
import plugin as P
cfg = MatchConfig(sport="badminton_g1", format="match-l1", seats=("A",), seed=1, level=1, action_level="high")
m = P.SPORT.build(cfg)
t0 = time.time()
for i in range(int(os.environ.get("STEPS", "1500"))):
    for side, c in m.platform_commands(m.k, True):
        r = m.apply(side, c)
        if r: print('platform', m.k, c.get("kind"), r)
    ev = m.step()
    for e in ev:
        if e.get("kind") != "fall": print(m.k, e)
    ph = m.phase()
    if ph.state != "playing":
        print("phase", ph.state, ph.reason, m.scores())
        if ph.state == "finished": break
        m.resume()
print("steps", m.k, "wall", round(time.time() - t0, 1), m.scores())
print(json.dumps(m.opp.log, default=str)[:1500])
print({k: v for k, v in m.final_fields().items() if k in ("hits", "falls", "feet_moved_m", "shots")})
