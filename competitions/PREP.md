# Pre-season checklist

What must be done before an official season starts. Each item names its source (which decision) and its done
criterion. Mark a finished item with ✅ and its PR number here; add new pre-season items here too.

Principle (2026-10-07): earlier matches were demonstrations. Official matches are all replayed on the frozen versions;
no compatibility with old results is needed.

## S1. Seed plan (source: review B12, 2026-10-07)

Most `[official]` seeds in the sports' `sport.toml` were carried over in the migration (duels 1-3, solo formats the
old graded seeds). Neither their number nor their difficulty coverage was designed; they serve demos and checks only.
Before the season, design one seed plan:

- **Number**: from the time per match, the model-call cost and the confidence the ranking needs, compute how many
  seeds each format needs (more seeds, less luck).
- **Representativeness and difficulty coverage**: measure the candidate seeds' difficulty with the reference player
  first (wind, course, opponent behaviour, execution noise are all set by the seed) and pick a set that covers easy,
  medium and hard. A few seeds are not enough: in badminton, seeds 1-20 gave the receiver of the first serve a 75 %
  win rate while seeds 21-60 were about even, so a small set can lean to one side by chance.
- **No memorizing**: draw new seeds each season, or keep part of the seeds private for the final evaluation, so that
  future models cannot have seen the answers in public recordings during training.
- **Per format**: the tools must let each format have its own official seeds (today `[official]` holds one list per
  sport, shared by its formats). This needs changes to `tools/generate.py`, `tests/contract.json` and `official()` in
  `core/grading.py`.
- **Each seed played twice with the seats swapped** (decided 2026-10-17, review SSLBIAS): every pair in a duel or a
  team match plays two matches per seed with the seats swapped, so each player sits once at A and once at B; A
  starts both (`seatings = "swap"`, `first = ["A"]`), so each player also starts once. Seat effects (e.g. A is always
  blue in soccer 5v5) and first-move effects cancel out over the matches, without extra matches. Swapping only who
  starts is not enough: in the frozen wheeled-soccer 5v5, yellow (seat B) has about a 3.5-point edge in points rate
  (2,420 mirrored matches, blue 46.5 %, 44.6-48.5 %); with only the start swapped it would always fall to the same
  player. Solo formats against a scripted opponent are unaffected (every player has the same conditions).

Done when: every format's seeds in `competitions/<season>.toml` come from this plan, with the plan's computation and
difficulty measurements recorded.

## S2. Season sports and formats (source: decision of 2026-10-06, "season and task list not settled")

Decide which sports and formats (solo or duel, control level high / low) enter the season (play is program only: the
direct play moved to branch `archive/direct-play` on 2026-10-10). Settled on 2026-10-07: archery and basketball
shooting keep their solo format only.

Multi-agent, first version (review C5, 2026-10-07):
- Main board: the head-to-head matches of every sport, heterogeneous (different models play each other); homogeneous
  matches are used for fairness checks only, never ranked.
- Team matches only with homogeneous teams (one model per team): soccer 2v2 first; basketball 3x3, soccer 5v5 and
  volleyball once they are on the new framework.
- Team play "with communication" goes on the official board; "without communication" (`RO_TEAM_CHANNEL=off`) is an
  analysis, reporting the difference.
- Each setting has its own board: no averaging across settings or sports.
- Second version: heterogeneous teams (extend `run_team.sh`), substitution experiments, communication-bandwidth steps.

## S3. Time-limit calibration (source: review B11, 2026-10-07)

Solo and duel formats both use 1800 s from the start and 300 s per review. Before the season, measure the
distribution of review times from real model matches and confirm 300 s does not stall a normal player; if it is too
tight, adjust `[timing]` in `sport.toml`.

## S4. Version-freeze check (source: competitions/README.md)

Before the first v0.2 season, add the version-freeze check: a result must carry the protocol, the core version,
each sport's revision and the player-config versions the season prescribes; a result that does not match is not
ranked.
