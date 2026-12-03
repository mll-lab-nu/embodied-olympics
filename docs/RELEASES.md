# Releases and results

Every match record names the code it ran on: the sport's `revision` (`sport.toml`), the core `VERSION`
(`core/__init__.py`), the Task's release digest (`tasks/<task>/release.json`) and the Entry's `config_version`
(`players/players.toml`). A result is reproduced on the code that carries those values; the tags below are where
to find it. Played matches keep the revision they ran on: a rule fix applies to new matches only.

## Tags

| Tag | Date | What it is |
|---|---|---|
| `v1.0.0-rc4` | 2026-11-07 | The tree of the official evaluation: the matches of the paper's Episodic and Continual boards, all in real time (1/1) |
| `v1.0.0-rc6` | 2026-11-07 | `v1.0.0-rc4` + full-size racing `racing-full-5.5` (the six-car race's scoring hook and broadcast view; play unchanged); the full-size racing matches of the evaluation ran on it |
| `v1.0.0` | 2026-11-19 | The paper's code: `v1.0.0-rc6` + full-size racing's seven-car Episodic race (format `race7`, `racing-full-5.6`; the other formats play unchanged) + the Checkpoint Evaluation (re-tests of saved programs against fixed opponents: seat-B variants of the fixed-opponent matches, re-test-only levels, the growth runner as it ran) and public-release hygiene. Official levels of badminton (G1) and curling changed for the re-tests (`badminton-g1-15`, `curling_g1-18`); the official matches above keep the revisions they ran on |
| `v1.0.1` | (this release) | `v1.0.0` + the wheeled soccer (RoboCup SSL) extension: `soccer_ssl-19a` and the Open Ranking Protocol v1.4 (`tools/openrank`, [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md)); fixes of other sports made after the paper (below); core `0.5.41`, faster real-time replies and a faster soccer_ssl step with the same results (below) |

**Next revision batch** (with the next task locks): `bodies/tianji_marvin_pro` (Tianji Marvin Pro, a test-use body
no sport uses) is removed; it stays in `v1.0.0` and `v1.0.1`, whose task locks name `bodies/__init__.py`.

The release evaluates the **Engineer** track only (the agent builds the robot's control itself; README "Two tracks").
The Athlete track's tasks are in the repository and run, but no board ranks them.

## Sport revisions per tag

| Sport | `v1.0.0-rc4` | `v1.0.0` | `v1.0.1` |
|---|---|---|---|
| Robot soccer 3 v 3 HSL (duel, team) | soccer-rc-30 | soccer-rc-30 | **soccer-rc-33** |
| Wheeled robot soccer SSL 11 v 11 | soccer_ssl-14 | soccer_ssl-14 | **soccer_ssl-19a** |
| Drone racing | drone-race-22 | drone-race-22 | drone-race-22 |
| Rocket stunt car | stuntcar-24 | stuntcar-24 | **stuntcar-29** |
| Badminton (G1) | badminton-g1-13 | **badminton-g1-15** | **badminton-g1-17** |
| Baseball | baseball-g1-15 | baseball-g1-15 | baseball-g1-15 |
| Javelin | javelin-24 | javelin-24 | javelin-24 |
| Curling (G1) | curling_g1-16 | **curling_g1-18** | curling_g1-18 |
| Billiards (G1) | billiards_g1-12 | billiards_g1-12 | billiards_g1-12 |
| Full-size racing | racing-full-5.3 (`v1.0.0-rc6`: 5.5) | **racing-full-5.6** | racing-full-5.6 |
| Basketball 3x3 | basketball3x3-low-20 | basketball3x3-low-20 | basketball3x3-low-20 |
| Tennis (G1) | tennis_g1-11 | tennis_g1-11 | tennis_g1-11 |
| American football 8 v 8 | amfootball-4 | amfootball-4 | amfootball-4 |
| Table tennis (G1) | g1tt-13 | g1tt-13 | g1tt-13 |
| Sprint, hurdles | athletics-12 | athletics-12 | athletics-12 |
| Beach volleyball | beachvolleyball-35 | beachvolleyball-35 | beachvolleyball-35 |

Core `0.5.40` in `v1.0.0-rc4` and `v1.0.0`, `0.5.41` in `v1.0.1`. Bold: changed since the column before. What each revision changed: the sport's README
("Revision history") or its `sport.toml` `revision` comment.

## First-edition results: two steps as they ran

Two steps of the paper's first edition used code that was not yet in `v1.0.0`; both are here, opt-in, so nothing else
changes:

- **Billiards standings order.** Billiards' side scores are the balls left (lower is better). The published billiards
  tables were aggregated with the definition's `aggregate.side_scores = "lower"` (`eo comp define --side-scores
  lower`), under which points_table@1's score difference is against - for. Without it every definition aggregates as
  before. No match is re-scored: only the order of entrants level on points can differ.
- **Checkpoint Evaluation repairs.** Some re-test jobs ran with the runner's opt-in `ckptfix` (framework/growth/runjob.py):
  files the snapshot rule had left out put back (sha256-checked against the official match's copy), the frozen
  launcher's `start` retried until the world accepts it, or the last deploy's process started when the post-match
  `controller.toml` cannot start. A job without `ckptfix` runs as before.

## v1.0.1: real-time speed-up (core 0.5.41)

- **What changed.** A real-time match's replies are composed, encoded, sent and read faster, and soccer_ssl's world
  step runs mostly in native code; the G1 sports' joint PD step runs in one native call (CHANGELOG.md, 0.5.41). The
  world image of soccer_ssl and of the G1 sports (table tennis, tennis, beach volleyball, sprint, hurdles, javelin,
  badminton, baseball, basketball) is `eai-olympiad-native`: `eai-olympiad:0.1.0` plus one layer with the native
  modules; the other sports keep their images and run the same code on its Python path.
- **Results are bit-identical** to the previous revision under the same float mode: for every real-time sport the
  replies are byte-identical and delivered faster; soccer_ssl's world state and every seat's observation are equal at
  every step of its golden matches (portable float mode; `tools/realtime/release_gate.sh`), and so are every G1
  sport's golden matches with the native PD step on and off.
- **More acts per step on fast machines.** A program now gets its reply sooner after each control-step boundary, so on
  fast machines programs can act more often per control step than under the previous revision, close to one act per
  10 ms step; on older server CPUs the rate rises the most (frozen-program soccer_ssl duels on an AMD EPYC 7V13: about
  0.43 acts per step before, about 0.93 after).
- **Switches.** Each speed-up has an environment switch (`EO_FASTENC`, `EO_FASTDEC`, `EO_KEEPALIVE`, `EO_WIRE`,
  `EO_NATIVE_TRAJ`, `EO_NATIVE_STEP`, `EO_NATIVE_PD`; docs/ENV.md); with a switch at `0` or a native module
  missing, the previous path runs. `EO_EARLY_FINISH=1` adds an optional early request-id finish (off by default). final.json `runtime` records what a match ran with.
- **Played matches** keep their revision and their results and are not re-scored. The paper's boards are reproduced
  from tag `v1.0.0-rc4` (full-size racing: `v1.0.0-rc6`), as the table above maps.
- **Known limitation:** golden replays reproduce only on CPUs with AVX-512, and portable replays need AVX2 and FMA; the
  next version records goldens in the portable mode.

## The two result sets

- **The paper's boards** (Episodic and Continual, 18 sports, 7 models): matches on `v1.0.0-rc4` (full-size racing:
  `v1.0.0-rc6`, its seven-car Episodic race: `v1.0.0`); the Checkpoint Evaluation on `v1.0.0`. To replay one, check out the tag that carries the match
  record's revision and follow [SEEDS.md](SEEDS.md) ("reproduce an official result").
- **The wheeled soccer extension** (the Episodic board open to new models, the Continual board): the paper's
  soccer_ssl matches keep their results and their revision (`soccer_ssl-14`); every later match is scheduled by
  the Open Ranking Protocol v1.4 and played on the revision current at the time (new entrants on `soccer_ssl-19a`).
  Each record names its revision; how one board combines them: [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md)
  section 8.6.
- **Hidden seeds**: none is revealed with this release. A sport's hidden seeds are revealed after that sport's
  current board version closes to new entrants; until then the published commitments (`seed_commitments.json`)
  stand ([SEEDS.md](SEEDS.md), [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md) section 6.3).
