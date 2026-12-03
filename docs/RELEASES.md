# Releases and results

Every match record names the code it ran on: the sport's `revision` (`sport.toml`), the core `VERSION`
(`core/__init__.py`), the Task's release digest (`tasks/<task>/release.json`) and the Entry's `config_version`
(`players/players.toml`). A result is reproduced on the code that carries those values; the tags below are where
to find it. Played matches keep the revision they ran on: a rule fix applies to new matches only.

## Tags

| Tag | Date | What it is |
|---|---|---|
| `v1.0.0-rc4` | 2026-11-07 | The tree of the official evaluation: the matches of the paper's Episodic and Continual boards; every real-time sport at full speed (1/1), curling and billiards turn-based |
| `v1.0.0-rc6` | 2026-11-07 | `v1.0.0-rc4` + full-size racing `racing-full-5.5` (the six-car race's scoring hook and broadcast view; play unchanged); the full-size racing matches of the evaluation ran on it |
| `v1.0.0` | 2026-11-19 | The first edition's code: `v1.0.0-rc6` + full-size racing's seven-car Episodic race (format `race7`, `racing-full-5.6`; the other formats play unchanged) + the Checkpoint Evaluation (replays of saved programs against fixed opponents: seat-B variants of the fixed-opponent matches, levels used only in Checkpoint Evaluation, the growth runner) and public-release hygiene. Official levels of badminton (G1) and curling changed for Checkpoint Evaluation (`badminton-g1-15`, `curling_g1-18`); the official matches above keep the revisions they ran on |
| `v1.0.1` | (tag pending) | `v1.0.0` + Continual Learning Wheeled Soccer: `soccer_ssl-19a`, the seven-match series of the paper ([open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5) and the series driver `tools/continual/` and the Open Ranking Protocol v1.5 (`tools/openrank`; seven matches per Continual series); fixes of other sports made after the first edition (below); core `0.5.41`, faster real-time replies and a faster soccer_ssl step with the same results (below). The paper's series ran on commit `8ee246ec`, an earlier commit of this release; every Task release digest and every Entry digest of tag `v1.0.1` equals the as-run value (`releases/as_run_v1.0.1.json`; check: `python3 tools/release/identity_gate.py` and `python3 tools/release/entry_gate.py`) |

The release evaluates the **Engineer** track only (the agent builds the robot's control itself; [ARCHITECTURE.md](ARCHITECTURE.md), "Tracks").
The Athlete track's tasks are not in `tasks/`: the generator writes them on demand into `build/tasks/` (`./eo run
--task <sport>-<format>-athlete`), with the same release digests as on the as-run commit; no board ranks them.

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
  badminton, baseball, basketball) is `ghcr.io/mll-lab-nu/eai-olympiad-native:0.1.0`: `ghcr.io/mll-lab-nu/eai-olympiad:0.1.0`
  plus one layer with the native modules (soccer_ssl's matches against the champion software:
  `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0`, the practice player's image plus the same layer); the other sports keep their images and run the same code on its Python path.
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
- **Played matches** keep their revision and their results and are not re-scored. The first edition's boards are reproduced
  from tag `v1.0.0-rc4` (full-size racing: `v1.0.0-rc6`; its seven-car Episodic race: `v1.0.0`), as the table above maps.
- **Known limitation:** golden replays reproduce only on CPUs with AVX-512, and portable replays need AVX2 and FMA; the
  next version records goldens in the portable mode.

## The result sets

- **The first edition's boards** (Episodic and Continual, 18 sports; 7 models in Episodic, 6 of them in Continual): matches on `v1.0.0-rc4` (full-size racing:
  `v1.0.0-rc6`, its seven-car Episodic race: `v1.0.0`); the Checkpoint Evaluation on `v1.0.0`. Two parts ran with
  changes that no tag carries yet: the Checkpoint Evaluation runner (extra files for a replayed program, a retry of a
  replay's start) and the billiards standings order (remaining balls read as lower-is-better). To replay one, check out the tag that carries the match
  record's revision and follow [SEEDS.md](SEEDS.md) ("reproduce an official result").
- **The wheeled soccer extension** (the Episodic board open to new models, the Continual board): the first edition's
  soccer_ssl matches keep their results and their revision (`soccer_ssl-14`); every later match is scheduled by
  the Open Ranking Protocol (v1.4 until the change to v1.5, which sets seven matches per Continual series) and played on the revision current at the time (new entrants on `soccer_ssl-19a`).
  Each record names its revision; how one board combines them: [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md)
  section 8.6.
- **Continual Learning Wheeled Soccer** (the paper's six seven-match series and the offline games of their saved
  versions): `soccer_ssl-19a`, tag `v1.0.1` (the series ran on its earlier commit `8ee246ec`; the Task releases and Entry digests are
  the same, `releases/as_run_v1.0.1.json`); what was run: [open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5. The series driver and the Task of the series
  against the champion software are in `tools/continual/`; the analysis tools are part of the paper's materials
  ("Paper tools outside this repository" below).
- **Hidden seeds**: none is revealed with this release. A sport's hidden seeds are revealed after that sport's
  current board version closes to new entrants; until then the published commitments (`seed_commitments.json`)
  stand ([SEEDS.md](SEEDS.md), [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md) section 6.3).

## Reproducing the paper

**What you can do today and what you cannot.** Today you can check out the tag a result ran on, judge a published
match record again from its evidence (`./eo judge`), replay saved programs offline without model access (Checkpoint
Evaluation, `eo replay-controller`), and play new matches on the public development seeds. You cannot yet replay an
official match: official matches ran on hidden seeds, which are published only when a sport's board version closes
([SEEDS.md](SEEDS.md)). The match records, replays and saved programs (`<DATASET_URL>`) and the paper's analysis tools
(`<PAPER_MATERIALS_URL>`) are linked here once they are public; until then the tables below say which code each result
needs.

Which code reproduces which result of the paper. Every match record names the sport revision, core version and task
release it ran on; a result is reproduced on the tag that carries them (tables above).

| Result in the paper | Code | What reproduces it |
|---|---|---|
| Episodic and Continual seasons of the first edition (18 sports; 7 agents in Episodic, 6 of them in Continual; medal boards, strength ratings) | `v1.0.0-rc4` (full-size racing: `v1.0.0-rc6`; its seven-car Episodic race: `v1.0.0`) | the match records and their replays ([SEEDS.md](SEEDS.md), "reproduce an official result", once the hidden seeds are revealed) |
| Checkpoint Evaluation (match replay, cross replay, fixed opponents, solo and race re-runs) | `v1.0.0` (`eo growth`) | the saved programs of the seasons; the runner's opt-in repairs as they ran (`ckptfix`, `framework/growth/runjob.py`) |
| Continual Learning Wheeled Soccer: the six seven-match series, offline cross-play of saved versions, update decomposition and CSI | `v1.0.1` (`soccer_ssl-19a`, core `0.5.41`; the series ran on its earlier commit `8ee246ec`; same Task releases and Entry digests: `releases/as_run_v1.0.1.json`) | the series records; what was run: [open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5; the series driver `tools/continual/`; the analysis tools are part of the paper's materials (below) |
| Reading of the updates between matches (seasons and series) | the first-edition seasons (`v1.0.0-rc4`) and the series (`v1.0.1`) | the session records, notes and program changes of each update, with its measured change against fixed opponents (Checkpoint Evaluation; in the series, the series' fixed references); the update-reading codebook and schema are part of the paper's materials (below) |

Match records, replays and saved programs: dataset link to be added (`<DATASET_URL>`). Project page: <https://olympics.embodied-first-exam.ai>.

### Paper tools outside this repository

This repository holds what is needed to play official matches. The paper also uses the tools below; they belong to
the paper's materials (`<PAPER_MATERIALS_URL>`, link to be added). The results they produce can be checked against the
published tables and match records; replaying official matches needs the hidden seeds, which are revealed when a
sport's board version closes ([SEEDS.md](SEEDS.md)).

- **Series files of the six series**: they name hidden seed positions and are published once the sport's hidden seeds
  are revealed (the series' competition records are in `tools/continual/as_run/`; practice series files in
  `tools/continual/examples/`).
- **Offline cross-play driver**: the game lists of the 19-cell version grid, the first-against-last cells and the
  fixed-reference games, over `eo replay-controller`, which is in this repository.
- **Update decomposition and CSI**: the scripts that compute the two-factor decomposition, first against last and
  the Competitive Self-Improvement score from the cross-play games.
- **Fixed-reference levels** of the series' saved versions and their statistical analysis.
- **Continual board builder**: the page of series results built from the match records.
- **Update-reading codebook and schema**: the form that the model readers filled for every update between matches.

In this repository: the series driver and the Task of the series against the champion software (`tools/continual/`),
and the two first-edition steps as they ran, the billiards standings order and the Checkpoint Evaluation repairs
(section "First-edition results: two steps as they ran").
