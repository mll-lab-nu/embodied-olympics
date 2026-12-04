# Releases and results

Every match record names the code it ran on: the sport's `revision` (`sport.toml`), the core `VERSION`
(`core/__init__.py`), the Task's release digest (`tasks/<task>/release.json`) and the Entry's `config_version`
(`players/players.toml`). A result is reproduced on the code that carries those values. Played matches keep the
revision they ran on: a rule fix applies to new matches only.

## Versions

`v1.0.1` is the published release tag. Season 1's matches ran on earlier versions of this repository; they
are named below as facts about Season 1 and identified by their commits, which are in this repository's
history.

| Version | Commit | Date | What it is |
|---|---|---|---|
| `v1.0.0-rc4` | `234d9bfdc` | 2026-11-07 | The tree of the official evaluation: the matches of the paper's Episodic and Continual boards; every real-time sport at full speed (1/1), curling and billiards turn-based |
| `v1.0.0-rc6` | `277ac4e5c` | 2026-11-07 | `v1.0.0-rc4` + full-size racing `racing-full-5.5` (the six-car race's scoring hook and broadcast view; play unchanged); the full-size racing matches of the evaluation ran on it |
| `v1.0.0` | `5f939fd64` | 2026-11-19 | Season 1's code: `v1.0.0-rc6` + full-size racing's seven-car Episodic race (format `race7`, `racing-full-5.6`; the other formats play unchanged) + the Checkpoint Evaluation (replays of saved programs against fixed opponents: seat-B variants of the fixed-opponent matches, levels used only in Checkpoint Evaluation, the growth runner) and public-release hygiene. Official levels of badminton (G1) and curling changed for Checkpoint Evaluation (`badminton-g1-15`, `curling_g1-18`); the official matches above keep the revisions they ran on |
| `v1.0.1` | the release tag | (tag pending) | `v1.0.0` + Continual Learning Wheeled Soccer: `soccer_ssl-19a`, the seven-match series of the paper ([open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5) and the series driver `tools/continual/` and the Open Ranking Protocol v1.5 (`tools/openrank`; seven matches per Continual series); fixes of other sports made after Season 1 (below); core `0.5.41`, faster real-time replies and a faster soccer_ssl step with the same results (below). The paper's series ran on commit `8ee246ec`, an earlier commit of this release; the as-run record (`releases/as_run_v1.0.1.json`) holds 86 Task releases and 33 Entries. Of the 86 Tasks, 52 are identical on `v1.0.1`, 15 have a declared successor release whose files lost internal comments or the unused hidden skill cases (section "v1.0.1: successor releases of 15 Tasks"), and 19 Athlete Tasks are retired (`releases/retired_v1.0.1.json`). Of the 33 Entries, 20 are identical and 13 are retired. Check: `python3 tools/release/identity_gate.py` and `python3 tools/release/entry_gate.py` |

The release evaluates the **Engineer** track (the agent builds the robot's control itself; [ARCHITECTURE.md](ARCHITECTURE.md),
section 4). Season 1's Athlete Task releases are retired from `tasks/`
(`releases/retired_v1.0.1.json`); `tools/generate.py` still writes them on demand into `build/tasks/`, with the same
release digests, except `drone-match-athlete-standard` (its successor release: section "v1.0.1: successor releases of 15 Tasks").

## Sport revisions per version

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

## Season 1 results at a glance

<p align="center"><img src="assets/readme/results.png" alt="Medals on the 16 medal boards of each format, and Bradley-Terry strength on an Elo scale" width="100%"></p>

As in the paper (version of 2026-12-02, Season 1), for the seven agents GPT-6 Astra, Claude Opus 5.5, Gemini 4
Argon, Kimi 3.1 Pro, DeepSeek V4.1 Flash, GLM-5.3 Flash and Claude Fable 5.2: (a) medals on the 16 medal boards of
each format (the 18 sports less tennis and beach volleyball, which award no medals); (b) strength on an Elo scale from
the official duel and team matches (dots) and from replays of saved programs (ticks). The billiards podium is shown
after a tie-break correction (the billiards standings order, next section). Which code reproduces each result:
section "Reproducing the paper".

## Season 1 results: two steps as they ran

Two steps of Season 1 in the paper used code that was not yet in `v1.0.0`; both are here, opt-in, so nothing else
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
- **Played matches** keep their revision and their results and are not re-scored. Season 1's boards ran on
  `v1.0.0-rc4` (commit `234d9bfdc`; full-size racing on `v1.0.0-rc6`, `277ac4e5c`; its seven-car Episodic race on
  `v1.0.0`, `5f939fd64`), as the table above maps.
- **Known limitation:** golden replays reproduce only on CPUs with AVX-512, and portable replays need AVX2 and FMA; the
  next version records goldens in the portable mode.

## v1.0.1: successor releases of 15 Tasks

Two clean-ups made for the public release touch files that belong to 15 Task releases of `tasks/` (and to one retired
Athlete Task). Neither changes what a seat sees, how a match is run or how it is scored:

- **Comments only** (beach volleyball, curling (G1), stunt car: all 9 of their Tasks). Comment and docstring text in
  simulator files named internal pages, review directories and a development branch; that text is gone. Every edited
  Python file has the same syntax tree once its docstrings are blanked, `sport.toml` parses to the same table,
  and the other two files are text notes (beach volleyball's `camera_lod/NOTICE.md` and `runner/README.md`).
- **Unused hidden skill cases removed** (the 9 Tasks of `tasks/` with a scripted opponent in the sports that had them,
  and the retired `drone-match-athlete-standard`). The hidden requests of the optional post-match skill diagnostic
  (`sports/*/lowlevel/cases/hidden.jsonl`; [framework/skilleval/README.md](../framework/skilleval/README.md)) never
  reached a seat and never entered a score, and no result of the paper uses them. They were part of the digest of the
  sport's private files that a Task with a scripted opponent records, so those releases change.

**Matches already played keep the release ids they ran on** (the as-run digests, `releases/as_run_v1.0.1.json`).
They are never re-scored. On `v1.0.1` each of the 86 as-run Task releases is identical (52), has a declared
successor below (15) or is a retired Athlete Task (19, `releases/retired_v1.0.1.json`); of the 33 as-run Entries, 20
are identical and 13 retired (`python3 tools/release/identity_gate.py`, `python3 tools/release/entry_gate.py`). The
as-run commit `8ee246ec` holds their exact files. **New matches use
the successor releases** below. Each successor is declared with its proof in `releases/successors_v1.0.1.json`, which
`tools/release/identity_gate.py` checks; certificates and replay reports are in `releases/equivalence/`.

The proof column says exactly what was run:

- **golden**: every golden episode of the sport replayed through the as-run release's simulator and through the
  successor's, each in its own pinned image, and compared field by field (`python3 -m framework.task.equivalence
  certify OLD NEW`); "bit-exact" means every field equal.
- **conformance**: `tools/conformance.py` on the successor (checks named in the certificate). An **equivalent** row
  has a passing run; a **golden-equivalent** row has none, for the reason given.
- Also run, not in the table: a fixed-seed in-process match of the built-in players (`tools/play_local.py`) gives the
  same final state digest on the as-run tree and on this one for curling (G1) (match and duel), stunt car (trick show), the drone (match) and baseball (match).

| Task | As-run release | Successor release | What changed | Proof |
|---|---|---|---|---|
| `baseball-match-engineer-persistent-standard` | `sha256:521bc1cff7967950…` | `sha256:ad2dcef20b60582f…` | unused hidden skill cases removed | golden-equivalent: golden 1/1 bit-exact; conformance not run (the conformance of its non-persistent twin fails identically on the as-run release (obs, numeric: pre-existing), so it was not repeated) |
| `baseball-match-engineer-standard` | `sha256:18d7ea44ccae8764…` | `sha256:e75d790c82838f13…` | unused hidden skill cases removed | golden-equivalent: golden 1/1 bit-exact; no passing conformance result (tools/conformance.py (ready, obs, manifest, numeric) was run on this successor and on the as-run release with the same outcome on both: ready and manifest pass, obs (practice and match status keys; a weight file the seat's toolkit does not declare) and numeric (sandbox and full-code digests) fail on both (pre-existing, unrelated to this change), so neither release has a passing conformance result) |
| `basketball3x3-match-engineer-persistent-standard` | `sha256:42e58e5e1a3a7067…` | `sha256:c37a073ee925e22c…` | unused hidden skill cases removed | golden-equivalent: golden 3/3 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `basketball3x3-match-engineer-standard` | `sha256:99cdd3625aa9d329…` | `sha256:0a193ac6b03e111a…` | unused hidden skill cases removed | golden-equivalent: golden 3/3 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `beachvolleyball-duel-engineer-persistent-standard` | `sha256:590bef814fc86ae7…` | `sha256:537700a6293cd3cc…` | comments only | golden-equivalent: golden 7/7 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `beachvolleyball-duel-engineer-standard` | `sha256:10f3e034eb5f5b62…` | `sha256:565225d36b26a756…` | comments only | golden-equivalent: golden 7/7 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `beachvolleyball-match-engineer-standard` | `sha256:d6962d5257a0574e…` | `sha256:c683a93302cbadd4…` | comments only and unused hidden skill cases removed | golden-equivalent: golden 7/7 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `billiards_g1-eightball-engineer-standard` | `sha256:3c51f83fb20f96cd…` | `sha256:cfcaf5f5bf5d2bb6…` | unused hidden skill cases removed | golden-equivalent: golden 3/3 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `curling_g1-duel-engineer-persistent-standard` | `sha256:599d3e2f2ad17bc5…` | `sha256:0ec21d4478226a11…` | comments only | golden-equivalent: golden 8/8 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `curling_g1-duel-engineer-standard` | `sha256:ef11e3266e4d1e4c…` | `sha256:865f3228d8059074…` | comments only | golden-equivalent: golden 8/8 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `curling_g1-match-engineer-persistent-standard` | `sha256:56e8812d20cb7019…` | `sha256:3d8ee215e3bc1908…` | comments only and unused hidden skill cases removed | golden-equivalent: golden 8/8 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `curling_g1-match-engineer-standard` | `sha256:9f6c97971d752917…` | `sha256:b4eb833349163d5e…` | comments only and unused hidden skill cases removed | golden-equivalent: golden 8/8 bit-exact; conformance not run (its conformance stack needs 44 logical CPUs (world + seats + platform seat), the release host has 32: to be run on a larger host) |
| `drone-match-engineer-standard` | `sha256:bdc203525ce63a5c…` | `sha256:98b50e078517a7af…` | unused hidden skill cases removed | golden-equivalent: golden 9/9 bit-exact; no passing conformance result (tools/conformance.py (ready, obs, manifest, numeric) was run on this successor and on the as-run release with the same outcome on both: ready, manifest and numeric pass, obs (practice and match status keys) fail on both (pre-existing, unrelated to this change), so neither release has a passing conformance result) |
| `stuntcar-trickopen-engineer-persistent-standard` | `sha256:cbff13226e2d95ea…` | `sha256:5c71aef9cb4eab71…` | comments only | equivalent: golden 4/4 bit-exact, conformance pass (`tools/conformance.py --task tasks/stuntcar-trickopen-engineer-persistent-standard --checks ready,obs,manifest,numeric ({'limits': True, 'obs': True, 'ready': True, 'manifest': True, 'numeric': True})`) |
| `stuntcar-trickopen-engineer-standard` | `sha256:3716f7671438eb2f…` | `sha256:b114bc1386eb9d65…` | comments only | equivalent: golden 4/4 bit-exact, conformance pass (`tools/conformance.py --task tasks/stuntcar-trickopen-engineer-standard --checks ready,obs,manifest,numeric ({'limits': True, 'obs': True, 'ready': True, 'manifest': True, 'numeric': True})`) |

Full digests: `releases/successors_v1.0.1.json`. The stunt car pair is also registered as frozen in the release
registry (`releases/stuntcar-trickopen-engineer*/`), the successor certified against the as-run release in one
equivalence class; the other successors stay candidate releases (a golden-equivalent proof, or a lock gap: the
match Tasks' per-match level, cannot be frozen).

The retired `drone-match-athlete-standard` (written on demand into `build/tasks/`) has the successor release
`sha256:ebaf73fd30d010bdcda1fb510c0f6323127f67abff00aaca532fe6c1a3471af0` (as-run `sha256:bb8db7669fc8b7ea3cceadfa451a1d52d289f44291551b90303558a5ae74ff74`; unused hidden skill cases removed; golden 9/9 bit-exact, conformance not run; `releases/equivalence/drone-match-athlete-standard.json`).

## Left for the next lock revision

These changes touch files that are copied into simulators, so they wait for the next lock revision of the Tasks
concerned:

- `bodies/__init__.py` still names the robot `tianji_marvin_pro` in its registry, and `bodies/servo.py` mentions it in
  a comment. The robot's files are not in this release (its licence notice required the vendor's written confirmation
  before a public release; no sport uses it); `bodies/withdrawn.py` lists it, and the tools and checks skip it.
- `sport.toml` `[modes.low.cases] hidden` still names the withdrawn hidden skill cases (section above).

Everything else left for v1.0.2 is listed in [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## The result sets

- **Season 1's boards** (Episodic and Continual, 18 sports; 7 models in Episodic, 6 of them in Continual): matches on `v1.0.0-rc4` (full-size racing:
  `v1.0.0-rc6`, its seven-car Episodic race: `v1.0.0`; commits in the table "Versions"); the Checkpoint Evaluation on
  `v1.0.0`. Two parts ran with changes that only `v1.0.1` carries: the Checkpoint Evaluation runner (extra files for a replayed program, a retry of a
  replay's start) and the billiards standings order (remaining balls read as lower-is-better). To replay one, use the commit of the version that
  carries the match record's revision (the record names its Task release digest) and follow [SEEDS.md](SEEDS.md)
  ("reproduce an official result").
- **The wheeled soccer extension** (the Episodic board open to new models, the Continual board): Season 1's
  soccer_ssl matches keep their results and their revision (`soccer_ssl-14`); every later match is scheduled by
  the Open Ranking Protocol (v1.4 until the change to v1.5, which sets seven matches per Continual series) and played on the revision current at the time (new entrants on `soccer_ssl-19a`).
  Each record names its revision; how one board combines them: [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md)
  section 8.6.
- **Continual Learning Wheeled Soccer** (the paper's six seven-match series and the offline games of their saved
  versions): `soccer_ssl-19a`, `v1.0.1` (the series ran on its earlier commit `8ee246ec`; the Task releases and Entry digests are
  the same, `releases/as_run_v1.0.1.json`); what was run: [open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5. The series driver and the Task of the series
  against the champion software are in `tools/continual/`; the analysis tools are part of the paper's materials
  ("Paper tools outside this repository" below).
- **Hidden seeds**: none is revealed with this release. A sport's hidden seeds are revealed after that sport's
  current board version closes to new entrants; until then the published commitments (`seed_commitments.json`)
  stand ([SEEDS.md](SEEDS.md), [OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md) section 6.3).

## Reproducing the paper

**What you can do today and what you cannot.** Today you can check out the commit a result ran on (table "Versions"; `v1.0.1` for the
Continual Learning Wheeled Soccer series), judge a published
match record again from its evidence (`./eo judge`), replay saved programs offline without model access (Checkpoint
Evaluation, `eo replay-controller`), and play new matches on the public development seeds. You cannot yet replay an
official match: official matches ran on hidden seeds, which are published only when a sport's board version closes
([SEEDS.md](SEEDS.md)). The match records, replays and saved programs (`<DATASET_URL>`) and the paper's analysis tools
(`<PAPER_MATERIALS_URL>`) are linked here once they are public; until then the tables below say which code each result
needs.

Which code reproduces which result of the paper. Every match record names the sport revision, core version and task
release it ran on; a result is reproduced on the version that carries them, identified by its commit (tables
above).

| Result in the paper | Code | What reproduces it |
|---|---|---|
| Season 1, Episodic and Continual (18 sports; 7 agents in Episodic, 6 of them in Continual; medal boards, strength ratings) | `v1.0.0-rc4`, `234d9bfdc` (full-size racing: `v1.0.0-rc6`, `277ac4e5c`; its seven-car Episodic race: `v1.0.0`, `5f939fd64`); the billiards standings order: `v1.0.1` (`--side-scores lower`) | the match records and their replays ([SEEDS.md](SEEDS.md), "reproduce an official result", once the hidden seeds are revealed) |
| Checkpoint Evaluation (match replay, cross replay, fixed opponents, solo and race re-runs) | `v1.0.0`, `5f939fd64` (`eo growth`, today `./eo checkpoint`); the runner's opt-in repairs (`ckptfix`): `v1.0.1` | the saved programs of the seasons; the runner's opt-in repairs as they ran (`ckptfix`, `framework/growth/runjob.py`) |
| Continual Learning Wheeled Soccer: the six seven-match series, offline cross-play of saved versions, update decomposition and CSI | `v1.0.1` (`soccer_ssl-19a`, core `0.5.41`; the series ran on its earlier commit `8ee246ec`; same Task releases and Entry digests: `releases/as_run_v1.0.1.json`) | the series records; what was run: [open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5; the series driver `tools/continual/`; the analysis tools are part of the paper's materials (below) |
| Reading of the updates between matches (seasons and series) | Season 1 (`v1.0.0-rc4`, `234d9bfdc`) and the series (`v1.0.1`) | the session records, notes and program changes of each update, with its measured change against fixed opponents (Checkpoint Evaluation; in the series, the series' fixed references); the update-reading codebook and schema are part of the paper's materials (below) |

Match records, replays and saved programs: dataset link to be added (`<DATASET_URL>`). Project page: <https://embodied-embodied-olympics.embodied-first-exam.ai>.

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
and the two Season 1 steps as they ran, the billiards standings order and the Checkpoint Evaluation repairs
(section "Season 1 results: two steps as they ran").
