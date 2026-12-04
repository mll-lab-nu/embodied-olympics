# Continual Learning series (v1.0.1)

A Continual Learning series is K matches of one persistent Task played back to back. Every entrant keeps its workspace
from match to match: version k is the program it carried out of match k. The v1.0.1 Wheeled Soccer (RoboCup SSL)
series in the paper ran this way with K = 7. This directory holds what is needed to run such a series:

| File | What |
|---|---|
| `series.py` | the series driver, run as `./eo series` (`check`, `plan`, `run`, `status`, `retry`; `./eo series --help`): one series file in, K matches through the Runner on the compose or apptainer backend (Slurm or local) |
| `champion_task.py` | writes the Task of the series against the champion software (TIGERs Mannheim's Sumatra) |
| `examples/trial_series.json` | a no-model trial: the built-in reference program in both seats, 2 matches (run this first) |
| `examples/duel_series.json` | practice: two models, 3 matches on the duel Task's three public dev seeds, seats alternating, both workspaces kept |
| `examples/champion_series.json` | practice: one model against the champion software, 7 matches on public dev seeds 1-7 |
| `examples/practice_competition_*.json` | the practice competition records the examples use (`"official": false`; their brief goes into every seat's instruction); a series file names its record relative to its own directory: copy both together |
| `as_run/competition_*_v1.0.1.json` | records of the paper's series, kept verbatim as run (`"official": true`); evidence, not something to run (see the end of this page) |
| `tests/test_series.py` | unit tests on the fake backend |

Each match is an ordinary persistent Fixture. The Runner judges and records it as `eo run` does; the driver adds no
rule of its own. Every series you run from the examples is practice: public dev seeds give unofficial results, and
the seats are told so. Official series (hidden seeds) are run by the operator (docs/ENTERING.md).

## Before you start: machine, time, cost

| | Duel (two models) | Against the champion software (one model) |
|---|---|---|
| Machine | one Linux host with Docker, about 48 vCPUs (two seats of 16, the world 12, the system 2) | about 40 vCPUs (one seat of 16, the champion software 8 of its own) |
| One match | up to 1 h of preparation per seat, then the match in real time (two halves and a 10 min break); about 1.5-2 h, at most 2.9 h (the Task's wall bound) | the same |
| Seven matches | about 10-14 h, one match at a time | the same |
| Model cost | every match is one seat-match per model: on a subscription about 1-1.5 % of a Pro account's week for a frontier model ([OPEN_RANKING_PROTOCOL.md](../../docs/OPEN_RANKING_PROTOCOL.md), section 10), so 7-10 % for a series | one model |
| Disk | each match keeps its Run, the seats' file captures and raw model traffic (`save_everything`), and each line's carried workspace (up to 20 GiB) | the same |

The software it needs: the simulator images (docs/QUICKSTART.md, section 0), the pinned Harbor fork for model seats
(`HARBOR`, same section), and your own model access. The example entries `astra62-sub` and `fable52-cc322` are the
paper's rows of `players/players.toml` and run on their owner's subscriptions: put your own entries in the series file
and pass your own credential files.

**A trial run without a model** first: `examples/trial_series.json` puts the built-in reference program (`oracle`) in
both seats for two matches. It needs no credentials and no Harbor fork, and it checks the host, the images, the
backend, the carry of each workspace from match 1 to match 2 and the series feed in about an hour (a second trial
takes a new `--state` and a new `--runs-dir`: the driver never plays a match beside a valid Run of the same series):

```
./eo series check  tools/continual/examples/trial_series.json
./eo series run    tools/continual/examples/trial_series.json --state state/T1 --runs-dir runs
./eo series status --state state/T1
```

## Run a series

Commands run from the repository root (`./eo series` runs `tools/continual/series.py`; `./eo series --help` lists
every option):

```
./eo series check  tools/continual/examples/duel_series.json   # the file, its Task, its entries
./eo series plan   tools/continual/examples/duel_series.json   # seats and seed of every match
./eo series run    tools/continual/examples/duel_series.json --state state/P1 --runs-dir runs \
    --credential astra62:CODEX_ACCESS_TOKEN=$HOME/.config/eo/astra62.env \
    --credential astra62:CODEX_ACCOUNT_ID=$HOME/.config/eo/astra62.env \
    --credential fable52:CLAUDE_CODE_OAUTH_TOKEN=$HOME/.config/eo/fable52.env
./eo series status --state state/P1
```

This runs on this host's Docker (`--backend compose`, the default). On a cluster add `--backend apptainer --scheduler
slurm --site my_site.toml` (`--scheduler local` runs on this host's apptainer); the site file's template is
`framework/backends/apptainer_site.example.toml` (docs/QUICKSTART.md, apptainer section). Use your own entries and
credential files: the two entries above are the paper's (`players/players.toml`).

- **A credential follows its entrant.** `--credential NAME:VAR=FILE[:VARIABLE]` gives entrant NAME's seat VAR from FILE in
  every match, whichever seat it plays. Only paths are passed; the backend reads the value. Keep each FILE outside the
  repository, in `~/.config/eo/` (mode 700, each file 600; docs/QUICKSTART.md section 0): the driver refuses to
  start (exit 2) when one can be read by its group or by other users, or lies inside the repository.
- **Other options of `run`:** `--env-file FILE` (environment for the backend, as `eo run`), `--entry-record FILE|DIR`
  (eo-entry/1 records to keep beside the Runs), `--preflight dev|official` (the Runner's checks before a match),
  `--video` (render each match's broadcast video). `status --json` prints the whole state.
- **Stop, resume.** `touch state/P1/STOP` stops the series before its next match (exit 5). To go on, remove the file
  (`rm state/P1/STOP`) and start the same `run` command again: the driver goes on after the last valid match. Ctrl-C
  or SIGTERM stops the running match (its Run is void, exit 130); that try does not count, and the same command plays
  the match again from the same carry-in. If the driver dies between a Run and the state, the next start finds the
  sealed Run and adopts a valid one (never played twice).
- **A resumed series is the same series.** The state records the series file (without `title` and `notes`), the Task
  release and the entries it started with; a start with other ones is refused (exit 2). A changed series, or the
  protocol's replay of a void series, takes a new state directory, and a replay also a new `--runs-dir` (the driver
  never plays a match beside a valid Run of the same series and match it finds there). One driver at a time holds a
  state directory. A state directory that holds a series' records (`fixtures/`, `manifests/`, `series.log`) but no
  `state.json` is refused (exit 2): restore `state.json`, or use a new `--state` directory; a `state.json` that is
  not a series state, or a state directory that cannot be written, is refused the same way.
- **A match lost to your side.** A backend that cannot be made (a wrong site file), a Runner error (a missing image),
  a Run that ended before its match started on a platform fault of the whole match (a provisioning error, a world
  that would not start: an infrastructure outage) or any other error stops the driver with exit 6 and one line
  naming the cause; the try does not count, and the same command plays the match again from the same carry-in once
  the cause is fixed. Each such stop is its own exit 6; from the third in a row for one match the line says the
  infrastructure is still failing. A fault of one seat or side before the start (a seat whose harness or login never
  comes up, `platform:no_session`; a no-show) is that entrant's and counts as a try, as does a Run whose match
  started and that the Runner judged void. A match that did use up its tries
  on voids you know came from your side (a broken host, say) can be cleared and played again:
  `./eo series retry --state state/P1 --match K --note "why"`. Every later match that has started is cleared with
  it, so the lines are played again from match K on; this is refused when match K or any later match holds a valid
  verdict (a written verdict stays final). The note goes into the matches' history and the series log.
- **Run long series under tmux or nohup.** In `tmux` a dropped ssh session changes nothing: the session and the
  driver go on. Under `nohup` (the hang-up is ignored) the driver also plays on, its output in `nohup.out`. A driver
  started in a bare ssh shell is stopped by the hang-up, cleanly, as on SIGTERM: the Run is sealed and judged void,
  its job cancelled, the try not counted, exit 130; start the same command again. One killed without warning (an out-of-memory kill, a reboot of the login node) can leave a Slurm job playing the
  match. The next start then refuses (exit 2) with one line naming the job. The job must be gone before the match is
  played again: cancel it (`scancel <job>`) or let it end, then start the same command with `--abandon-running` (that
  Run counts as no result, the match is played again). The driver asks the scheduler and refuses while the job is
  still listed; when the scheduler cannot tell (it does not answer), check it yourself (`squeue -j <job>`) and add
  `--abandon-unverified`. Start the driver in `tmux new -s series` (or `nohup ./eo series run ... &`).
- **A snapshot left on a cluster.** With apptainer, if a match's carry-out was not collected, the driver stops with
  `eo collect <run_id>`; run that (`./eo collect <run_id> --site my_site.toml`) and start the series again.
- **Replay the saved versions afterwards** (Checkpoint Evaluation, model access cut):
  `./eo checkpoint lines state/P1 --series --sport soccer_ssl --tree . --out L.json` makes one line per model entrant
  from the state directory, then `./eo checkpoint plan --lines L.json ...` (docs/QUICKSTART.md, section 1).

Exit codes of `run`:

| Code | Meaning |
|---|---|
| 0 | the series is done: at least K - 1 valid matches |
| 2 | refused to start, with one line on stderr: a bad series file, a Task that is not written yet, a state directory of another series or of other inputs, another driver on it, a Run left running as a job by a driver that died (`scancel` it; once it is gone, `--abandon-running`) |
| 3 | stopped at a match without a result (`"no_result": "stop"`) |
| 4 | the series is void: fewer than K - 1 valid matches |
| 5 | the STOP file is present: remove it (`rm state/P1/STOP`) and start the same command again |
| 6 | stopped by an error that is no match result (backend, Runner, docker, a Run that ended before its match started on a platform fault; the line names it): nothing counted; fix it and start the same command again |
| 130 | stopped by the operator (SIGINT / SIGTERM / SIGHUP): the try does not count; start the same command again |

`check`, `plan`, `status` and `retry` exit 0, or 2 with one line on stderr.

## What the driver does

- **Seats.** With two entrants, the first takes seat A in matches 1, 3, 5, 7 and seat B in 2, 4, 6 (`"seats":
  "alternate"`), as the Open Ranking Protocol v1.5 (K = 7) has it: list a newcomer first in its 1st, 3rd, ... series
  and second in its 2nd, 4th, ... series. One entrant plays its Task's one seat against the platform's opponent.
- **Workspace.** Each entrant has its own line `L-<name>`. Match k carries in the snapshot of that entrant's seat in
  the previous valid match, whichever seat it played there (match 1: empty). The seats are told "match k of K" from
  match 1, and a line keeps its opponent code.
- **Seeds.** Match k uses the k-th seed of the series file. A public dev seed makes an unofficial (ad-hoc) Fixture, and
  the seats' brief says "unofficial results" whatever the competition record says. A hidden seed reference
  (`hidden-pool/<cell>/<i>`, with `"competition"`) makes an official one; the Runner resolves it from the operator's
  private seed set (`RO_SEEDS_DIR`, docs/SEEDS.md). The driver never reads a seed value. An official series never
  repeats a hidden reference (`check` refuses it); `check` notes repeated dev seeds.
- **Voids.** The Runner runs a Fixture at most `max_runs` times in all (a void Run is run again on the same seed). If
  no valid Run comes out, the driver plays the match again as a new Fixture from the same carry-in on the same seed,
  up to `max_tries` Fixtures (with both at 2, a match can take four Runs). After that, as the Open Ranking Protocol
  says (section 5.3 rule 7), the match is `no_result` and skipped: the lines keep their last valid match. The next
  match takes its own seed and seats (by match number) but carries the next workspace position (the number of valid
  matches so far + 1), so after a skipped match 2, match 3 is "position 2". A series with fewer than K - 1 valid
  matches ends `void` (the protocol replays it once from the fresh state, in a new state directory and a new runs
  directory).
  `"no_result": "stop"` stops the series at such a match instead (exit 3), as the paper's series were run and as the
  shipped example files do: the operator looks at the match and decides (`retry`, or go on with `"skip"` in a new
  state directory). `"skip"` is the default because it is the protocol's rule.
- **Series feed.** `"series_feed": "on"` (the default, as `eo run`) gives each seat, before match k + 1, the broadcast
  video, statistics and own records of match k at `/app/series` (framework/run/series_feed.py). `"off"` gives none.
- **Records.** `"save_everything": true` (the default) keeps the seats' file captures and raw model traffic of every
  match (framework/run/fullsave.py), as an official fixture does. After a valid match the driver first records it in
  the state, then writes a sha256 manifest of the match's fixture directory to `<state>/manifests/`; it never writes
  into a Run. Each match's Runs are under `--runs-dir`, at the `run_id` that `status` prints.

## Series file (`eo-series/1`)

Types are strict: `check` refuses a string where a boolean or a number belongs.

| Key | Meaning |
|---|---|
| `schema`, `id` | `"eo-series/1"`; letters, digits and `-` |
| `title`, `notes` | free text (not part of what a resume compares) |
| `task` | a Task id (`tasks/<id>`) or key; it must allow persistent matches |
| `matches` | K, the number of matches (7 under the Open Ranking Protocol v1.5) |
| `entrants` | `[{"name", "entry"}]`, one or two; `entry` = a `players/players.toml` id or an eo-entry/1 file |
| `seats` | `alternate` (default) or `fixed` |
| `first` | the side that moves first in every match, one of the Task's choices (default: the Task's own) |
| `seeds` | `{"dev": [...]}` (public dev seeds of the Task) or `{"hidden": ["hidden-pool/<cell>/<i>", ...], "competition": ID}` |
| `level`, `platform_cpus` | the platform opponent's level (`RCB_LEVEL`) and its own CPUs (`RCB_PLATFORM_CPUS=last:N`) |
| `draws` | `true`: a level match at full time is a draw (no shoot-out) |
| `series_feed`, `save_everything` | see above (`"on"`/`"off"`; `true`/`false`) |
| `max_runs`, `max_tries` | Runs per Fixture in all (default 2), Fixtures per match (default 2) |
| `no_result` | `skip` (default: the protocol's rule) or `stop` |
| `competition_record` | an eo-competition/1 record; a relative path is read relative to the series file's directory (copy the record with the series file, or give its full path: `check` says where it looked); the driver fills in its Task, entrants and pair |

State directory: `state.json` (`eo-series-state/1`: the series' status `running`, `done`, `void`, `stopped`,
`stopped_by_operator`, `interrupted`, `error` (with the cause) or `reset` (after `retry`); the inputs it started with; per match its status `valid`, `void` or
`no_result`, tries, seats, fixture, Run), `series.log`, `fixtures/<id>-m<k>-t<n>.json` (every Fixture as sealed, n
counting all Fixtures of the match), `manifests/m<k>.sha256`, `.lock`, `STOP`.

## Against the champion software

The opponent is TIGERs Mannheim's Sumatra (the soccer_ssl practice player), run unmodified as a black box in the
platform seat (level 4). The practice player runs from `ghcr.io/mll-lab-nu/embodied-olympics:soccer-ssl-sumatra-1.0.1`; matches
against the champion software run in `ghcr.io/mll-lab-nu/embodied-olympics:soccer-ssl-champion-1.0.1` (the same plus the
native layer), which the champion Task pins. Write its Task first, then run the series:

```
./eo images pull soccer-ssl-champion     # the champion world, the practice player and the seat base
python3 tools/continual/champion_task.py     # writes tasks/soccer_ssl-match-engineer-persistent-standard__opponent-sumatra
./eo series run tools/continual/examples/champion_series.json --state state/C1 --runs-dir runs \
    --credential astra62:CODEX_ACCESS_TOKEN=$HOME/.config/eo/astra62.env \
    --credential astra62:CODEX_ACCOUNT_ID=$HOME/.config/eo/astra62.env
```

`champion_task.py` builds the Task with the generator itself. It changes only the world image (the Sumatra image,
pinned in `tools/images/digests.json`), the public dev seeds (1-10) and the texts that name the opponent. It checks the
Task's release digest against the one the paper's series ran on (`AS_RUN_RELEASE`): it prints `"as_run": true` and
exits 0 when they match, and exits 1 when they differ (`--allow-other-release` writes the Task anyway, for practice on
a changed tree). The generator has no variant input for an image, a seed list or the opponent's wording, so the script
wraps six generator steps for that one call and restores them afterwards (the module text says why); a later
generator revision should take these as inputs.

## The v1.0.1 series as run (the paper)

These are records of what was run, not files to run. `as_run/competition_continual_v1.0.1.json` and
`as_run/competition_champion_v1.0.1.json` are the two competition records verbatim. Their `tasks` entry is the
record template's (the duel key in both); the driver replaces it with the series' Task at run time, as it does for
the practice records.

- Task releases: the series ran on commit `8ee246ec` (soccer_ssl-19a, core 0.5.41; docs/RELEASES.md). The duel Task
  `soccer_ssl-duel-engineer-persistent-standard` has the same release digest on `v1.0.1`. The champion Task above is
  not committed: `tools/continual/champion_task.py` writes it on demand and checks that its release digest is the
  as-run one.
- Duel series: 7 matches, seats alternating, both workspaces kept, no draws (a shoot-out decides a level match), one
  hidden seed reference of the duel cell per match (published when the seeds are revealed), apptainer,
  `"no_result": "stop"`, `as_run/competition_continual_v1.0.1.json`.
- Champion series: 7 matches, level 4 with 8 CPUs of its own, draws, dev seeds 1-7, apptainer, `"no_result": "stop"`,
  `as_run/competition_champion_v1.0.1.json`.
- Two runs. The second (the paper's main condition) had the series feed on, as the examples do. The first had it off
  (`"series_feed": "off"`), and its seats also had the Checkpoint Evaluation runner's sizes (seat 32 GiB, practice
  service 3 GiB, instead of the Task's own 28 + 4 GiB), and its champion series kept no file captures or raw model
  traffic (`"save_everything": false`). This driver does not reproduce those seat sizes.
