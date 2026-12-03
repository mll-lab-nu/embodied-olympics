# Continual Learning series (v1.0.1)

A Continual Learning series is K matches of one persistent Task played back to back. Every entrant keeps its workspace
from match to match: version k is the program it carried out of match k. The v1.0.1 Wheeled Soccer (RoboCup SSL)
series ran this way with K = 7. This directory holds what is needed to run such a series:

| File | What |
|---|---|
| `series.py` | the series driver: one series file in, K matches through the Runner on the compose or apptainer backend (Slurm or local) |
| `champion_task.py` | writes the Task of the series against the champion software (TIGERs Mannheim's Sumatra) |
| `examples/duel_series.json` | two models, 7 matches, seats alternating, both workspaces kept |
| `examples/champion_series.json` | one model against the champion software, 7 matches |
| `examples/competition_*_v1.0.1.json` | the competition records the v1.0.1 series ran under (their brief goes into every seat's instruction) |
| `tests/test_series.py` | unit tests on the fake backend (standard library only) |

Each match is an ordinary persistent Fixture. The Runner judges and records it as `eo run` does; the driver adds no
rule of its own.

## Run a series

```
python3 tools/continual/series.py check tools/continual/examples/duel_series.json
python3 tools/continual/series.py plan  tools/continual/examples/duel_series.json        # seats and seed of every match
python3 tools/continual/series.py run   tools/continual/examples/duel_series.json --state state/S1 --runs-dir runs \
    --backend apptainer --scheduler slurm --site my_site.toml \
    --credential astra62:CODEX_ACCESS_TOKEN=secrets/astra62.env \
    --credential fable52:CLAUDE_CODE_OAUTH_TOKEN=secrets/fable52.env
python3 tools/continual/series.py status --state state/S1
touch state/S1/STOP                                                         # stop before the next match
```

- The backend options are those of `eo run`. With `--backend apptainer`, the site file
  (template `framework/backends/apptainer_site.example.toml`) names the scheduler, the images and the CPUs.
  The driver runs where `eo run` runs: on a host with Docker, which builds each image once and converts it into a
  SIF in the site's image store. With `--scheduler slurm` it submits every match to the cluster (over the site
  file's `ssh`) and follows the job with `squeue`; with `--scheduler local` the matches run on this host's apptainer.
- A credential follows its entrant. `--credential NAME:VAR=FILE[:VARIABLE]` gives entrant NAME's seat VAR from FILE in
  every match, whichever seat it plays. Only paths are passed; the backend reads the value.
- The driver resumes. Run it again with the same `--state` and it goes on after the last valid match.

## What the driver does

- **Seats.** With two entrants, the first takes seat A in matches 1, 3, 5, 7 and seat B in 2, 4, 6 (`"seats":
  "alternate"`), as the Open Ranking Protocol v1.5 (K = 7) has it: list a newcomer first in its 1st, 3rd, ... series
  and second in its 2nd, 4th, ... series. One entrant plays its Task's one seat against the platform's opponent.
- **Workspace.** Each entrant has its own line `L-<name>`. Match k carries in the snapshot of that entrant's seat in
  the previous valid match, whichever seat it played there (match 1: empty). The seats are told "match k of K" from
  match 1, and a line keeps its opponent code.
- **Seeds.** Match k uses the k-th seed of the series file. A public dev seed makes an unofficial (ad-hoc) Fixture. A
  hidden seed reference (`hidden-pool/<cell>/<i>`, with `"competition"`) makes an official one; the Runner resolves it
  from the operator's private seed set (`RO_SEEDS_DIR`, docs/SEEDS.md). The driver never reads a seed value.
- **Voids.** The Runner reruns a void Run up to `max_runs` times. If no valid Run comes out, the driver plays the match
  again from the same carry-in on the same seed, up to `max_tries` Fixtures (an interrupted driver counts that try
  and goes on when started again). After that, as the Open Ranking Protocol says (section 5.3 rule 7), the match is
  `no_result` and skipped: the lines keep their last valid match, the next match takes its own seed and seats. A
  series with fewer than K - 1 valid matches ends `void` (the protocol replays it once from the fresh state, in a new
  state directory). `"no_result": "stop"` stops the series at such a match instead, as the v1.0.1 series were run.
- **Series feed.** `"series_feed": "on"` (the default, as `eo run`) gives each seat, before match k + 1, the broadcast
  video, statistics and own records of match k at `/app/series` (framework/run/series_feed.py). `"off"` gives none.
- **Records.** `"save_everything": true` (the default) keeps the seats' file captures and raw model traffic of every
  match (framework/run/fullsave.py), as an official fixture does. After a valid match the driver writes a sha256
  manifest of the match's fixture directory to `<state>/manifests/`; it never writes into a Run.

## Series file (`eo-series/1`)

| Key | Meaning |
|---|---|
| `schema`, `id` | `"eo-series/1"`; letters, digits and `-` |
| `task` | a Task id (`tasks/<id>`) or key; it must allow persistent matches |
| `matches` | K, the number of matches (7 under the Open Ranking Protocol v1.5) |
| `entrants` | `[{"name", "entry"}]`, one or two; `entry` = a `players/players.toml` id or an eo-entry/1 file |
| `seats` | `alternate` (default) or `fixed` |
| `seeds` | `{"dev": [...]}` (public dev seeds of the Task) or `{"hidden": ["hidden-pool/<cell>/<i>", ...], "competition": ID}` |
| `level`, `platform_cpus` | the platform opponent's level (`RCB_LEVEL`) and its own CPUs (`RCB_PLATFORM_CPUS=last:N`) |
| `draws` | a level match at full time is a draw (no shoot-out) |
| `series_feed`, `save_everything` | see above |
| `max_runs`, `max_tries` | Runs per Fixture (default 2), Fixtures per match (default 2) |
| `no_result` | `skip` (default: the protocol's rule) or `stop` |
| `competition_record` | an eo-competition/1 record (path relative to the series file); the driver fills in its Task, entrants and pair |

State directory: `state.json` (`eo-series-state/1`: the series' status `running`, `done`, `void`, `stopped`,
`stopped_by_operator` or `interrupted` (SIGTERM / SIGINT during a match: that Run is void, exit code 130); per match its status `valid`, `void` or `no_result`, tries, seats, fixture, Run), `series.log`,
`fixtures/<id>-m<k>-t<try>.json` (every Fixture as sealed), `manifests/m<k>.sha256`, `STOP`.

## Against the champion software

The opponent is TIGERs Mannheim's Sumatra (the soccer_ssl practice player), run unmodified as a black box in the
platform seat (level 4). Write its Task first, then run the series:

```
docker pull <SUMATRA_IMAGE>                      # the public image reference: to be confirmed at release
python3 tools/continual/champion_task.py         # writes tasks/soccer_ssl-match-engineer-persistent-standard__opponent-sumatra
python3 tools/continual/series.py run tools/continual/examples/champion_series.json --state state/C1 ...
```

`champion_task.py` builds the Task with the generator itself. It changes only the world image (the Sumatra image,
pinned in `tools/images/digests.json`), the public dev seeds (1-10) and the texts that name the opponent. It checks the
Task's release digest against the one the v1.0.1 series ran on (`AS_RUN_RELEASE`) and reports `"as_run": true`.

## The v1.0.1 series as run

- Task releases: the duel `soccer_ssl-duel-engineer-persistent-standard` and the champion Task above, on this tree
  (soccer_ssl-19a, core 0.5.41).
- Duel series: 7 matches, seats alternating, both workspaces kept, no draws (a shoot-out decides a level match), one
  hidden seed reference of the duel cell per match (published when the seeds are revealed),
  `competition_continual_v1.0.1.json`.
- Champion series: 7 matches, level 4 with 8 CPUs of its own, draws, dev seeds 1-7,
  `competition_champion_v1.0.1.json`.
- Two runs. The second (the paper's main condition) had the series feed on, as the examples do. The first had it off
  (`"series_feed": "off"`), and its seats also had the Checkpoint Evaluation runner's sizes (seat 32 GiB, practice
  service 3 GiB, instead of the Task's own 28 + 4 GiB), and its champion series kept no file captures or raw model
  traffic (`"save_everything": false`). This driver does not reproduce those seat sizes.
