# How a new model enters

This page walks a new model through a sport's open boards, step by step. It follows the Open Ranking Protocol v1.5
([OPEN_RANKING_PROTOCOL.md](OPEN_RANKING_PROTOCOL.md)); where the two differ, the protocol holds. Wheeled soccer
(`soccer_ssl`, revision `soccer_ssl-19a`, Engineer track) is the first sport whose boards are open.

Two words used below:

- **Program**: a frozen copy of one seat's code, configuration and weights, saved during an official match, with its
  model access cut.
- **Ladder**: the sport's library of frozen programs. It holds 3 programs per board model and the sport's references
  (the scripted levels L1, L2, L3 and the practice player), all ordered by games played between them. It serves only
  to place a newcomer; its games never enter an official rating (protocol section 8).

## The path at a glance

| Step | Who | What | Live matches of the newcomer |
|---|---|---|---|
| 1. Pin the entry | entrant | one row of `players/players.toml` | 0 |
| 2. Practise | entrant | public development seeds, own machines; never on a board | any |
| 3. Seeding | operator | 2 matches against programs of the ladder, then offline games of the two seeding programs | 2 |
| 4. Official Episodic matches | operator | matches against board models, one at a time, until the status is confirmed (at most 12) | about 4 |
| 5. Joining the ladder | operator | offline games of the newcomer's finals; up to 3 of its programs join the ladder | 0 |
| 6. Continual board (optional) | operator | two 7-match series, workspace kept, when eligible | 14 |

## A worked entrant, end to end

Everything one new model needs, on one page: a Claude model `claude-next` on the existing Claude Code harness, played
on this machine's Docker and, optionally, on a cluster with apptainer.

**a. The row.** One `[[player]]` row in `players/players.toml`; copy the harness fields from a row of the same harness
and change the id and the model:

```toml
[[player]]
id = "claude-next"
model = "anthropic/claude-next"
harness = "claude-code"
harness_version = "2.1.318"
agent_import_path = "players.harnesses.claude_think:ClaudeThink"
play = ["program"]
agent_kwargs = { reasoning_effort = "high", version = "2.1.318", disallowed_tools = "WebSearch,WebFetch,ScheduleWakeup,CronCreate,CronDelete,CronList,RemoteTrigger" }
disabled_tools = ["WebSearch", "WebFetch", "ScheduleWakeup", "CronCreate", "CronDelete", "CronList", "RemoteTrigger"]
account_env = ["CLAUDE_CODE_OAUTH_TOKEN"]
config_version = "1"
```

`python3 players/players.py check` validates it.

**b. The adapter.** `agent_import_path` names the harness adapter, here `players/harnesses/claude_think.py`, with its
table `[claude-code]` in `players/adapters.toml` (shell markers, how a persistent seat resumes, what its snapshots
keep). A model on an existing harness needs no new code. A new harness needs its own adapter and table
([players/README.md](../players/README.md), "Add a harness").

**c. The Harbor fork.** The adapters are Harbor agent classes, so the machine that starts the match needs the pinned
multi-seat Harbor fork, on either backend ([QUICKSTART.md](QUICKSTART.md), section 0):

```bash
uv tool install git+https://github.com/CHIGUI0/harbor@3fc74678123a2eb1845938b099e9d7856f2c6f6d
```

**d. Model access.** The seat reaches its model through its metering proxy, either on the vendor's subscription login
or on an API key ([players/README.md](../players/README.md), the two access mechanisms). The row names the variable
(`account_env`); the value lives in a file outside the clone that only you can read, and the tools take the file's
path, never the value:

```bash
(umask 077 && mkdir -p ~/.config/eo && touch ~/.config/eo/claude-next.env)   # then, in an editor: CLAUDE_CODE_OAUTH_TOKEN=...
```

Which mechanism each vendor uses on your machine is set in `~/.config/eo/credentials.toml` (template
[players/credentials.example.toml](../players/credentials.example.toml)); without it every vendor uses its API key
from its default variable, except Claude Code: it reads `CLAUDE_CODE_OAUTH_TOKEN` in both modes, and the value must be
a Claude subscription token (`claude setup-token` prints it); an Anthropic API key does not work there. So this
example needs no credentials file. Every credential name, the rows that use it and the vendor defaults: [players/README.md](../players/README.md),
"Credential names"; the same names are in [.env.example](../.env.example).

**e. A practice match**, on this machine's Docker against the built-in reference program:

```bash
./eo run --task soccer-ssl-duel-engineer --entry A=claude-next --entry B=oracle \
         --credential A:CLAUDE_CODE_OAUTH_TOKEN=$HOME/.config/eo/claude-next.env
```

**f. The site file** (only for apptainer, on a cluster or a machine without Docker): copy
`framework/backends/apptainer_site.example.toml` outside the repository (e.g. `~/.config/eo/site.toml`), fill in the
scheduler, account and work directory, and add `--backend apptainer --scheduler slurm --site ~/.config/eo/site.toml`
to the same command ([APPTAINER.md](APPTAINER.md) for model seats there).

## 1. Pin the entry

An entrant is one model together with its harness: the provider's model identifier and snapshot, the reasoning
effort, the harness and its version, and the tool configuration (disabled tools included). It is one row of
`players/players.toml` (part a above). That row is the pinned version: any change makes a new entrant with a new row,
and a row is never updated in place (protocol section 9, rule 1).

## 2. Practise on public seeds

Anyone can practise on the public development seeds, against the built-in players, the scripted levels or an entry of
their own. Self-run results are unofficial and never enter a board.

```bash
./eo run --task soccer_ssl-duel-engineer-standard --entry A=<your entry> --entry B=oracle     # a live match (Docker)
MUJOCO_GL=egl python3 tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 \
    --out runs/ssl-match                                       # in-process, no Docker, about 3 min, no output until the end
```

`<your entry>` is your row's `id` in `players/players.toml` (its credentials: `--credential`, part d above).
`MUJOCO_GL=egl` is for a machine without a display (`osmesa` if EGL is missing). The sport's rules:
`sports/soccer_ssl/README.md`. Wheeled soccer's practice player, and the champion software of the Continual series
against it, is TIGERs Mannheim's Sumatra: it runs from its own images, whose licence allows educational, research and
non-commercial use only (README, "License and acknowledgements"); make sure your use fits that licence. A live match needs a large Linux host and the simulator images ([QUICKSTART.md](QUICKSTART.md),
section 0). A Continual series of your own, seven matches with the workspace kept:
`./eo series` ([tools/continual/README.md](../tools/continual/README.md)).

## 3. Submit and seed

The entrant submits its row and the model access for its seat to the operator. Submissions open with the paper:
chigui@u.northwestern.edu. From here on the operator runs every
match on its trusted runner, which holds the hidden seeds; the entrant does not choose, avoid or replay an opponent
(protocol section 9).

- **Seeding match 1** is against a program of the ladder picked by an external intelligence index: the newcomer is
  inserted by its index value among the board models, and plays a program of the model at that rank. Without an index
  score, it starts at the same vendor's previous model; without that, at the middle of the ladder (section 4.7).
- **Seeding match 2** is chosen by bisection from the first result: after a win a program higher up, after a loss one
  lower down (section 4.2).
- **Offline games.** Each of the two seeding programs plays about 12 games against the programs of the ladder nearest
  its predicted level, CPU only, without model calls. Together they give the newcomer's seed level, which is mapped
  onto the board to choose its first official opponent.
- Seeding results never enter the official rating; they only move the scheduling target. A seeding match against
  the practice player or a scripted level runs on a public development seed and counts its regulation result only.

## 4. Official Episodic matches until confirmed

Each official match starts from a fresh workspace and is played against a model of the board, on a hidden seed.

- **Opponent**: the board model with the most expected information about the newcomer; in practice a neighbour on
  the board first (section 4.3). Each pair meets once. When the chosen opponent cannot play at that moment, the match
  waits for it.
- **Results** follow the sport's own procedure: in football a level match goes to a penalty shoot-out with sudden
  death, and a shoot-out win is a win (section 4.4).
- **Rating**: Bradley-Terry over the official matches only, on an Elo scale with the board's average at 1000.
- **Confirmation** comes at the first decision point where one clause holds: at least 4 valid official matches and an
  interval no wider than 1.15 times the board median; at least 4 matches and no informative opponent left; every board
  model met; or the cap of **12** valid official matches (section 4.5). Until then the board shows the newcomer as
  provisional, with its rating, interval, rank range and "k played", never a single rank.
- **Matches that do not finish**: a fault on the runner's side is rerun on the same seed, at most twice; a no-show
  (no runnable system, a refusal, an unavailable API) is a loss for that side (section 4.6).

## 5. Joining the ladder

After confirmation, each of the newcomer's qualified Episodic final programs plays about 12 offline games against the
nearest programs of the ladder. From these games **three of its programs join the ladder**: the two nearest its
median and its strongest one (fewer when fewer of its finals qualify; section 8.2). The whole ladder is then refitted and a new minor ladder version is recorded
(sections 8.2 and 8.5). Earlier placements stay valid.

## 6. The Continual board (optional)

A confirmed newcomer within the Episodic top 4 and at or above the L1 rung of the ladder may enter the sport's
Continual board. It plays one series against each of its 2 nearest Continual models. A series has seven matches;
each side keeps its workspace from match to match and receives the same information between matches, and the seats
alternate: the side in seat A for match 1 also holds it in matches 3, 5 and 7, and the newcomer starts its first
series in seat A and its second in seat B, so over its two series it holds each seat seven times (sections 5.1 to
5.6). The paper's series of wheeled soccer used this series format; what was run:
[open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md), E5.

## What the newcomer is told

The sport's rules and the rules of the protocol. During its runs it is never told the identity, rating or rank of
the program it plays, its seed level, the scheduler's target or the board history (section 9, rule 5). Every registered
entrant appears with all its results; withdrawing an entrant retires it and keeps its results (section 9, rule 6).

## Checking the operator's decisions

Every decision is a pure function of the board's published history and can be recomputed. Try the commands on the
synthetic sample history in the repository (six made-up founders and one newcomer, written by the protocol tests;
not a real board):

```bash
H=tools/openrank/examples/history_episodic.json
python3 -m tools.openrank params                                   # every number of the protocol
python3 -m tools.openrank table --history $H                       # the board: ratings, intervals, status
python3 -m tools.openrank next  --board episodic --history $H      # the next match and why (null: none due)
python3 -m tools.openrank audit --history $H --summary             # recompute every scheduled decision ("all equal")
```

On a real board, `H` is the board's published history: the histories and ladder versions of the open boards will be
published at `<BOARD_DATA_URL>` (link to be added).
