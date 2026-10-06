# Contributing to RoboOlympics

Every sport follows the contract in [docs/benchmarks/roboolympics-rules.md](docs/benchmarks/roboolympics-rules.md),
which sits on top of the repository protocol ([docs/PROTOCOL.md](docs/PROTOCOL.md)) and the real-time protocol
([docs/EAI_STANDARD_REALTIME_1_0.md](docs/EAI_STANDARD_REALTIME_1_0.md)). Reviewers follow
[docs/REVIEWING.md](docs/REVIEWING.md) plus every rule of the contract. When the contract and a reference
implementation disagree, report it: the contract is fixed, not the code.

## Kinds of pull requests

| Kind | What it may change |
|---|---|
| **New sport** | `scripts/olympiad/<sport>/`, `scripts/olympiad/shared/<sport>/`, the generated `tasks/<sport>-*`, `tasks/dataset.toml`, `images/olympiad-<sport>/` if it needs its own simulator image |
| **Sport fix** | the sport's sources and its regenerated tasks; describe the behaviour it closes, with before/after runs |
| **Shared files** | `generate.py`, `common.py`, `program_prompt.py`, `turn_prompt.py`, `realtime_standard.py`, `api_errors.py`, run scripts, `scripts/task_conventions.py`, `ci_checks/`, `docs/`, `harbor_agents/` |

A change to a shared file goes in its **own** pull request, never mixed with a sport.

## Process

1. **Proposal**: an issue with the sport, what it adds (a new category or capability), its official rulebook, the
   simulator and licence, the action and observation design, the formats, the exploits considered and the compute
   per match.
2. **Build** on the sport's own branch (`olympiad-<sport>`), following
   [olympiad-adding-a-sport.md](docs/benchmarks/olympiad-adding-a-sport.md) (real time) or
   [olympiad-adding-a-precision-sport.md](docs/benchmarks/olympiad-adding-a-precision-sport.md) (turn based).
   Commit only the sport's files.
3. **Review** by someone other than the author, with file and line evidence for each finding.
4. **Merge** when the checks pass and every MUST rule is met. A new sport enters as an exhibition sport and joins the
   official programme only at the start of a season; rules, tasks and harness are frozen during a season.

## Before opening the pull request

```bash
python3 scripts/olympiad/generate.py check                     # tasks/ is what the generator writes (no hand edits)
python3 ci_checks/check-olympiad.py                             # the automatic part of the sport rules: 0 FAIL
bash ci_checks/run_all.sh tasks/<sport>-*                       # per-task contract checks + repo-level checks
python3 scripts/task_conventions.py --check tasks/<sport>-*     # README, task.toml, test.sh layout
for t in tasks/<sport>-*; do python3 scripts/olympiad/test_program_play.py $t; done
# plus the sport's own unit tests (no-draw rule, exploit review, no world state / seed leak, symmetry, replay)
cd tasks && harbor add --scan . && cd ..                         # refresh tasks/dataset.toml
```

Evidence in the pull request (contract §10): Harbor runs with the standard scripts, every one valid with a
deterministic replay: the single-player default configuration, the first official seed of every level, `nop` scoring
0; reference-against-reference duels at every duel slowdown with both first players, each with a winner; `sim_lag` at
x1 and x10 on a loaded host; the exploit review. Model pilots are optional and only via the standard scripts; they are
never season results.

## Rules for every contribution

- Generated tasks are never edited by hand; change the sources and regenerate.
- Pin everything (`FROM` digests, pip versions); no network during verification; the verifier runs in a separate
  sandbox and grades only declared artifacts.
- Shared sim files (`think_proxy.py`, `think_clock.py`, `api_errors.py`, `broadcast_log.py`) stay byte-identical to the
  reference sport's.
- No credentials (only variable names, as in `.env.example` and `scripts/olympiad/accounts.json`), personal absolute
  paths, large binaries (> 5 MB), job directories, videos or agent transcripts in the repository.
- New Python code is formatted with `ruff format` (line length 120).
