# Open Ranking Protocol v1.5

Embodied Olympics has coding agents build the systems that control robots, and those systems compete in physical sports. This document specifies how a new model joins the public leaderboards of a sport and how its rank is decided. Every rule is a formula, a number or a pseudo-code step; the reference implementation `tools/openrank` (protocol id `openrank-protocol/1.5`) follows it line by line.

**In this repository.** The reference implementation is `tools/openrank` (protocol id `openrank-protocol/1.5`,
numpy only). `python3 -m tools.openrank params` prints every number of Appendix A; `next`, `table` and `audit`
recompute the next match, the published board and every scheduled decision from a board's published history
(Appendix B); `python3 -m tools.openrank --help` lists the other commands. Tests:
`python3 tools/openrank/tests/test_protocol.py` and `python3 tools/openrank/tests/test_openrank.py`.

**Taking part: wheeled soccer (`soccer_ssl`).** Wheeled soccer (RoboCup SSL Division A, revision `soccer_ssl-19a`)
is the first sport whose boards are open, on the Engineer track: the Episodic board plays the duel task
`soccer_ssl-duel-engineer-standard` (fresh workspace every match), the Continual board its persistent form
`soccer_ssl-duel-engineer-persistent-standard` (seven-match series, workspace kept). The paper's v1.0.1
Continual Learning series and the evidence behind the rules: [open_ranking/EVIDENCE.md](open_ranking/EVIDENCE.md).
The steps below in plain words: [ENTERING.md](ENTERING.md).

1. *Practise* on the public development seeds, against the built-in players or your own entry:
   `./eo run --task soccer_ssl-duel-engineer-standard --entry A=<your entry> --entry B=oracle` (README, "Quick
   start"; the sport's rules: `sports/soccer_ssl/README.md`). Without Docker, one in-process game of the Engineer
   reference player against scripted level 1 takes a few minutes on a laptop: `MUJOCO_GL=egl python3
   tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 --out runs/ssl-match`. Self-run
   results are unofficial and never enter a board. A Continual series of your own: `./eo series`
   ([tools/continual/README.md](../tools/continual/README.md)).
2. *Define the entrant* as one row of `players/players.toml` (model identifier, harness and its version, reasoning
   effort, disabled tools; `players/README.md`, "Add a model on an existing harness"). That row is the pinned
   version of section 9: any change makes a new entrant.
3. *Submit it* to the operator with model access for the entrant's seat (section 9, rule 2). The operator plays the
   seeding matches, the official Episodic matches and, when eligible, the Continual series on its trusted runner
   with the hidden seeds; every decision and result is published and can be recomputed with `tools/openrank`.

## 1. The protocol in brief

**What an entrant sees.**
1. Submit one pinned version: model, reasoning effort, harness and tool configuration (section 9).
2. Play 2 seeding matches against programs on the ladder: the first chosen by an external intelligence index, the second by bisection from the first result.
3. Play about 4 official Episodic matches (each from a fresh workspace) against opponents the protocol chooses, until its status is confirmed and its rank is shown.
4. Optional: once confirmed on the Episodic board, within its top 4 and at or above L1, enter the Continual board and play one series of 7 matches against each of its 2 nearest Continual models.

**What the operator does offline** (CPU only, no model calls): each seeding program plays about 12 games against nearby rungs; the seed level is computed and mapped onto the board; after confirmation each of the entrant's finals plays about 12 games against nearby rungs, these games pick its 3 rungs, which join the ladder, and the whole ladder is refitted; the audit trail is published. The entrant's own path has no extra step.

- **Two open boards per sport.** The **Episodic** board ranks *initial capability*: every match starts from a fresh workspace. The **Continual** board ranks *improvement under ongoing competition*: two agents play a 7-match series, each keeps its workspace and revises its system between matches.
- **The ladder (program pool).** One ladder per sport revision: 3 rungs per board model (its 2 final programs nearest its median plus its own strongest one), plus L1, L2, L3 and the practice player. The references are ordinary rungs with no fixed rating: today the practice player still beats most programs; as models improve, the references drift to the bottom. Every rung's position comes only from its games; the ladder has no fixed zero, and the board sets its scale through a line over the shared models. The ladder serves seeding only; its results never enter an official rating.
- **Building a ladder is a round robin**: every pair of rungs from different models plays 2 games, one per seat (each reference counts as a model of its own, so the references meet each other too). With 7 models, 25 rungs: 279 pairs, 558 games. Rungs are chosen from existing results with no new games. The ladder fit uses a per-rung prior of 0.05, so distant rungs are no longer pulled towards the middle.
- **The ladder changes with every new model.** A new model's rungs join with the games that picked them; then the whole ladder is refitted on all its games and a new minor version is recorded. A placement made on an older version stays valid: it only picked live opponents.
- **A new entrant needs about 72 offline games, about 6 USD**: about 12 for each of its two seeding programs (2 against each of the 4 rungs nearest its predicted level, then more as its results move it); after confirmation about 12 for each of its Episodic finals (about 48 for 4) to pick its rungs. The count does not grow with the ladder.
- **Official ranks come only from model-versus-model matches.** Each official opponent is the board model with the most expected information about the entrant; the target is a board neighbour as the first opponent. Every board model can play: the operator keeps quota, accounts and machines ready, and a match waits until its opponent is available.
- **Results follow the sport's own procedure.** In a model-versus-model football match a level result goes to a penalty shoot-out with sudden death until decided; a shoot-out win is a win. A coin toss is no match outcome.
- **The practice player counts in regulation.** Every game against the practice player (live or offline, seeding matches included) counts the regulation result only: level at full time = 0.5, no shoot-out, no extra time.
- **Acceptance.** Before a sport goes live, a leave-one-out test: at least 80 % land within one board rank, and at least 90 % meet a board neighbour first.
- **Determinism.** The next match is a pure function of the published history; ties are broken by a published SHA-256 key; anyone can recompute every decision.

## 2. Terms

| Term | Meaning |
|---|---|
| Board | One sport, body and track under one task release (or a certified-equivalent set of releases). Each sport has one Episodic and one Continual board, each rated on its own. |
| Entrant | A pinned model plus a pinned harness: provider model identifier and snapshot, reasoning effort, harness version and tool configuration. Any change makes a new entrant. |
| Official run | Any match the protocol schedules: seeding match, official Episodic match, official series. All run on the operator's trusted runner under the sport release's official conditions and hidden seeds. |
| Program | A frozen snapshot of one seat's code, configuration and weights at a checkpoint of an official run, with its model access cut. `final:k` = the program at full time of match k. |
| Episodic final program | A seat's program at full time of an official Episodic match (`final:1`). A model has one per board match of a sport. |
| Reference | The sport's scripted levels L1, L2, L3 and the practice player. On the ladder they are ordinary rungs with no fixed rating; they play either seat. Their existing results against final programs serve to pick rungs. |
| Rung | A member of the ladder: a frozen program that represents one board model (3 per model, section 8.2), or a reference. |
| Ladder | The program pool of one sport revision: every rung ordered by a joint fit, versioned by number, refitted whole whenever a model's rungs join. |
| Broken program | A program that never acts, crashes, or is side-confused in its own official seat. Never a rung (section 8.2). |
| Side-locked | A program that is side-confused in its other seat. Plays only its official seat until colours are mirrored (section 8.4). |
| Official seat | The seat a program was written in. |
| Score share | A ladder game's score: own regulation goals / (own + opponent's); 0:0 and every level regulation result count 0.5; penalties never count. |
| Regulation only | How a game against the practice player counts: the score at the end of regulation, level = 0.5; the runner's draws flag is on, no shoot-out, no extra time. |
| Seed level | A new entrant's level on the ladder scale, from its seeding matches and its seeding programs' offline games. |
| Ladder level | A model's level on the ladder scale: the mean rating of its rungs; its seed level while it has no rungs. |
| Neighbour | The models directly above and below a model on the board. |
| Series | K = 7 consecutive Continual matches between the same pair of entrants, each keeping its workspace between matches. |
| Rating version | A numbered state of a board's rating, bound to one protocol version, one task-equivalence class and one seed cell. |
| Provisional / confirmed | An entrant's status on a board (section 4.5, section 5.6). Only confirmed entrants have a rank; provisional entrants show a rank range. |
| History | A board's published, ordered list of records. It is the only input of every decision. |

## 3. The two boards and what each measures

| | Episodic board | Continual board |
|---|---|---|
| Question | How strong a system does the agent build when it first meets the task? | How well does the agent improve its system through ongoing competition against an opponent that is also improving? |
| Unit | One match, both seats from a fresh workspace | One 7-match series between two entrants, each keeping its workspace within the series |
| Entry | Registration | Episodic status confirmed, within the Episodic top 4, and ladder level at least L1 |
| Official rating | Bradley-Terry over official matches | Bradley-Terry over series scores |
| What sets the first opponent | Seeding: 2 live + about 24 offline, mapped onto the board | The Episodic rating, mapped onto the Continual board |
| Entry cost (current boards) | 2 + about 4.2 matches | 2 × 7 matches |

The two boards are kept apart and never merged into one score. No total across sports is computed.

## 4. Episodic procedure

![Episodic board procedure](open_ranking/fig1.svg)

### 4.1 Entry

An entrant registers with its pinned version (section 9, rule 1) and a joining number. Entrants are served in joining order; equal joining numbers are ordered by `key(board, "queue", entrant)` (section 6.1). Several entrants can be in progress at once: every decision records the history prefix it used.

### 4.2 Seeding

1. **Match 1.** The newcomer plays the rung chosen by the external intelligence index (section 4.7); without an index score, a rung of the same vendor's previous model; without either, the middle rung of the ladder (its own model's rungs excluded, weakest first, index `floor((n - 1) / 2)`).
2. **Match 2.** Bisection on the ladder: after a win the middle rung of those rated above it, after a loss the middle rung of those below it, after a draw the rung directly above it; when that side is empty, the nearest rung not yet met (ties by the key).
3. Seeding matches run under the sport release's official conditions, the newcomer from a fresh workspace each time. Seats as in section 8.4: a side-locked rung plays its official seat and the newcomer takes the other; otherwise the newcomer takes seat A in match 1 and seat B in match 2. A seeding match against the practice player counts in regulation: the runner's draws flag is on, a level result is 0.5, no shoot-out.
4. **Offline games.** The two seeding results give a predicted level. The final program of seeding match k (`<entrant>@seeding-k@final:1`) plays 2 games (one per seat) against each of the 4 rungs nearest the predicted level; it is then re-estimated from its own games, and the rungs among the 4 nearest the new estimate that it has not played are added, for at most 2 more rounds. Usually about 12 games per program, about 24 for the two. The references are ordinary rungs: they are played only when they are near. CPU only, no model calls.
5. **Seed level.** Against the fixed ladder ratings, one rating is fitted for the newcomer from the 2 seeding matches and all offline games:
   maximise over x: `sum_g [ s_g log p_g + (1 - s_g) log(1 - p_g) ] + 0.5 log p_0 + 0.5 log(1 - p_0)`,
   with `p_g = 1 / (1 + exp(-(x - r_g) / c))`, `c = 400 / ln 10`, `r_g` the opponent's ladder rating, `s_g` the newcomer's score share, and `p_0` the same expression against a virtual opponent at the middle rung's rating (half-win prior). The standard deviation is `c / sqrt(information)`. Every seeding decision records the ladder version it used.
6. **Mapping onto the board (option A).** Every board model with rungs has a ladder level. Over the models present on both the ladder and the board, a least-squares line `board rating = a + b × ladder level` is fitted, again for every rating version and every minor ladder version. The ladder has no fixed zero; this line sets its scale:
   - 4 or more shared models: the line; mapping error `map_sd` = the RMS error of predicting each model from a line fitted on the others.
   - 1–3 shared models: b fixed at 1, only the shift `a = mean(board rating − ladder level)`; `map_sd` = 150 Elo.
   - No shared model: start from the median board rating of the incumbents, `map_sd` = 300 Elo.
   - b is always reported. A slope more than 40 % away from the ladder's founding slope raises a warning: ladder and board disagree on this sport; find the cause before using it. The ladder fits score share over a round robin with a weak prior of 0.05, the board fits win / draw / loss over one match per pair with a half-win prior, so the ladder's scale is wider than the board's and b is below 1 (wheeled soccer -19: b = 0.67; E1 of [EVIDENCE.md](open_ranking/EVIDENCE.md)). A ladder without a founding slope uses 0.4–0.95.

**Own programs.** An entrant never plays its own model's rungs; any result against them is left out of its seed level.

**What the newcomer is told.** As in every match, its brief names an opponent program. It is never told the rung's identity, rating or rank, and never told that the match is a seeding match.

**An entrant that already has official programs on the board** (for example from an official season) uses those programs' offline games on the ladder in place of seeding and plays no seeding match.

Why a line, two programs and extra rounds: [EVIDENCE.md](open_ranking/EVIDENCE.md), E1.

### 4.3 Official matchmaking

After seeding, each official opponent is chosen as follows (`e` the newcomer, `n` the number of records in the history at the decision):

```
fit      = Bradley-Terry over the board's valid official matches (section 4.4), all entrants with a match plus e
mu, sd   = fit.elo(e), fit.sd(e)                                  # the official estimate (prior included)
if seed mapping m exists (section 4.2):                           # line / shift / board median
    v_seed = seed_sd^2 + map_sd^2
    t      = (mu / sd^2 + m / v_seed) / (1 / sd^2 + 1 / v_seed)    # scheduling target
    s      = sqrt(1 / (1 / sd^2 + 1 / v_seed))
else:
    t, s   = mu, sd
eligible = incumbents that are active, confirmed, have met e fewer than 1 time (official, valid),
           and have no no_result record with e
info(o)  = E[ p (1 - p) ],  p = 1 / (1 + exp(-(x - fit.elo(o)) / c)),  x ~ Normal(t, s^2)
           (9-point Gauss-Hermite rule, the expected Fisher information of one match)
opponent = argmax info(o) over eligible; ties: info rounded to 1e-12, then the smallest key(board, e, o, n)
seat     = the seat e has held less often in its official matches;
           equal counts: A if the first hex digit of key(board, e, "seat", n) is below 8, else B
```

Seeding only moves the scheduling target; the official rating `mu` never contains a seeding result. Every result triggers a refit. **Every board model can play**: the operator keeps quota, accounts and machines ready. When the chosen opponent cannot play at that moment, the match waits for it; the scheduler never moves on to the next opponent.

### 4.4 Rating model and match results

- **Results follow the sport's own procedure.**
  - Football (wheeled and humanoid soccer): a match level after regulation goes to a penalty shoot-out with sudden death until decided, as in real football (IFAB Law 10) and the SSL rules section 10. Won on penalties is a win, lost on penalties a loss. The runner sets a high safety cap only against software faults: a match that reaches it is a void run (section 4.6), logged and investigated.
  - American football: NCAA overtime.
  - Basketball 3x3 and tennis: our versions lack the real overtime or tiebreak; until they are added, a level result is a draw (0.5 each).
  - A coin toss is no match outcome.
- The ladder's score-share fit uses regulation goals only (section 8.3).
- **Every game against the practice player counts the regulation result only**, live or offline, seeding matches included: level at full time = 0.5, no shoot-out, no extra time (the runner's draws flag). Model-versus-model official matches keep the sport's own procedure above.
- Bradley-Terry: `P(i beats j) = 1 / (1 + 10^(-(R_i - R_j)/400))`; a draw counts half a win.
- Prior: every entrant gets half a win and half a loss against a virtual entrant of average strength; the fit is the unique maximum of this penalised likelihood, so an all-win record still has a finite rating.
- Scale: ratings are centred so that the board's average entrant sits at 1000 Elo.
- Uncertainty: the inverse of the penalised observed information; 95 % interval = rating ± 1.96 sd. `P(i above j) = Phi((R_i - R_j) / sd(R_i - R_j))`.
- Rank range: best = 1 + the number of entrants above it with `P >= 0.95`; worst = N − the number below it with `P >= 0.95`. Rank (confirmed entrants only) = 1 + the number of entrants rated higher.
- The Episodic board has one match per pair of entrants. Solo events rank by the round-1 score and confirm after one run.

### 4.5 Status and stopping

A newcomer becomes **confirmed** at the first decision point where any clause holds:

| Clause | Condition |
|---|---|
| width | at least 4 valid official matches and a 95 % half-width at most 1.15 times the median half-width of the other entrants with a match |
| no informative opponent | at least 4 valid official matches and no eligible opponent carries 0.05 of expected information |
| every board model met | at least one official match and every board model met (no eligible opponent left) |
| cap | 12 valid official matches |

The decision is recorded as a `status` record and is final within the rating version. Until then the entrant is **provisional**: the board shows its rating, interval, rank range and "k played", never a single rank. Founders are confirmed by definition. After confirmation, its representative programs join the ladder (section 8.5) and the Continual board's history receives the Episodic table of that moment (section 5.1).

### 4.6 Matches that do not finish

- A **void run** (a fault on the runner's side, including a shoot-out that reaches the safety cap) is rerun by the runner on the same seed, at most twice, and never appears in the history.
- When the reruns are used up, the fixture is recorded as `result: no_result`: it counts for nobody, and the pair is not scheduled again in that rating version.
- A **no-show** (the model produced no runnable system, refused, or its API was unavailable) is a loss for that side; the match counts.
- A **retired** entrant (its model withdrawn and no longer runnable) is no longer scheduled; its matches stay in the fit and its row is marked retired.

### 4.7 External prior: the rung of the first seeding match

An external intelligence index serves only to choose the rung of the first seeding match. The rule:

1. One index version for all models (the Artificial Analysis Intelligence Index), High variant, else the default variant it lists. The index, its version and the date read are recorded on the entrant.
2. Ranks only: the new model is inserted by its index value among the board models' index values, which gives its predicted rank; the first match is against a rung (the higher of the two) of the board model at that rank.
3. Models whose index values are within 2 points count as the same rung: start against the one ranked higher on the board.
4. Without an index score, start at the position of the same vendor's previous model; without that, at the middle of the ladder.
5. The second match follows by bisection from the first result. The external score never enters a rating, a scheduling target or a stopping decision.
6. For every new entrant, the index-predicted rank and the final rank are logged; at 10–12 models the rank mapping is checked and refitted.

Evidence and limits of the index: [EVIDENCE.md](open_ranking/EVIDENCE.md), E2.

### 4.8 Founding

A board's first rating version is founded by a round robin of its founders, one match per pair. On the current boards the official Episodic round robin of 7 models is the founding round robin.

### 4.9 Worked example: wheeled soccer -19, GPT-6.2 Astra

A newcomer's path measured on wheeled soccer -19 (GPT-6.2 Astra): [EVIDENCE.md](open_ranking/EVIDENCE.md), E3.

## 5. Continual procedure

![Continual board pipeline](open_ranking/fig2.svg)

### 5.1 Eligibility: after Episodic

1. **The Episodic result enters the Continual history.** Whenever an entrant is confirmed on the sport's Episodic board, the operator appends the Episodic board as then published (each row: entrant, rating, sd, status, ladder level) to the Continual board's history as an `episodic` record. Every Continual decision reads the latest one in its prefix.
2. **Eligibility.** An entrant may enter the Continual board when all three hold:
   - its status in the latest Episodic table is confirmed;
   - its Episodic rank is within the top 4 (lower models do not enter the Continual board: "did not enter");
   - its ladder level is at or above the entry gate.
3. **Where the gate value comes from.** Gate = the rating of the L1 rung (the sport's easiest scripted level) in the ladder version in use, published with the version and updated by every refit.
4. **The entrant's ladder level** is the ladder level published in its Episodic row: the mean rating of its rungs; before its rungs are added, its seed level.
5. Status shown: an entrant without an Episodic confirmation is listed as "waiting for Episodic confirmation"; a confirmed entrant below the gate as "below the Continual gate", with its level; an eligible entrant without a series yet as "eligible, no series yet". The gate keeps series between systems that cannot yet play the sport (dozens of fouls, red cards, failed restarts) off the board, where they would spend quota and show little.

### 5.2 Choosing series opponents

```
fit      = series Bradley-Terry (section 5.4), all entrants with a series plus e
mu, sd   = fit.elo(e), fit.sd(e)
rows     = the latest Episodic table in the history (section 5.1)
m        = rows[e].elo mapped onto this board through the incumbents that have both an Episodic rating
           (rows) and a series rating (fit): the line of section 4.2 step 6, Episodic rating in place of the
           ladder level (>= 4 such incumbents: line, map_sd = leave-one-out RMS; 1-3: b = 1, map_sd = 150; none: no m)
v_ep     = rows[e].sd^2 + map_sd^2                                # widened: Episodic sd plus mapping error
t, s     = precision-weighted mean of (mu, sd^2) and (m, v_ep), as in section 4.3   (no m: t, s = mu, sd)
eligible = active, confirmed entrants with no series against e in this rating version
opponent = the eligible model nearest t (|rating - t|); ties: key(board, e, o, n)
```

Before its first series, `mu` holds only the prior, so the Episodic mapping chooses the first opponent. A newcomer plays 2 series, one against each of its 2 nearest Continual models (after the first, the target moves with the series fit, and the second opponent is the nearest model not yet met), and is then confirmed. A series in progress always goes first.

### 5.3 Series rules

1. **Length.** K = 7 matches. K is odd, so a series of seven valid matches without draws always has a winner; with one match `no_result` (six valid) a series can end level (section 5.3 rule 8).
2. **Initial state.** Both entrants start every series from the defined fresh state: an empty workspace with the sport's release kit, exactly as at the start of an Episodic match. Nothing is carried over from other series. Series are independent; learning happens inside a series.
3. **Seats.** Seats alternate match by match. The side in seat A for match 1 also holds it in matches 3, 5 and 7, so it has one A seat more (4 A, 3 B). The newcomer takes seat A in match 1 of its 1st, 3rd, ... series on the board and seat B in match 1 of its 2nd, 4th, ... series; over two series it holds seat A 7 times and seat B 7 times. In a founding series the first entrant of the pair takes seat A in match 1.
4. **Seeds.** Match k takes the next seed in the board's committed seed order (section 6.3).
5. **Between matches** both sides receive the same information: the verdict, the match statistics the sport release defines, and the replay of the match just played. Neither side sees the other's code or workspace. Both sides have the same revision budget (the preparation time and compute tier the sport release sets for the track).
6. **Saved versions.** The runner saves both sides' programs at `kickoff:1` and at full time of every match (`final:1` ... `final:7`). They are used for cross-play and the transfer test (section 5.7). Series programs never join the ladder.
7. **Matches that do not finish.** A void run is rerun on the same seed. A match whose reruns are used up is recorded as `no_result` and skipped; the series counts when at least 6 of its 7 matches (K − 1) are valid; otherwise the series is void and replayed once from the fresh state. A no-show is a loss for that side in that match.
8. **How a series is decided.** The board uses the series score share only (section 5.4). A match the sport leaves level counts half; a series whose share is exactly 0.5 (for example 3 wins, 1 draw, 3 losses) is a level series: each side gets half, with no extra match and no other tie-break.

### 5.4 Rating model

- **Series score** of entrant a: `S = sum_k r_k / L` over the valid matches (r_k = 1 win, 0.5 draw, 0 loss; L = the number of valid matches): a's share of the series' points.
- **Comparison weight**: each series enters as one comparison `(a, b, S, w)` with `w = 0.5 x n_eff`, where `n_eff = (sum w_k)^2 / sum w_k^2` (every match weighs the same, so this is the number of valid matches: `w = 3.5` when all 7 are valid). The factor 0.5 accounts for the correlation between matches of one series: both sides learn, so results are not independent.
- **Fit**: Bradley-Terry over these weighted fractional comparisons, with the prior, centring and Elo scale of the Episodic board (section 4.4). Intervals and rank ranges as in that section.
- **Published beside the rating**: the series matrix (every series with its score and per-match results), each entrant's per-match curve in each series, the cross-play of saved versions, the transfer test (section 5.7), and non-transitive triples (a beat b, b beat c, c beat a, each by a series score margin above 0.1).

### 5.5 Founding

Once pending entrants are confirmed on the Episodic board, the top 3 models of the Episodic board found the Continual board with a triangle: 3 series × 7 matches = 21. Lower models do not enter the Continual board ("did not enter"). A later model enters when it reaches the Episodic top 4, playing one series against each of its 2 nearest Continual models (section 5.2).

### 5.6 Status and stopping

An entrant with no series in progress is confirmed when one clause holds:

| Clause | Condition |
|---|---|
| width | series against at least 2 different opponents, and a 95 % half-width at most 1.15 times the board median |
| cap | its 2 entry series played (14 matches) |
| exhausted | at least one series and no eligible opponent left |

### 5.7 Cross-play of saved versions and the transfer test

Both are run by the operator offline, on CPU, without model calls, published with the series, and never rated.

- **Cross-play.** After a series, both sides' saved `kickoff:1`, `final:2` and `final:7` programs play each other, every pair of versions, on 3 calibration seeds with the seats swapped (3 x 3 x 3 x 2 = 54 games per series). The matrix shows whether later versions beat the opponent's earlier ones, and whether progress made against the series opponent holds against its other versions. Progress within a series is shown by the per-match curve and this matrix.
- **Transfer test.** Both sides' `final:7` programs play the ladder as a seeding program does, about 12 games (2 against each of the 4 nearest rungs, then more as results move them), never against the series opponent's rungs. The resulting ladder rating (the "transfer level") shows whether the improvement made in the series holds against opponents the program never met. These programs do not join the ladder.

### 5.8 Optional research measurements

Published as research measurements, never in the Continual rating; their programs never join the ladder.

- **Frozen-opponent series**: K matches against one frozen rung or reference, workspace kept. A match against the practice player counts its regulation result only.
- **Reset control**: in selected sports, the same entrant plays the same frozen opponent on the same seeds for the same number of matches, with its workspace reset before each match. The gap between the kept-workspace curve and the reset curve separates learning across matches from luck and extra attempts.

### 5.9 Worked example: wheeled soccer, Continual

How a recorded series is read as a comparison: [EVIDENCE.md](open_ranking/EVIDENCE.md), E4.

### 5.10 The paper's Continual Learning series (v1.0.1)

Moved to [EVIDENCE.md](open_ranking/EVIDENCE.md), E5: the record of the paper's six seven-match series (agents, champion software, between-match feed, saved versions, offline cross-play, update decomposition, CSI). They follow the series rules of section 5.3; the series against the champion software are frozen-opponent series (section 5.8). To run a series: `tools/continual/series.py` ([tools/continual/README.md](../tools/continual/README.md)); `eo run --persistent --series-of N` starts an ad-hoc line on public development seeds (docs/QUICKSTART.md).

## 6. Determinism

### 6.1 Tie-break key

`key(p1, p2, ...) = SHA-256("openrank-protocol/1.5|p1|p2|...")`, lower-case hex, UTF-8, parts joined by `|`. Among candidates equal after rounding, the smallest key wins. The parts always include the board, the entrant (or program), the candidate and the history length `n` (the ladder version for ladder games), so a tie is broken differently on every board and at every step, and no entrant name wins ties everywhere. Numbers are rounded before the key is consulted, to 1e-12 (information) or 1e-9 (ratings), so floating-point differences below that never change a decision.

### 6.2 Decision records

Every scheduled record carries `decided_at` (the number of history records the decision was computed from) and `for` (the entrant the decision was for). Given the history up to `decided_at`, the protocol version and the ladder version, the decision is unique. Several entrants can be in progress at once; their decisions interleave in the history and each is reproducible from its own prefix.

### 6.3 Seeds

Each board has a hidden seed cell in the sport's registered seed set; seed values and salts stay on the trusted runner, and their SHA-256 commitments are published with the sport release. The j-th match scheduled on a board (seeding, official and series matches counted together, j = 0, 1, ...) takes the index at position j of the cell's indices sorted by `SHA-256(reveal|cell|index)`. `SHA-256(reveal)` is published when the rating version opens; `reveal` when it closes. Ladder games and cross-play use the sport's registered calibration seed set, which is disjoint from the official set.

**Seed reuse (option B).** A hidden cell holds 20 seeds. Scheduled matches take its positions in the committed order, cycling; within a rating version an index is never used twice for the same pair of models, nor twice within one entrant's matches; such a position is skipped and recorded. **Seeding seeds.** A seeding match against a scripted level or the practice player runs on a public development seed of the match task, regulation only (seeding results never enter the board); the hidden duel-cell seeds are used for matches between models.

## 7. Audit trail

**Every scheduled record publishes:** board and rating version; protocol version; ladder version and its SHA-256; record type; entrant and its pinned version; seat; seed reference (`hidden-pool/<cell>/<index>`, never the seed value); `decided_at` and `for`; the decision table (every eligible candidate with its rating and expected information, the target and its sd); the verdict (score, how it was decided, validity, no_result); the replay file and the hashes of both sides' saved programs.

**Every ladder version publishes:** the sport revision; the parent version; each model's rung-selection table (every final program: mean share against the references, broken or not and why, chosen or not and why); each rung's id, source match, model, official seat and whether it is side-locked; every ladder game (programs, seed label, seats, mirrored or not, regulation only or not, regulation score, score share); ratings and sd; the fit prior; same-vendor games (flagged); the low rungs out of scheduling; the mapping (a, b, map_sd, shared models); parameters; the version's SHA-256. Every seeding decision records the ladder version it used.

**What pages show.** Ladder ratings are internal: they choose opponents and map. Pages show each rung's model (or reference), rank and tier only; the numbers live in the machine-readable audit files, where every decision can be recomputed. While a ladder version is in use, the rungs' code is published as hashes; in full when the version is retired.

**Verification.** `python3 -m tools.openrank audit --history H.json` recomputes every decision from its own prefix and lists any difference (exit status 1). `python3 -m tools.openrank next --board episodic --sport S --history H.json` prints the next match (or the next offline batch) and why. `rungs` and `ladder-plan` print the rung selection and the founding round robin.

## 8. The ladder (program pool)

![Ladder life cycle](open_ranking/fig3.svg)

### 8.1 Members

- **Rungs**: 3 per board model: its 2 Episodic final programs nearest its median plus its own strongest one (section 8.2). The strongest one lets the top of the ladder grow as models improve.
- **The references are rungs too**: L1, L2, L3 and the practice player are ordinary rungs, like the models' programs. They have no special role and no fixed rating. Today the practice player still stands above most programs; as models improve, the references drift to the bottom of the ladder. With 7 models the ladder has 25 rungs.
- **Positions come only from games**: all rungs are ordered by one joint fit, and every refit can move them. The ladder has no fixed zero; the board sets its scale through the option-A line (section 4.2 step 6).
- No other program joins the ladder: seeding programs, the final programs of official matches that are not chosen as rungs, series programs and research programs are only measured on it.
- The ladder is bound to one sport revision (section 8.6).

### 8.2 Rung selection

1. **Candidates**: the model's Episodic final programs of the sport, one per board match (6 per model with 7 models).
2. **Qualification floor**: a final qualifies as a rung candidate only if it acts, does not crash, and scores a share of at least 0.10 against the sport's weakest scripted level (parameter `qual_reference`, default L1; a sport with a lower level used only in Checkpoint Evaluation uses it, e.g. badminton's L1W), measured in the games played for the rung choice or in existing Checkpoint Evaluation results. Unqualified finals are never rungs and are not acceptance cases.
3. **Representative score**: the program's rating on the ladder.
   - Once the ladder exists (a new model after confirmation): each qualified final plays as a seeding program does, from the model's seed level, 2 games against each of the 4 nearest rungs with at most 2 more rounds (section 4.2 step 4); its rating against the fixed ladder ratings comes from these games.
   - At the founding (no ladder yet): **existing results**, the mean score share against L1, L2, L3 and the practice player in the Checkpoint Evaluation replays.
4. **Choice**: the 2 programs whose score is closest to the model's median, plus the strongest remaining one (its own strongest program); equal distances or scores by the published key.
5. **Too few qualified programs**: only the qualified ones are used. With 1, the model has 1 rung; with none, the model stays off the ladder and out of the mapping line, and stays on the board ("not on the ladder in this sport"). A model's level is the mean of its rungs (the median was no better).

### 8.3 Founding games

Played on the **current sport revision**, CPU only, no model calls:

1. **Games**: a round robin. Every pair of rungs plays 2 games, one per seat; rungs of one model never meet; each reference counts as a model of its own, so the references meet each other too (6 pairs, 12 games). 25 rungs: 300 pairs less 21 same-model pairs, 279 pairs and 558 games. Seats as in section 8.4; two rungs locked to the same seat do not meet.
2. **Scoring**: score share `s = own goals / (own + opponent's)`, regulation only; 0:0 and every level regulation result count 0.5; penalties never count. Games against the practice player run with the draws flag.
3. **Fit**: one joint Bradley-Terry fit of all ladder games (fractional results), no rung pinned; each rung's prior is 0.05 of a win and 0.05 of a loss against a virtual rung at the centre. A model's ladder level = the mean rating of its 3 rungs.
4. **Mapping**: ladder levels reach the board through the line over the shared models (option A); the line also sets the ladder's scale. The slope at the founding is stored with ladder v1 as the base of the slope check.
5. **Initial order**: existing results (the Checkpoint Evaluation games of programs against the references) only order the plan; the round robin's games do not depend on it.

Why a round robin and a weak prior: [EVIDENCE.md](open_ranking/EVIDENCE.md), E6.

### 8.4 Seats and colour mirroring

- Two games against one opponent are one per seat.
- **Colour mirroring**: when a frozen program sits in the other seat, the runner swaps the colour, team and direction fields of its observations and commands to its original side, so the program always sees itself as its own team. The runner switch is `mirror_colours`; every game job lists the programs to mirror. References are scripts that play either seat and never need mirroring.
- **Until mirroring is implemented**: a program that is side-confused in its other seat (side-locked) plays only its official seat; two rungs locked to the same seat do not meet, and that pair stays empty in the founding round robin.
- In the first wheeled-soccer pool, 7 of 44 programs are side-confused in the other seat (offside calls and red cards jump from about 0 to 4–40 a game). With simulated mirroring, these 7 programs' rank error drops from 2.61 to 1.10.

### 8.5 The ladder changes with every new model

After an entrant is confirmed on the Episodic board:

1. **Picking and joining**: each of its qualified Episodic finals plays, from its seed level, 2 games (one per seat) against each of the 4 nearest rungs, with at most 2 more rounds; 3 are chosen by the ladder ratings from these games (section 8.2), and the chosen rungs join the ladder with these games. Games already played count. About 48 games for 4 finals; the count does not grow with the ladder. The starting prediction is the seed level of the seeding stage (the 2 live seeding results and the seeding programs' offline games), frozen when the model is confirmed; rung-choice and qualification games never change it.
2. **Neighbour games (optional)**: when new models crowd the top of the ladder, the operator may add 3 or 5 neighbours on each side for the new rungs, 2 games each (parameter `neighbours`, default 0). On the real -19 data this changes nothing; with new models only 40 Elo apart, within one rank rises from 76 % to 77 % (3 a side) or 78 % (5 a side).
3. **Full refit**: all rungs are refitted jointly on all ladder games, the mapping line is refitted, and a new minor version is recorded (1.1, 1.2, ...). Earlier versions stay; every seeding decision records the version it used.
4. **Earlier placements stay valid**: a placement only picks live opponents, and official ranks come only from official matches, so a placement made on an older version is never redone.
5. **Low rungs stay in scheduling**: as stronger models add rungs at the top, the references and weak models' rungs drift to the bottom; they are played only when a new program is near them, so they cost no games, and they stay in the fit. For now no rung leaves scheduling. This is revisited above about 15 board models, when a founding round robin gets costly (25 rungs about 560 games, 34 about 1,060, 64 about 3,900).

Semi-simulation of a growing ladder (new rungs and the references stay in order): [EVIDENCE.md](open_ranking/EVIDENCE.md), E7.

### 8.6 Versions

| Change | Effect |
|---|---|
| A new model's rungs join (minor version) | The new rungs join with their rung-choice games; all rungs are refitted jointly and the mapping refitted; earlier versions stay; board ratings stay (ladder results never enter a rating). |
| A rung changes (its program or the sport code under it, e.g. the practice player on -19a) | It joins as a new rung and replays the round robin, regulation only; the old rung stays on record and in the fit, no longer scheduled, labelled with its revision; entrants play on the new revision while the board keeps its matches with their revision recorded. |
| The sport revision changes (a changed task release without certified equivalence) | Rungs selected again (from existing results), founding games played again on the new revision, a new ladder v1; both boards open a new rating version; earlier versions are frozen and stay public. |
| Protocol rules change | A new protocol version; every board opens a new rating version. |
| Sport release certified equivalent | Results carry over within the equivalence class. |
| Entrant retired | No longer scheduled; its matches stay in the fit; its rungs stay on the ladder. |

Any change that alters match outcomes (physics, refereeing, rules, body, kit) makes a new task release. The cost of founding again (about 558 CPU games, about 45 USD) counts toward the cost of the fix itself.

### 8.7 Acceptance test per sport

Before a sport's ladder goes live (and for every new ladder v1), the operator runs a leave-one-out test offline, CPU only:

1. Each board model in turn acts as a newcomer: its rungs leave the ladder, its programs play the ladder as in section 4.2 step 4, and its seed level is computed. **Test cases** = every pair of its qualified final programs.
2. The mapping is fitted on the other models, the seed level mapped onto the board, and the first opponent chosen as in section 4.3.
3. Its rank among all board models is compared with its board rank, and its first opponent is checked to be a neighbour.
4. **Pass**: at least 80 % of cases within one board rank, and at least 90 % of cases with a neighbour as first opponent. On a fail the sport's ladder is not used for seeding until the cause is found (rung choice, mapping slope).
5. **Ties**: models with equal board rating form a tied group with a rank range; a case is within one rank if its placed rank is within one of that range; the first opponent counts as a neighbour if it is any member of the entrant's tied group or of the adjacent distinct board level above or below. The qualification floor removes the weakest programs from the test, so acceptance speaks for the range the ladder covers.

The results (each case's seed level, mapped value, rank, first opponent) are published with the ladder version (wheeled soccer and badminton: [EVIDENCE.md](open_ranking/EVIDENCE.md), E8).

## 9. Entrant rules

1. **Pinned version.** One entrant = one provider model identifier and snapshot, one reasoning-effort setting, one harness version and tool configuration. Changing any of them makes a new entrant with its own row. Versions are never updated in place.
2. **Who runs matches.** The operator runs every scheduled match on its trusted runner, which holds the hidden seeds. Third parties submit an entrant (the model access for the entrant's seat and the pinned version) and accept these rules. Practice on the public development seeds and kit is open to everyone and never enters a board.
3. **Same conditions for everyone.** Compute tier, preparation time, wall-clock limits, network access (model API only, through the operator's proxy) and between-match information are those the sport release sets for the official track, the same for both seats.
4. **No choosing opponents.** Every opponent is set by the protocol. An entrant cannot request, avoid or replay an opponent.
5. **What an entrant is told.** The sport's rules and the rules of this protocol. During its runs it is never told ladder ratings, rung identities, its seed level, the matchmaker's target or the board history.
6. **Everything registered is shown.** Every registered entrant appears with all its results. Withdrawing an entrant retires it; its results stay. This prevents testing many variants privately and publishing only the best.
7. **No-shows and void runs** are handled as in section 4.6 and section 5.3.
8. **Incumbents' models.** The operator keeps every board model able to play (quota, accounts, machines); a match waits for its opponent. An incumbent whose model has been withdrawn by its provider and truly can no longer be called is retired; the protocol then schedules other opponents.

## 10. Cost

All costs are per sport. Live matches count the newcomer's seat (on subscription accounts a frontier model's seat-match is about 1–1.5 % of a Pro account week); offline games are CPU only, about 0.08 USD each.

| Item | Live matches (newcomer's seat) | Offline games (CPU) |
|---|---|---|
| Building the ladder (once per sport revision) | 0 | rung selection 0 games (existing results); founding round robin about 558 games, about 45 USD, 4 machines about 5 hours (34 rungs about 1,060 games, 64 about 3,900) |
| Episodic, per new model | 2 seeding + about 4.2 official | about 24 seeding + about 48 to pick its rungs, about 72 games, about 6 USD; the same with 10 or 20 board models |
| Continual (optional), per new model | 2 series, 14 matches | 54 cross-play games per series; about 12 per `final:7` program |

Accuracy measured on wheeled soccer -19, the semi-simulations behind the design and the evidence for official matchmaking: [EVIDENCE.md](open_ranking/EVIDENCE.md), E9.

## Appendix A. Parameters of openrank-protocol/1.5

| Group | Parameter | Value |
|---|---|---|
| Ladder | Members | 3 rungs per board model + L1, L2, L3, practice player (ordinary rungs) |
| Ladder | Rung candidates | the model's Episodic final programs of the sport (one per board match) |
| Ladder | Rung choice | qualification floor: acts, does not crash, share ≥ 0.10 against the weakest scripted level; by ladder rating (a new model: each final's games against its 4 nearest rungs; the founding: existing results against the references) the 2 closest to the model's median plus the strongest remaining one; too few: only the qualified ones (none: off the ladder and the mapping); model level = mean of its rungs |
| Ladder | Founding games | round robin: 2 games per pair of rungs from different models, one per seat; none within one model; the references meet each other too (558 with 25 rungs) |
| Ladder | Fit | joint Bradley-Terry, per-rung prior 0.05 (`fit_prior`: 0.05 of a win and 0.05 of a loss against the centre) |
| Ladder | Regulation only | every game against the practice player: level 0.5, no shoot-out, no extra time (draws flag) |
| Ladder | Scoring | score share = own / (own + opponent), regulation goals only; level 0.5; penalties never count |
| Ladder | Scale | no rung pinned; set by the board through the option-A line |
| Ladder | Seats | one game per seat per pairing; `mirror_colours` on: the runner mirrors colours; off: side-locked programs play only their official seat |
| Ladder | New rungs | after confirmation: each final plays its 4 nearest rungs (at most 2 more rounds), 3 are chosen and join with these games (extra neighbour games: parameter `neighbours`, default 0); full refit, minor version |
| Ladder | Low rungs | none leaves scheduling for now; revisited above about 15 board models |
| Ladder | Binding | one sport revision; a revision change means a new founding (a new v1) |
| Ladder | Pages show | rungs' model (or reference), rank and tier; ratings only in the audit files |
| Ladder | Acceptance test | leave-one-out: ≥ 80 % within one rank and ≥ 90 % first opponent a neighbour; tied models share a rank range and neighbours include the tied group and the adjacent levels; qualified finals only |
| Episodic | Seeding matches | 2 against rungs: the first from the external index (rank insertion; within 2 points the same rung, start at the higher; no score: the vendor's previous model, else the middle rung), the second by bisection |
| Episodic | Offline games per seeding program | 2 v each of the 4 rungs nearest the predicted level, at most 2 extra rounds (about 12 per program) |
| Episodic | Mapping | ≥ 4 shared models: least-squares line, map_sd = leave-one-out RMS; 1–3: b = 1, map_sd = 150 Elo; none: board median, map_sd = 300 Elo; warning when b is more than 40 % away from the founding slope (no founding slope: outside 0.4–0.95) |
| Episodic | Match results | the sport's own procedure: football shoot-out with sudden death (safety cap only against software faults); American football NCAA overtime; basketball 3x3 and tennis level = 0.5; a coin toss is no outcome; the practice player counts in regulation |
| Episodic | Matches per pair | 1 |
| Episodic | Status: minimum / width / cap | 4 / 1.15 × board median / 12; or no informative opponent (< 0.05); or every board model met |
| Episodic | Rank-range separation | P ≥ 0.95 |
| Continual | Eligibility | Episodic confirmed, within the Episodic top 4, and ladder level ≥ the L1 rung's rating in the ladder version in use |
| Continual | First opponent | the Episodic rating mapped onto this board by the same line rule, sd widened by the mapping error |
| Continual | Founding plan | the Episodic top 3 play a triangle (21 matches); lower models did not enter |
| Continual | Series length K / valid | 7 / ≥ 6 valid matches |
| Continual | Series score / comparison weight | equal-weight share (0.5 is a level series) / 0.5 × n_eff |
| Continual | A newcomer's series | one against each of its 2 nearest Continual models, then confirmed |
| Continual | Cross-play checkpoints / seeds | kickoff:1, final:2, final:K (final:7) / 3 |
| Continual | Transfer test | each `final:7` program plays about 12 games on the ladder; never joins it |
| Continual | Seats | alternate match by match; the side in seat A for match 1 holds it in matches 1, 3, 5, 7; a newcomer starts in seat A in its 1st, 3rd, ... series and in seat B in its 2nd, 4th, ...; a founding series: the first entrant of the pair starts in A |

`python3 -m tools.openrank params` prints the same table from the code.

## Appendix B. History format

A history is JSON: `protocol`, `board` (`episodic` or `continual`), `sport`, `revision` (the sport revision; must match the ladder), `rating_version`, `hidden_cell`, `hidden_cell_size`, `reveal_sha256`, `pool` (a ladder version), `entrants` (`id`, `founder`, `active`, `joined`, optional `external_index` and `predecessor`: the same vendor's previous model), and the `records` in time order:

| Type | Fields |
|---|---|
| `seeding` | `entrant`, `rung`, `score` (score share) or `goals` ([own, opponent], regulation), `seat`, `decided_at`, `ladder_version`; a record against the practice player with `decided_by` `shootout` or `overtime` is refused |
| `replay` | `entrant`, `program`, `stage` (`seeding`, `official`, `series`, `checkpoint` or `rung`), `opponent`, `score` or `goals`, `seat`, `unit`, optional `mirror` |
| `health` | `entrant`, `program`, `broken` (empty or the reason), `side_locked` |
| `official` | `a`, `b`, `score_a`, `seat_a`, `result` (`valid` or `no_result`), optional `decided_by` (`regulation`, `overtime`, `shootout`: win or loss as decided; `level`: 0.5; `coin_toss` is refused), `for`, `decided_at` |
| `series` | `series`, `a`, `b`, `k`, `score_a`, `seat_a`, `result`, `for`, `decided_at` |
| `episodic` | `rating_version`, `table` (rows `entrant`, `elo`, `sd`, `status`, `pool_level`; Continual board only) |
| `status` | `entrant`, `status`, `why`, `decided_at` |
| `retire` | `entrant` |

While a history is parsed, every key containing "seed" is dropped, so a hidden seed value can never enter a decision. A history carries its protocol version (`protocol`); the code loads only histories of its own version (v1.5). A board that continues from a v1.4 history keeps every played record as it is: its history is set to v1.5 and each record decided under v1.4 is marked `"protocol": "openrank-protocol/1.4"`, which `audit` counts apart and never recomputes or re-scores; a v1.4 history as a whole is audited with the v1.4 code. Tie-break keys differ between versions (section 6.1). A ladder file carries over and is refitted.

## Appendix C. Version history

| Version | Change |
|---|---|
| v1.5 | Series length K = 7 (was 5). The v1.0.1 wheeled-soccer series were played over seven matches, and seven is the rule from now on. Everything derived follows: the side in seat A for match 1 also holds matches 3, 5 and 7; a series counts with at least 6 valid matches; comparison weight 3.5 with all matches valid; founding triangle 21 matches; a newcomer's two series 14 matches; cross-play and transfer test use `final:7`. Protocol id `openrank-protocol/1.5` (new tie-break keys). No played result is re-scored. |
| v1.4 | Ladder as a round robin of rungs with a per-rung prior of 0.05; the practice player counts in regulation; series K = 5. |
| v1.3 and earlier | In the repository's history. |
