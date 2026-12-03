# Open Ranking Protocol: evidence, worked examples and the paper's series

The rules are in [OPEN_RANKING_PROTOCOL.md](../OPEN_RANKING_PROTOCOL.md) (v1.5). This file holds what supports
them and what was run under them: the measurements and simulations behind the design choices, the worked examples on
wheeled soccer, and the record of the paper's seven-match series. Some of it was measured under earlier protocol
versions (v1.2 to v1.4, the protocol's Appendix C); each such part says so. Section numbers in parentheses refer to
the protocol.

Contents: E1 seeding (section 4.2) · E2 the external prior (section 4.7) · E3 worked example, Episodic (section 4.9)
· E4 worked example, Continual (section 5.9) · E5 the paper's Continual Learning series as run (section 5.10) · E6
the founding round robin (section 8.3) · E7 a growing ladder (section 8.5) · E8 acceptance results (section 8.7) ·
E9 accuracy and cost (section 10)

## E1. Seeding: why a line, two programs, and extra rounds (section 4.2)

- **The line.** The ladder rates on score share and the board on win / draw / loss, so the scales differ. On wheeled soccer's 7 models, the score-share line has a leave-one-out mean error of 110 Elo with all 7 ranks right; win / draw / loss with an identity mapping has 239 Elo and 4 right. The line needs at least 4 shared models to be stable; with fewer, a shift only.
- **Two programs.** One model's programs differ in strength with a standard deviation of 98–210 Elo. With one seeding program, "first opponent a neighbour" tops out at 85–90 % even with noise-free games; with two programs at 94–98 %.
- **Extra rounds.** From 2 live results alone the predicted level is off by about ±270 Elo; with the 4 rungs fixed once and never adjusted, 94.5 % land within one rank and 83.7 % meet a neighbour first in the semi-simulation; with the extra rounds 98.3 % and 91.5 %, at the same median of 24 games.
- **2 games per opponent suffice.** With 2 games per opponent (one per seat), the leave-one-out error of the mapped model levels has a median of 97 Elo (110 with 6 games per opponent).

Wheeled soccer -19 founds at b = 0.67 (the same games under v1.3's prior of 0.5: 0.79; neighbours only: 1.72).

## E2. The external prior: evidence and limits (section 4.7)

- On the 7 board models the index agrees with our overall Episodic board at Spearman ρ = 0.96; per sport the mean is 0.87 (Episodic) and 0.81 (Continual).
- Leave-one-out (126 per-sport cases): starting from the index is off by 0.65 ranks on average, the middle rung by 1.71; 84 % within one rank (middle rung: 42 %).
- On a sport with a ladder the start changes only the game count: in the semi-simulation accuracy stays (98.2 % / 90.4 %) and each newcomer needs about 2 games fewer.
- The index separates frontier models least well: on Continual boards its mean ρ among frontier models is only 0.39; racing and Continual tennis and curling agree least (ρ 0.49–0.64). GPT-6.2 Astra and Gemini 4 Carbon both score 60; one beats Fable 5.2, the other ranks below Opus 5.5.

## E3. Worked example: wheeled soccer -19, GPT-6.2 Astra, Episodic (measured; section 4.9)

The board is the official Episodic board of 7 models and 21 matches. Ladder v2: 3 rungs per model plus the 4 references, 25 rungs, under this protocol's round robin and fit (578 counted rung-v-rung games).

- **First seeding match.** GPT-6.2's index is 60, within 2 points of Fable 5.2's 62, so it plays Fable 5.2's highest rung: won 2:1 (share 0.67).
- **Second seeding match.** After a win, bisection upwards: the practice player. 1:1 at full time, counted 0.5 (regulation only, no shoot-out).
- **Offline games.** The two seeding programs played 24 games: 2 against each of the 4 nearest rungs, then more as their results moved them (Gemini 4 Argon's strongest rung, Fable 5.2's third rung).
- **Seed level.** 26 results: 1741 ± 92 on ladder v2; through the line `board = 383 + 0.671 × ladder level` (map_sd 129) it maps to 1552 on the board, rank 1; first opponent Fable 5.2, its neighbour.
- **Official matches.** 4 wins in 4: 3:0 Fable 5.2, 5:0 Opus 5.5, 10:0 GPT-6 Astra, 1:0 Gemini 4 Argon; 1538 ± 251, confirmed by "no informative opponent", rank 1 (range 1–4).
- **Joining the ladder.** Its 4 finals each played the rungs nearest its seed level (36 games, at most 2 more rounds); these games picked EPI1 (strongest, 1802), EPI2 (1593) and EPI3 (1559), and EPI4 (1455) did not join. On ladder v2.1 GPT-6.2 has the highest ladder level; the 8-model acceptance test has 101 cases, 100 % within one rank and 97.0 % a neighbour first.

**Data and limits of the example.**

- The two seeding matches and the 4 official matches are live matches scheduled under v1.3; the second, against the practice player, is counted at its regulation 1:1 as v1.4 and v1.5 require. The first opponent under this protocol is the same as under v1.3 (Fable 5.2).
- The offline games, the rung choice and the 12 reference-pair games were played under this protocol on -19; the -19a practice player then joined as a new rung (ladder v2.2).

## E4. Worked example: wheeled soccer, Continual (recorded under v1.4; section 5.9)

GPT-6.2 Astra's 8 matches against the practice player are a frozen-opponent series against a reference: a research measurement. Its 8 matches against Fable 5.2 (both keeping their workspaces) were the first learning-versus-learning series on record (the seven-match series of section 5.10 came later); the protocol did not schedule it and its seeds were not drawn from the board's committed order, so it is not an official series. Read under protocol v1.4 (K = 5), its first 5 matches L W L W W give a series score of 0.6 with comparison weight 2.5; as a single comparison this puts GPT-6.2 Astra about 58 Elo above Fable 5.2, with a 95 % half-width of about 400 Elo on the difference, which is why every entrant needs at least two series. A seven-match series has comparison weight 3.5 and a somewhat narrower interval.

## E5. Continual Learning Wheeled Soccer v1.0.1: what was run (the paper's series; section 5.10)

The paper's series of wheeled soccer were played on the v1.0.1 code over seven matches each, the series length of
section 5.3. This section records how they were run. The three series between agents are series of section 5.3
between the Episodic board's top three, the form of the founding triangle of section 5.5; the three series against
the champion software are frozen-opponent series (section 5.8), shown apart from the Continual rating.

| Item | As run |
|---|---|
| Code | task version v1.0.1: `soccer_ssl-19a`, core `0.5.41` ([RELEASES.md](../RELEASES.md)); Engineer track |
| Agents | three pinned rows of `players/players.toml`: `astra62-sub` (GPT-6.2 Astra, Codex), `fable52-cc322` (Claude Fable 5.2, Claude Code), `gemini-carbon` (Gemini 4 Carbon, Antigravity CLI); reasoning effort high |
| Champion software | TIGERs Mannheim's Sumatra, the software of the RoboCup Small Size League champions, run unmodified; the same program in every match, with no learning between matches |
| Series | six: one per pair of agents (three) and one per agent against the champion software (three) |
| Length | seven matches per series (K = 7, section 5.3); every match counts, and the seats were told "match k of 7" from match 1 |
| Workspace | one per agent and series, starting empty; its programs, notes and home carry from each match into the next (persistent lines, `framework/competition/persistent.py`; carried state up to 20 GiB) |
| Between matches | from match 2 on, each seat gets the series feed of its earlier matches in the series: the broadcast video, the referee's event log, the statistics and its own record (`framework/run/series_feed.py`: `/app/series/prev`, `/app/series/library`); never the other side's code or workspace |
| Each match | a preparation window of one hour, then the match in real time (1/1); one seat of 16 vCPUs per agent; the two sides swap seats after every match (section 5.3, rule 3) |
| Results | win 1, draw 0.5, loss 0. Between two agents a match level after regulation goes to a penalty shoot-out, and the shoot-out winner wins the match (section 4.4). Against the champion software a level score is a draw (regulation only) |
| Seeds | series between agents: hidden seeds of the sport's official duel cell in the committed order (section 6.3); series against the champion software: public development seeds |

**The champion software as an opponent.** It plays the other team as a platform program: level 4 of the `match`
format, in its own process on 8 dedicated CPUs, from the image `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0` (the practice player's image
`ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0` plus the native layer; `sports/soccer_ssl/opponents/sumatra.py`). It is the same program the agents meet as the sport's practice player
(`sports/soccer_ssl/practice_player/champion.py`) through the practice-player interface during preparation.

**Saved versions.** Version k of an agent in a series is the program it carries from match k into match k + 1:
the program saved after match k (`final:k` in section 2). The Runner snapshots each seat after every match
(`framework/ckpt/snap.py`); `eo controllers RUN...` lists a line's programs and `eo replay-controller` replays one,
with its model access cut.

**Offline cross-play of saved versions.** All offline games replay saved versions without model access, on public
seeds that no live match used. In each series between agents, version i of one agent meets version j of the other
in the 19 cells with |i − j| ≤ 1 of the 7 × 7 grid, eight games per cell (four seeds, both seat orders). Two further
cells, the last version of each agent against the other's first, eight games each, compare first and last versions.
In each series against the champion software, every version plays it on eight seeds. Every version also plays fixed
references, four games per reference: the scripted levels L2 and L3 and, for the series between agents, the champion
software; a version's level is the equal-weight mean of its goal share against them. Goal share is an agent's share
of the regulation goals of a game. Intervals are 95 % percentile bootstrap intervals over seeds and seat orders
(10,000 draws); in a series between agents one draw resamples the eight seed and seat-order units and applies them to
all 19 cells.

**Update decomposition.** S(A_i, B_j) is the mean goal share of A's version i against B's version j (the paper's
appendix also reports it on match points, a shoot-out win counted as a win). An update of A
is scored against B's version before and after B's own update, and the two steps are averaged (a two-factor Shapley
decomposition): `phi_A(i) = 1/2 [S(A_i+1, B_i) - S(A_i, B_i)] + 1/2 [S(A_i+1, B_i+1) - S(A_i, B_i+1)]`. `phi_B(i)`
averages B's two steps in the same way, also in A's score. For either order of the two updates the steps sum to
S(A_i+1, B_i+1) − S(A_i, B_i), so over the six updates the sums of `phi_A` and `phi_B` add up to S(A_7, B_7) − S(A_1, B_1)
exactly. A's gain from its own updates is the sum of `phi_A`; B's is the sum of `-phi_B`, since the two scores of a
game sum to 1. The decomposition is exploratory, defined after the first offline games had been seen, and uses the
19 core cells only.

**Competitive Self-Improvement score (CSI).** For an agent m, CSI is the mean over its opponents that also update of
`(1 / (K - 1)) * sum_i phi_m|o(i)` with K = 7 versions (updates i = 1 to 6), where `phi_m|o(i)` is the contribution of m's update i in its series against o,
in m's own score: the mean contribution of one of its own updates to its head-to-head goal share. It
depends on the opponent set, the sport's scoring and the level an agent starts from; the study has one series per
pair, three agents and one sport, so CSI is reported as a proposed index.

**An earlier run.** The same six series were first played with the operator's driver switching the series feed off
(seats told "match k of 5" for matches 1 to 5, then two more matches). That run is kept on record under its own label;
the paper's results come from the run described above.

**Running a line yourself.** `eo run --persistent --series-of N` starts an ad-hoc line on public development seeds,
and `eo run --persistent --carry-from RUN_ID` plays its next match from that valid Run's snapshots; an ad-hoc line keeps
each seat's snapshot in its seat. Persistent lines run on the Compose and apptainer backends (docs/QUICKSTART.md).
The seven-match schedule with seat swaps and the champion-software opponent are made by the series driver,
`./eo series` (tools/continual/README.md); the offline cross-play and analysis of the study belong to the paper's materials
(docs/RELEASES.md, "Paper tools outside this repository").

## E6. The founding round robin: why a round robin and a weak prior (section 8.3)

- **The prior squeezes a chain.** With neighbour games only, distant rungs are linked by a long chain of neighbours, and a prior of half a win and half a loss per rung pulls them all towards the middle. A noise-free example: 12 rungs 150 Elo apart, 2 games per pair, a true span of 1,650 Elo; prior 0.5 fits 292, prior 0.05 fits 1,124.
- **Matchup effects.** In the -19 records L1's neighbours mostly lose to it and L2's mostly beat it, so with neighbour games only the order of L1 and L2 is close to a coin toss. In a round robin every rung has met every other rung, so the order comes from the same comparisons.
- **Checked on the -19 round robin** (the round-robin fit as the reference; each scheme subsampled 400 times from these records):

| Scheme | Founding games | L1 < L2 < L3 < practice player | Leave-one-out within one rank |
|---|---|---|---|
| v1.3: 3 neighbours per side, prior 0.5 | 137 | 10 % | 91.5 % |
| 3 neighbours per side, prior 0.05 | 137 | 45 % | 98.9 % |
| **Round robin, prior 0.05 (this protocol)** | **558 (546 played on -19)** | **100 %** | **99.9 %** |

- The first two rows take the round-robin fit as the reference, 400 subsamples of these records; the last row is the leave-one-out test of section 10 (300 resamples). The round robin costs 558 games (about 45 USD), once per sport revision.

## E7. A growing ladder: do new rungs and the references stay in order (section 8.5)

Semi-simulation: the -19 data plus 5 synthetic models stronger than the practice player, joining one at a time with 3 rungs each, the whole ladder refitted each time; 300 resamples each.

| Spacing of the new models | New rungs | Within one rank (after 3 / 5 joined) | First opponent a neighbour | New models in true order | Games per new model (picking + neighbours) |
|---|---|---|---|---|---|
| 150 Elo | **no separate neighbour games (adopted)** | 100 / 100 % | 99 / 100 % | 99 / 99.7 % | about 94–109 + 0 |
| | 3 a side | 100 / 100 % | 99 / 99.7 % | 99 / 100 % | + 1 |
| | 5 a side | 100 / 100 % | 99.7 / 99.7 % | 100 / 100 % | + 2–5 |
| | every rung | 100 / 100 % | 99.7 / 100 % | 100 / 100 % | + 129–169 |
| 40 Elo (less than one model's spread between programs) | **no separate neighbour games (adopted)** | 65 / 76 % | 53 / 66 % | 45 / 28 % | about 97 + 0 |
| | 3 a side | 65 / 77 % | 53 / 66 % | 51 / 36 % | + 3–6 |
| | 5 a side | 66 / 78 % | 56 / 70 % | 63 / 52 % | + 8–14 |
| | every rung | 70 / 82 % | 57 / 74 % | 63 / 58 % | + 131–165 |

- L1 < L2 < L3 < practice player stays at 100 % for every scheme and spacing.
- Once the references sink to the bottom they are no longer scheduled, and their round-robin games hold them in place.
- When new models crowd together every scheme loses accuracy; the limit is the spread of the seeding programs. Neighbour games help a little only here (5 a side: Kendall 0.98; none: 0.96). Playing 5 a side in one step without adaptive rounds is worse and dearer (62 % when crowded, 112 games per new model).

The game counts in this table are those of the semi-simulation's synthetic models; a live newcomer's count is in E9.

## E8. Acceptance results (section 8.7)

- Wheeled soccer -19: 7 models, 95 cases; under the v1.5 fit 100 % within one rank and 96.8 % a neighbour first (the same games under v1.3's fit: 96.8 % and 91.6 %); with GPT-6.2 added (ladders v2.1, v2.2, 8 models) 101 cases, 100 % and 97.0 %.
- Badminton badminton-g1-17: the weakest scripted level is L1W, used only in Checkpoint Evaluation; under the qualification floor the qualified finals are Fable 5, Astra 6, Opus 5, Gemini 2, Kimi 4, DeepSeek 3, GLM 0; map_sd 188 → 134; acceptance with the tie rule 100 % / 100 % (literal reading 91.1 % / 86.7 %).

## E9. Accuracy and cost (section 10)

**Accuracy (measured -19 games).** Each of the 7 models in turn enters as a newcomer; every pair of its qualified finals is a case; 300 resamples. Games are drawn from the -19 round-robin, founding and acceptance records; the truth is the joint fit of the -19 round robin. Seeding: 2 bisection games from the middle rung stand in for the live seeding matches, then the 4 nearest rungs.

| New rungs | Within one rank (seed / after the rungs join) | First opponent a neighbour | L1 < L2 < L3 < practice player | Games per new model today (7 models) | With 10 board models | With 20 board models |
|---|---|---|---|---|---|---|
| **no separate neighbour games (adopted)** | **100 % / 100 %** | **95.4 %** | **100 %** | **72 (about 6 USD)** | **72** | **72** |
| 3 neighbours a side | 100 % / 100 % | 95.4 % | 100 % | 72 + 6 = 78 (6.2 USD) | 78 | 78 |
| 5 neighbours a side | 100 % / 100 % | 95.4 % | 100 % | 72 + 17 = 89 (7.2 USD) | 89 | 89 |
| 5 a side in one step, no rounds | 100 % / 100 % | 96.7 % | 100 % | 112 (9.0 USD) | 112 | 112 |
| every rung | 100 % / 100 % | 95.4 % | 100 % | 72 + 94 = 166 (13.3 USD) | 238 (19.0 USD) | 418 (33.4 USD) |

- Model order v truth: Kendall 0.999 for every scheme.
- 72 games: in this back-test each board model has 6 Episodic finals (one per round-robin match), and two of them stand in for the seeding programs, so its 72 games are about 24 seeding games and about 48 rung-picking games, the same count as a live newcomer's (2 seeding programs, 4 official finals; section 10). The schemes are the same up to that point, so the seed is equally accurate.
- Neighbour games do not raise accuracy on the real data and help a little only when new models crowd the top (E7); with every rung the cost grows with the ladder.
- The -19 acceptance test under this protocol's fit: 7 models, 95 cases, 100 % within one rank and 96.8 % a neighbour first; 8 models (ladder v2.2), 101 cases, 100 % and 97.0 %.

### Semi-simulation of the rung count and the entrant's games (prior 0.5 fit, neighbour founding)

**Accuracy (semi-simulated).** Leave-one-out over the 7 models, 6 pairs of programs per model, each design repeated 200 times. Each game's share is drawn from the real match with the closest expected share, keeping real shut-outs, draws and noise; the gap between frozen programs and live play comes from real data. Every design uses 3 neighbours on each side and a newcomer on the 4 nearest rungs with extra rounds:

| Design | Full ladder: rungs / founding games | Newcomer games | Within one board rank | First opponent a board neighbour | Mean rank error |
|---|---|---|---|---|---|
| 2 rungs per model (median) | 18 / 96 | 24 | 98.6 % | 92.4 % | 0.32 |
| **3 rungs per model (2 median + strongest), model level = mean of 3 (adopted)** | **25 / 138** | **28** | **98.1 %** | **91.1 %** | **0.36** |
| 3 rungs per model, model level = the 2 median rungs only | 25 / 138 | 28 | 97.4 % | 90.5 % | 0.35 |
| every final program | 45 / 288 | 34 | 96.8 % | 90.2 % | 0.36 |

**A newcomer stronger than every board model.** Its two seeding programs are the strongest model's (Fable 5.2) programs plus 150 Elo, with Fable kept on the board and the ladder: the adopted design ranks it first in 98.8 % and gives Fable as its first opponent in 100 %; with +300 Elo both are 100 %. With 2 rungs per model the figures are 98.8 % and 99.9 %: on today's data the strongest rung adds no measurable help in this case; it keeps room at the top of the ladder for stronger models to come.

"First opponent exactly the nearest-rated model" stays at 42–58 % in every design: neighbouring models are only 136–204 Elo apart on the board while each model's board sd is 154–241 Elo, so the board's own neighbour order is uncertain. The scheduling target is therefore "a neighbour first".


### Which design choices change the accuracy, and which do not (prior 0.5 fit)

| Design | Founding games | Newcomer games | Within one rank | Neighbour first |
|---|---|---|---|---|
| References fixed (first v1.3 draft: every rung 2 v each reference + adjacent rungs) | 138 | 24 | 98.3 % | 90.0 % |
| References as rungs, 2 neighbours per side, 4 nearest, extra rounds | 58 | 24 | 95.0 % | 87.9 % |
| References as rungs, 3 neighbours per side, 4 nearest, no extra rounds | 84 | 16 | 94.5 % | 83.7 % |
| References as rungs, 3 neighbours per side, 3 nearest, extra rounds | 84 | 20 | 98.1 % | 90.9 % |
| **References as rungs, 3 neighbours per side, 4 nearest, extra rounds (2 rungs per model)** | **84 (96 with 18 rungs)** | **24** | **98.3 %** | **91.5 %** |
| 3 rungs per model, references fixed, 208 games | 208 | 24 | 99 % | 92 % |
| every program, every pair, 6,174 games | 6,174 | 24 | 99 % | 94 % |

- This table compares designs with 2 rungs per model, before the references became rungs; in the leave-one-out the ladder lacks one model, hence 84 founding games, 96 for the full ladder of 18 rungs. With 3 rungs per model: 120 in the leave-one-out, 138 in full.
- Three neighbours on each side and the newcomer's extra rounds decide the accuracy; a larger founding barely helps.
- The limit comes from the frozen programs: one model's programs differ with a standard deviation of 98–210 Elo.
- Rungs nearest the median and the two most recent finals differ by less than 1 percentage point.


### Evidence for official matchmaking and Continual (unchanged from v1.2)

- **Official matchmaking, measured back-test.** 12 head-to-head boards, 83 cases (each entrant in turn as the newcomer, revealing the real match the protocol requests): the stopping rule of at least 4 matches and width 1.15 uses 4.2 official matches on average, with the same rank as the full round robin in 83 % and within one rank in 95 %. With one match per pair, two round robins of equal strength give an entrant the same rank only 35 % of the time.
- **Larger boards (simulated).** With 8, 14 and 20 entrants the protocol uses 4.9, 8.4 and 10.7 official matches, 30–45 % fewer than a full round robin, with exact-rank accuracy within 5 percentage points.
- **Continual (simulated under v1.2, with 5-match series; not rerun for K = 7).** No calibration series: 14.2 matches per newcomer, same rank as the truth in 44 %, within one rank in 77 %, 95 % interval coverage 99 %.
