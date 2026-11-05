"""Growth re-test of the Persistent Championship (GROWTH, Chi 11-04): how a model's program grows over its line.

Every checkpoint of a line (plan B: match 1 at kick-off, full time of matches 1, 3, 5 and the last; solo: kick-off
and every round) is taken from the platform's snapshots, frozen, its model gateway cut (0 model calls), and re-tested
in the fixed re-test task against the sport's three opponent tiers (middle / strong / strongest = the practice player
in a platform seat as a retest-only level) on fixed seeds, paired across checkpoints; solo sports against the
reference program on fixed units. A team format (several seats per side, one program each; Chi 11-05) is
re-tested after its matches with the duel re-test as template (retest.toml [retest.team]): each side's seats' frozen
full-time programs form one team against the other side's, on the duel's seeds, score, seat size and metrics.
Outputs: the score share (duel) or the ratio to the reference (solo) per checkpoint with a seed-bootstrap 95 %
interval and paired differences (the growth curve), and the capability tree: 8 nodes in 4 layers x 2, each tagged
with the card capabilities it evidences (the climb chart).

  config.py   sports/<sport>/retest.toml (eo-retest/1; sports/_retest_templates/ for sports not on main) + its check + card JSON
  plan.py     LINES (eo growth lines) x config -> jobs (JSONL); a team format: side lines, one job per match x seed
  runjob.py   one job in a code tree (the line's), apptainer backend, CPU seat, gateway cut; a standalone script
  queue.py    jobs on the sites of a SITES file (slurm / local schedulers), resumable
  record.py   a re-test Run's final.json + events, the sport's retest_metrics.py features
  score.py    share / ratio, bootstrap intervals, paired differences (pure python)
  collect.py  results -> RES (eo-growth/1); captree.py the nodes and depth; figures.py the two charts
  cli.py      eo growth check | lines | plan | run | status | collect | figs | cards
Nothing here enters a match, a verdict or a sport's simulator (retest.toml / retest_metrics.py are in NOT_IN_SIM).
"""
