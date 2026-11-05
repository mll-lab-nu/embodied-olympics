# Player serves in racket sports (tennis, badminton, table tennis)

The three sports share one serve interface as far as possible: the same toss action, the same status fields, the
same timing and the same way of recording faults. Each sport states in its `sport.toml` its legal toss region, height
range, contact constraints and penalties, with the rulebook articles and the deviations.

## 1. The toss action

```json
{"type": "toss", "pos": [x, y, z], "height": H}
```

- The ball (or shuttle) appears at `pos` (in the player's own frame), is thrown vertically upwards, rises H metres
  above `pos` and falls; H = 0 releases it from rest. No spin is added.
- `pos` must lie in the sport's legal toss region and H in its range; the sport validates both, and an illegal toss is
  refused (400, nothing happens). A player who is not the server, a serve window that is not open yet, or a point
  whose toss has already happened gets 409.
- A toss has the same effect delay as an action (the sport's act lead) and appears at the control step where it takes
  effect.
- The stroke is an ordinary `act` and may be sent before the toss (start the swing, then toss at the computed step).
- The robot holds the racket and has no free hand, so the toss is an abstraction (a "hand" or a toss device); each
  sport states it in its `[[deviations]]`.

## 2. Status fields (the same in all three sports)

| Field | Meaning |
|---|---|
| `you_serve` | you serve this point |
| `you_receive_serve` | you receive this point |
| `serve.phase` | `waiting` (the receiver is not ready), `open` (you may toss), `tossed` (tossed, waiting for the server's stroke), `done` (the serve is complete or faulted) |
| `serve.court` | this point's service court / box / half, in the sport's own words (badminton: `right` / `left`) |
| `serve.opens_in_s` | seconds until the serve window opens (server) |
| `serve.deadline_in_s` | seconds until the toss deadline (server) |
| `serve.tossed_at_step` | the control step at which the toss took effect |

A sport may add its own fields under `serve` (e.g. tennis's first / second serve).

## 3. Timing and penalties

- The serve window opens when the receiver is ready (after the sport's own delay).
- No toss by `deadline_in_s` is a service fault (undue delay).
- Penalty for delay: in badminton and tennis every delay is one service fault (badminton: the opponent scores and gets
  the serve; tennis: one fault), never accumulated and never a disqualification; other sports follow their rulebook
  and state the deviation in `sport.toml`.

## 4. Recording faults

A point that ends with a service fault has a `how` in the match record that starts with `serve_fault:<reason>`, e.g.
`serve_fault:undue_delay: A did not toss the shuttle within 3 s ...`. Reasons are lowercase English with underscores;
each sport lists its own in `sport.toml`. A receiver's violation before the serve is complete (e.g. moving early) is
`receive_fault:<reason>`.

## 5. Values per sport

Each sport states its values (rulebook articles, position, toss region, height H, contact constraints, window and
deadline, repeated delay, who serves, fault reasons) and its deviations in its own `sport.toml` (`[spec] serve` and
the deviations table): `sports/badminton_g1`, `sports/tennis_g1`, `sports/tabletennis_g1`.

## 6. Execution scatter: one independent random stream per player

All three sports (and every sport with execution scatter; [ARCHITECTURE.md](../ARCHITECTURE.md), sport rule 11)
follow one rule:

- **Within a match the two players' execution scatter is independent**: each has its own seeded random stream. A
  common sequence ("the n-th action of both players uses the same random number") is not allowed: the player who acts
  later could read its own next deviation from the opponent's n-th action and compensate in advance (in an earlier
  turn-based duel, every model tested did this). The same holds against a scripted opponent: the
  player's stream never overlaps any random draw of the scripted opponent.
- **Duels are played in pairs, same seed and first order swapped, and the second match swaps the two streams**: a
  stream follows the role (e.g. stream 1 = first player / first server, stream 2 = the other), so over a pair both
  sides meet exactly the same luck. The swap depends only on the seed and on which match of the pair it is
  (`first_player`); it is deterministic.
- Environmental conditions that are shared on purpose (wind, the same court) stay shared.
- The instruction says: "each player's execution scatter is independent of the opponent's within a match; the two
  matches of a duel pair swap the scatter sequences".

Each sport states how it implements this in its act description and in its `sport.toml`.
