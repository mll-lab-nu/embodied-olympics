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

|  | Badminton | Tennis | Table tennis |
|---|---|---|---|
| Rulebook | BWF Laws 9, 10, 14, 16 | ITF Rules 16-22, 5 b (tie-break serving order), 24 e, 24 i | ITTF 2.6, 2.9, 2.10, 2.13 (delay: chapter 3) |
| Position | the referee places both players on fixed points of their service courts (±0.3, −4.0), diagonally opposite; the base moving > 5 cm before the serve is complete is a fault (9.1.4) | at release the base is still (< 0.1 m/s), its centre behind the baseline (y ≤ −11.885) and between the centre-mark extension and the own singles sideline (Rule 16, judged by the base, D4); base displacement > 0.10 m between release and contact is a foot fault (Rule 18); a toss from a wrong position is refused (no fault) | the x-y rail base behind the end line (x −1.0 to 1.0 m, y −2.40 to −1.50 m), free to move during the serve (the rulebook does not restrict the server's position) |
| Toss region | z 0.5-1.8 m, ≤ 1.0 m horizontally from the base, on the own half | z 0.3-2.4 m, ≤ 1.3 m horizontally from the base | behind the end line (y ≤ −1.39), above the table surface (z 0.02-0.9 m), ≤ 0.9 m horizontally from the base; the ball rests at `pos` for 0.1 s before the toss (2.6.1) |
| Height H | 0-0.5 m (the rule only requires no spin, 9.1.5; the reference uses 0) | 0-1.0 m (D2; the reference's first and second serves use H = 0.8 m, tossed from 2.0 m, hit at 1.4 m) | 0.16-1.0 m (2.6.2: at least 16 cm; the upper bound is the toss device's); the reference uses 0.28 m |
| Contact constraints | must hit (9.1.8), the shuttle below 1.15 m at contact (9.1.6), travelling upwards (9.1), over the net, into the diagonal service court | hit before the ball lands (letting it drop without a swing allows a re-toss, Rule 19 Case 1), into the diagonal service box (lines are good); a net cord landing in the box is a let; after a first-serve fault the second serve, a double fault loses the point (Rules 19-20, 22); the receiver may not hit before the serve bounces (24 e) | hit while the ball falls (2.6.3); before contact the ball stays behind the end line, above the playing surface and touches nothing (2.6.2-2.6.4); it bounces first on the server's court, then directly on the receiver's (2.6.3); a net touch otherwise legal is a let (2.9.1.1); the third let by the same server since the last point is a service fault (D12, replacing the warnings and penalty points of chapter 3, 3.4.4.1, 3.5.2); the receiver touching the ball before it bounces loses the point (2.10.1.6); no artificial limit on speed, spin or placement |
| Window and deadline | 3 s after the receiver is ready (1 s after play resumes) | opens 1.0 s after the point starts, deadline 6 s; a second serve or a let opens at once, second serve 4 s (D6; Rule 21 only asks for a reasonable pace) | the window opens 0.8 s after the previous point ends (the receiver is ready); the toss must follow within 5 s of game time |
| Repeated delay | every delay is a service fault (the opponent scores and serves), no disqualification (the warnings and discretion of 16.6-16.7 replaced by a fixed rule: a deviation) | every delay is a fault (two = a double fault, the point is lost), no disqualification (D6) | the third delay fault loses the match (replacing the warnings and penalty points of chapter 3: a deviation) |
| Who serves | the rally winner serves the next point (10.3); after a let the same server serves again | tie-break order: the first server serves point 1, then each player serves 2 points in turn; the service half alternates every point, point 1 from the right (Rule 17). match: you serve first; duel: `match.first_server` (both orders are played) | the serve changes every 2 points, from 4:4 every point (2.13.3), lets do not count; match: you serve first; duel: both first-server orders are played |
| Fault reasons | `undue_delay`, `missed`, `too_high`, `not_upwards`, `net`, `out`, `moved`; receiver `receive_fault:moved` | `undue_delay`, `out_of_box`, `net`, `foot_fault`, `missed_toss`, `not_completed`; receiver `receive_fault:volley` | `undue_delay`, `dropped`, `in_front`, `position`, `toss_touched`, `not_projected`, `rising`, `double_hit`, `not_own_court`, `out`, `undecided`, `robot_net`, `repeated_let` |

The tennis column matches `sports/tennis/sport.toml` (D2, D4, D6, D7 and `[spec] serve`); the table tennis column
matches `sports/tabletennis/sport.toml`.

## 6. Execution scatter: one independent random stream per player

All three sports (and every sport with execution scatter; [ARCHITECTURE.md](../ARCHITECTURE.md), sport rule 11)
follow one rule:

- **Within a match the two players' execution scatter is independent**: each has its own seeded random stream. A
  common sequence ("the n-th action of both players uses the same random number") is not allowed: the player who acts
  later could read its own next deviation from the opponent's n-th action and compensate in advance (in a darts duel,
  every model tested did this, gaining about 16 points per dart). The same holds against a scripted opponent: the
  player's stream never overlaps any random draw of the scripted opponent.
- **Duels are played in pairs, same seed and first order swapped, and the second match swaps the two streams**: a
  stream follows the role (e.g. stream 1 = first player / first server, stream 2 = the other), so over a pair both
  sides meet exactly the same luck. The swap depends only on the seed and on which match of the pair it is
  (`first_player`); it is deterministic.
- Environmental conditions that are shared on purpose (wind, the same court) stay shared.
- The instruction says: "each player's execution scatter is independent of the opponent's within a match; the two
  matches of a duel pair swap the scatter sequences".

Badminton implements this with `bm.scatter_rng(seed, kind, stream, n)` (in a duel the first server has stream 1, the
other player stream 2); table tennis's duel separates the streams by role (the first receiver); tennis implements it
with `tn.scatter_rng(seed, kind, stream, n)` (in a duel the first server has stream 1, the other stream 2, swapped
over the pair; in a single-player match the player has stream 1, with keys starting at 1000, never overlapping the
scripted opponent's draws), stated in the act description and E11 of its `sport.toml`.
