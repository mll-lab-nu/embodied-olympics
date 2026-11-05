"""kit: the shared physics toolbox of the sports (docs/ARCHITECTURE.md §6, sport rule 10).

Physics that several sports use lives here; a sport imports it from here, never from another sport. Like core/, sports/_kit/
changes in its own pull request, with a version bump and the golden replays of every sport that uses it passing
(tools/sportlib.py copies it into the simulator of such a sport). Where sports/_kit/ lives is open (#56 A4); this copy holds
only what the throws use.

  aero      the air loads of flying implements: disc, slender body, ball
  wind      the wind of a unit of play and the windsocks that show it
  grip      holding an implement in a hand and letting it go
  contact   contact events for the referees
  bodies    robots built from joints with limits (or electric motors), and their joint servo
  timeline  plans on the match's control-step timeline (k0, as tabletennis's traj): parts of a motion join exactly;
            Plan, one robot's rows and the straight line between them
  throwing  the throwing events (shot put, discus, hammer, javelin) as one configurable sport
"""
VERSION = "0.3.3"                    # 0.3.3: throwing power over the cap a foul, the arm's angle over the shoulder (opt-in)
                                     # 0.3.2: throwing implement free of the robot once let go (opt-in)
                                     # 0.3.1: throwing robot cameras may carry a mount; venue cameras opt-out
