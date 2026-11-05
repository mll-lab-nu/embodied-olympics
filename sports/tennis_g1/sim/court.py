"""tennis_g1: the venue (court, net, ball type, bounce rule), one switch. Data only; ball.py, g1world.py and referee.py
read it. Source: the ITF Rules of Tennis 2026 (sport.toml [rulebook]): Rule 1 (the full court), Appendix I (the balls'
mass, size and rebound), Appendix VIII (the 10-and-under courts and which ball goes with which court), the Rules of
Wheelchair Tennis (a) (the two-bounce rule).

    VENUE_ID = "red_g1"   DEFAULT since revision tennis_g1-2 (the owner, 2026-10-27, option A): 11.0 x 5.5 m (inside
                          Appendix VIII's red-court range), the net 0.80 m flat (centre and posts), the yellow ball
                          (Appendix I type 2): EXACTLY the court of the court ladder that a G1 controller of ours
                          passed (sport.toml G0, B9 record); the receiver placed 3.5 m from the net at the centre of
                          the serve's service court, 0.5 x the half width (1.375 m) from the centre line (since
                          tennis_g1-10, the maintainer 2026-11-05: from the centre line no G1 reaches a wide legal
                          serve; from the box's centre every legal serve is reachable, README.md)
               "red"      ITF Play and Stay red court (Appendix VIII, the smallest), the stage 3 (red) ball (Appendix
                          I d): the default of revision tennis_g1-1
               "orange"   ITF orange court (Appendix VIII), the stage 2 (orange) ball
               "athlete"  ATHLETE's training court (10 x 5.5 m, net 0.914 m, the yellow Type-2 ball with their court
                          restitution 0.745 and tangent retention 0.825)
               "full"     the ITF singles court (Rule 1), the yellow ball (parameters only)
               "full_2b"  the full court with the wheelchair two-bounce rule (parameters only)

Why a red-court size (deviation G0 in sport.toml): the G1 is 1.32 m tall (bodies/unitree_g1/body.toml), the WHO 2007
reference median height of a boy of 9 years 0 months (132.6 cm, WHO height-for-age 5-19 years, percentile table),
and the ITF's own Play and Stay courts exist for players of that size (Appendix VIII). Within that range the size is
set by what a controller of the real body has shown it can play (the court ladder: 11.0 x 5.5 m passes, 12.8 x 6.1 m
fails on the current controller's fixed ready spot); the court grows when a controller passes the gate on a larger one.

Every venue sets the court (half-length, half-width, service line), the net (centre, posts), the ball and the ready
spots of every point (G3). Changing VENUE_ID changes the game: bump sport.toml [sport] revision and plugin.REVISION,
re-record the goldens.

World frame (metres): court surface z = 0, long axis y, the net in the plane y = 0; side A's half y < 0, B's y > 0;
each side sees the court in its own frame (B's is the world turned by 180 degrees about z), its half y < 0.
"""
from __future__ import annotations

# ITF = ITF Rules of Tennis 2026, https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf
FULL = dict(court_x=8.23 / 2,         # ITF Rule 1: 27 ft (8.23 m) wide for singles
            court_y=23.77 / 2,        # ITF Rule 1: 78 ft (23.77 m) long
            service_y=6.40,           # ITF Rule 1: the service lines 21 ft (6.40 m) from the net
            net_centre=0.914,         # ITF Rule 1: 3 ft (0.914 m) at the centre (the strap)
            net_post=1.07,            # ITF Rule 1: 3.5 ft (1.07 m) at the singles sticks
            post_out=0.914,           # ITF Rule 1: the singles sticks' centres 3 ft (0.914 m) outside the singles court
            stick_r=0.0375,           # ITF Rule 1: singles sticks at most 3 in (7.5 cm) in diameter
            runback=6.40, runside=3.66,   # ITF Appendix (court surfaces), the guide for international competitions
            serve_spot=(0.45, 0.40), receive_spot=(0.75, 0.80))   # G3 placement (x from the centre mark, metres
                                      # behind the baseline): our choice

VENUES = {
    "red_g1": dict(
        name="11.0 x 5.5 m (inside the ITF red court's range, Appendix VIII), net 0.80 m flat, yellow ball (Appendix "
             "I type 2), one bounce",
        # EXACTLY the court of the court ladder a G1 controller of ours passed (eo/train/harness/sweep.sh court
        # "11.0x5.5_n080 5.5 2.75 0.80"; g1game_drive.py set_venue; results eval/sweep/*_11.0x5.5_n080*): every number
        # below is the ladder's, so that the world equals what passed (sport.toml G0, tests/b9_record.json)
        court_x=5.5 / 2,              # Appendix VIII: red court 14-20 ft (4.27-6.10 m) wide: 5.5 m is inside
        court_y=11.0 / 2,             # Appendix VIII: red court 36-42 ft (10.97-12.80 m) long: 11.0 m is inside
        service_y=2.9617,             # ESTIMATE: Appendix VIII sets no service line; the full court's ratio
                                      # (6.40 of 11.885 m) x 5.5 m = 2.96172, rounded to 0.1 mm as the ladder ran it
        net_centre=0.800,             # Appendix VIII: red court net 31.5-33.0 in (0.800-0.838 m) at the centre
        net_post=0.800,               # NOT RAISED at the posts (the ladder's flat net; Appendix VIII gives only the
                                      # centre; Rule 1's full-court net is 0.156 m higher at the posts): deviation G0
        post_out=0.914,               # ESTIMATE: Rule 1's 3 ft outside the singles court
        stick_r=0.0375, runback=3.0, runside=1.5,     # run-back / side: ESTIMATE (no ITF guide for red courts)
        serve_spot=(0.45, 0.40),      # G3: the server's pelvis 0.40 m behind its baseline, 0.45 m from the centre mark
        receive_spot=(0.5 * 5.5 / 2, -2.0),   # G3 (tennis_g1-10, the maintainer 2026-11-05): the receiver 2.0 m
                                      # inside its baseline = 3.5 m from the net, 0.5 x the half width (1.375 m) from
                                      # the centre line towards the serve's service court (referee.spot mirrors it by
                                      # the half), i.e. at the centre of the service court the serve must land in;
                                      # tennis_g1-1..9: on the centre line (the ladder's placement), where the wide
                                      # legal serves were out of any G1's reach (README.md, tennis_g1-10)
        bounces=1,                    # ITF Rule 24 b
        ball="yellow"),               # Appendix I type 2 (deviation G0)
    "red": dict(
        name="ITF Play and Stay red court (Appendix VIII, the smallest), stage 3 red ball (Appendix I d), one bounce",
        court_x=4.27 / 2,             # Appendix VIII: red court 14-20 ft (4.27-6.10 m) wide: the narrowest
        court_y=10.97 / 2,            # Appendix VIII: red court 36-42 ft (10.97-12.80 m) long: the shortest
        service_y=6.40 * (10.97 / 2) / (23.77 / 2),   # ESTIMATE: Appendix VIII sets no service line; the full
                                      # court's ratio (6.40 of 11.885 m) gives 2.95 m from the net
        net_centre=0.800,             # Appendix VIII: red court net 31.5-33.0 in (0.800-0.838 m) at the centre
        net_post=0.838,               # ESTIMATE: the top of the Appendix VIII range at the posts (a mini net sags
                                      # little; the full court's sag is 0.156 m)
        post_out=0.914,               # ESTIMATE: Rule 1's 3 ft outside the singles court
        stick_r=0.0375, runback=3.0, runside=1.5,     # run-back / side: ESTIMATE (no ITF guide for red courts)
        serve_spot=(0.45, 0.40), receive_spot=(0.75, 0.80),   # G3 placement (x from the centre mark, metres behind
                                      # the baseline; negative = inside the court): our choice
        bounces=1,                    # ITF Rule 24 b
        ball="red"),
    "orange": dict(
        name="ITF orange court (Appendix VIII, the widest), stage 2 orange ball (Appendix I d), one bounce",
        court_x=8.23 / 2,             # Appendix VIII: orange court 20-27 ft (6.10-8.23 m) wide
        court_y=18.0 / 2,             # Appendix VIII: orange court 58-60 ft (17.68-18.29 m) long (the middle)
        service_y=6.40 * 9.0 / (23.77 / 2),           # ESTIMATE: the full court's ratio (4.85 m)
        net_centre=0.800,             # Appendix VIII: orange court net 31.5-36.0 in (0.800-0.914 m) at the centre
        net_post=0.800 + 0.156,       # ESTIMATE: the full court's sag (1.07 - 0.914 m)
        post_out=0.914, stick_r=0.0375, runback=4.0, runside=2.5,   # run-back / side: ESTIMATE
        serve_spot=(0.45, 0.40), receive_spot=(0.75, 0.80),
        bounces=1,
        ball="orange"),
    "athlete": dict(
        name="ATHLETE's training court (a candidate: the owner's study sets the size), yellow Type-2 ball, one bounce",
        court_x=5.5 / 2,              # ATHLETE (arXiv 2610.13572; env.yaml tennis_court half width 2.5 m around a
        court_y=10.0 / 2,             # 10 x 5.5 m court, play_student_onnx.py:178-190; eo/wbc/WORKLOG.md)
        service_y=6.40 * 5.0 / (23.77 / 2),           # ESTIMATE: ATHLETE has no serve; the full court's ratio
        net_centre=0.914,             # ATHLETE: the net 0.914 m high (the ITF centre height), flat
        net_post=0.914,
        post_out=0.5,                 # ESTIMATE
        stick_r=0.0375, runback=3.0, runside=1.5,     # ESTIMATE (a 10.5 x 5.5 m mocap area in ATHLETE's tests)
        serve_spot=(0.45, 0.40),
        receive_spot=(0.0, -1.5),     # ATHLETE's start spot: 1.5 m inside the baseline, 3.5 m from the net
        bounces=1,
        ball="yellow_athlete"),
    "full": dict(name="ITF singles court (Rule 1), yellow ball (Appendix I, type 2), one bounce", **FULL,
                 bounces=1, ball="yellow"),
    "full_2b": dict(name="ITF singles court, yellow ball, the wheelchair two-bounce rule (Rules of Wheelchair Tennis a)",
                    **FULL, bounces=2,  # wheelchair (a): two bounces, the second in or out of the court
                    ball="yellow"),
}

# The balls (ITF Appendix I). rebound: from a 254 cm drop on a rigid floor (Appendix I); e_court is the court
# bounce's restitution that reproduces the middle of that range IN THIS SIMULATOR (the drop integrated with the ball's
# own drag: ball.drop_rebound; tests/test_tennis_g1.py checks it).
BALLS = {
    "red": dict(mass=0.0425,          # Appendix I d, stage 3 (red) standard: 36.0-49.0 g (the middle)
                radius=0.0375,        # Appendix I d, stage 3 (red) standard: 7.00-8.00 cm (the middle, 7.5 cm)
                rebound=(0.90, 1.05),  # Appendix I d, stage 3 (red) standard: rebound 90-105 cm
                c_d=0.55,             # ESTIMATE 0.50-0.65: the felt ball's C_D (Goodwill, Chin & Haake 2004, as the
                                      # yellow ball); the red ball's own is not published
                e_strings=0.72,       # ESTIMATE 0.65-0.80: the yellow ball's 0.83 x (0.659 / 0.76), its
                                      # court restitution's share (a softer, low-pressure ball; not measured)
                e_court=0.659,        # -> rebound 0.975 m from 2.54 m with this ball's drag (ball.drop_rebound; 0.632-0.685 for 90-105 cm)
                mu_court=0.6,         # ESTIMATE 0.5-0.8 (the Franka sport's sim/tn.py)
                rgb=(0.86, 0.12, 0.10)),
    "orange": dict(mass=0.0415,       # Appendix I d, stage 2 (orange): 36.0-46.9 g (the middle)
                   radius=0.0322,     # Appendix I d, stage 2 (orange): 6.00-6.86 cm (the middle)
                   rebound=(1.05, 1.20),   # Appendix I d, stage 2: rebound 105-120 cm
                   c_d=0.55,          # ESTIMATE 0.50-0.65 (as the red ball)
                   e_strings=0.76,    # ESTIMATE 0.70-0.82: 0.83 x (0.698 / 0.76)
                   e_court=0.698,     # -> rebound 1.125 m with this ball's drag (ball.drop_rebound; 0.674-0.722)
                   mu_court=0.6,
                   rgb=(0.98, 0.55, 0.12)),
    "yellow": dict(mass=0.0577,       # Appendix I, type 2: 56.0-59.4 g
                   radius=0.0335,     # Appendix I, type 2: 6.54-6.86 cm
                   rebound=(1.35, 1.47),   # Appendix I: rebound 135-147 cm
                   c_d=0.55,          # Goodwill, Chin & Haake 2004 (the Franka sport's sim/tn.py)
                   e_strings=0.83,    # ball.py E_STRINGS (Cross / Brody's e_A 0.40 for a free racket)
                   e_court=0.76,      # the tennis family's (sim/tn.py: the ITF rebound test)
                   mu_court=0.6,
                   rgb=(0.85, 0.95, 0.20)),
    "yellow_athlete": dict(mass=0.0577,   # ATHLETE (tennis_physics.py): the yellow Type-2 ball 57.7 g, r 33.5 mm
                           radius=0.0335,
                           rebound=(1.35, 1.47),   # ITF Appendix I (the type-2 ball)
                           c_d=0.55,      # ATHLETE: Cd 0.55 (their Stokes term not modelled here)
                           e_strings=0.83,
                           e_court=0.745,  # ATHLETE: court restitution 0.745
                           mu_court=0.6,   # (not used: tangent_retention replaces the friction law)
                           tangent_retention=0.825,   # ATHLETE: the tangential speed kept by a bounce (their
                                          # post-impact velocity rule; spin unchanged)
                           rgb=(0.85, 0.95, 0.20)),
}

VENUE_ID = "red_g1"                   # the switch (module docstring); changing it changes the game (revision, goldens)
V = VENUES[VENUE_ID]
BALL = BALLS[V["ball"]]

COURT_X = float(V["court_x"])         # the singles sidelines |x| <= COURT_X (lines are in)
COURT_Y = float(V["court_y"])         # the baselines |y| <= COURT_Y
SERVICE_Y = float(V["service_y"])     # the service lines |y| = SERVICE_Y
NET_H = float(V["net_centre"])        # the net's top at x = 0
NET_POST_H = float(V["net_post"])     # ... at the posts / singles sticks
NET_POST = COURT_X + float(V["post_out"])   # the posts' centres |x| = NET_POST (the net spans |x| <= NET_POST)
STICK_R = float(V["stick_r"])
RUNBACK, RUNSIDE = float(V["runback"]), float(V["runside"])
SERVE_SPOT_X, SERVE_SPOT_BACK = (float(x) for x in V["serve_spot"])        # G3 (referee.spot)
RECEIVE_SPOT_X, RECEIVE_SPOT_BACK = (float(x) for x in V["receive_spot"])
BOUNCES = int(V["bounces"])           # bounces allowed before the return (1: Rule 24 b; 2: wheelchair a)


def net_top(x: float) -> float:
    """The net cord's height at x: NET_H at the centre (the strap), NET_POST_H at the posts, the cord between them
    taken as straight (a tensioned cable; ESTIMATE: a real cord sags a few mm more)."""
    ax = min(abs(float(x)), NET_POST)
    return NET_H + (NET_POST_H - NET_H) * ax / NET_POST


def describe() -> dict:
    """The venue for /spec (JSON-able)."""
    return {"id": VENUE_ID, "name": V["name"], "singles_half_width": round(COURT_X, 4), "half_length": round(COURT_Y, 4),
            "service_line": round(SERVICE_Y, 4), "net_height_centre": NET_H, "net_height_posts": NET_POST_H,
            "posts_x": round(NET_POST, 4), "bounces_allowed": BOUNCES, "ball": V["ball"],
            "ball_radius": BALL["radius"], "ball_mass": BALL["mass"],
            "spots": {"server": [SERVE_SPOT_X, -(COURT_Y + SERVE_SPOT_BACK)],
                      "receiver": [RECEIVE_SPOT_X, -(COURT_Y + RECEIVE_SPOT_BACK)]}}


# The racket (rule G1): rigidly on the right wrist mount (bodies/hands). The owner's decision of 2026-10-21 16:20: the
# ATHLETE G1 tennis robot's connector-mounted racket (arXiv 2610.13572; its whole 0.30 kg at the head centre: heavier
# to swing than a real racket, conservative). The junior 23 in racket (the ITF's racket for the red court) and the
# adult one are switches. Changing HAND changes the game: bump the revision.
HAND = "tennis_racket_athlete"
RACKETS = {"tennis_racket_athlete": dict(name="ATHLETE's connector-mounted racket, 0.30 kg at the head centre",
                                         centre=0.404, mass=0.30, strung=(0.12, 0.17), frame=(0.12, 0.17),
                                         head=("head",)),
           "tennis_racket_junior": dict(name="junior 23 in, 98 sq in, 0.230 kg", centre=0.406, mass=0.230,
                                        strung=(0.1235, 0.163), frame=(0.138, 0.178), head=("frame", "strings")),
           "tennis_racket": dict(name="adult 27 in, 100 sq in, 0.318 kg", centre=0.506, mass=0.318,
                                 strung=(0.125, 0.165), frame=(0.14, 0.18), head=("frame", "strings"))}
RACKET = RACKETS[HAND]
