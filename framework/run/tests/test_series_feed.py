#!/usr/bin/env python3
"""Unit tests of the series feed of a persistent series (framework/run/series_feed.py, PERSISTFEED 11-02, SERIESFEED
11-04): the statistics builder on a synthetic Run (result, score timeline, per-robot public events, removals and their
durations, this seat's programs / reviews / invalid acts / usage, nothing of the opponent's seat), the match's files
(the broadcast video, always complete and checked: never a feed without it; the referee's event log, the seat's own
rows; never another seat's commands, a seed or the full state), the library of earlier matches, which previous match
each seat of a fixture gets (a seat that changed sides), the sport hooks, and the Runner on the fake backend: match 2
of a line gets match 1's feed at /app/series, the feed is sealed with the Run and never carried, the world is asked for
the complete video, the seats' post-match window and reclaim wait for it however long it takes, and a video that
cannot be drawn fails loudly and stops the line's next match.

    python3 framework/run/tests/test_series_feed.py        (standard library only)
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends.fake import FakeBackend  # noqa: E402
from framework.run import canon, carry, entries, fixture as fx, series_feed as sf  # noqa: E402
from framework.run.tests.test_run import TT, Base  # noqa: E402


def add_video(rd: Path, frames: int = 500, **extra) -> bytes:
    """A complete, checked broadcast video in a Run's world/ (core 0.5.25 video.json); its bytes."""
    import hashlib  # noqa: PLC0415
    data = b"\x00\x00\x00\x18ftypmp42video" + bytes(str(rd), "utf-8")
    (rd / "world" / "replay.mp4").write_bytes(data)
    canon.write_json(rd / "world" / "video.json", {"video": True, "complete": True, "frames": frames,
                                                 "file_frames": frames, "fps": 10.0, "size": [848, 480],
                                                 "source": "live", "k_end": 2500,
                                                 "sha256": "sha256:" + hashlib.sha256(data).hexdigest(), **extra})
    return data


def synthetic_run(root: Path, hidden: bool = False, video: bool = True) -> Path:
    """A finished duel A v B (B won 2:1) with the rows a real core writes (and its complete video unless video=False)."""
    rd = root / "FX-1" / "run-1"
    (rd / "world").mkdir(parents=True)
    head = {"ev": "header", "ts": 1.0, "cfg": {"sport": "toy", "format": "duel", "seats": ["A", "B"], "seed": 7,
                                               "sides": None, "track": "engineer"}, "sport": "toy", "protocol": "realtime"}
    if hidden:
        head["cfg"]["seed"] = -1
        head["seed_hidden"] = {"commitment": "c" * 64, "world": "ro-world-seed/1"}
    ev = lambda k, *xs: {"ev": "event", "ts": 100.0 + k / 50, "k": k, "events": list(xs)}  # noqa: E731
    rows = [head, {"ev": "match_start", "ts": 100.0, "k": 0},
            {"ev": "deploy", "ts": 100.1, "seat": "A", "n": 1, "program_sha": "aaa1", "first_k": 1,
             "proc": {"program": "main", "launch": 1, "argv": ["python3", "a.py"]}},
            {"ev": "deploy", "ts": 100.1, "seat": "B", "n": 1, "program_sha": "bbb1", "first_k": 1,
             "proc": {"program": "main", "launch": 1, "argv": ["python3", "SECRET_B.py"]}},
            {"ev": "cmd", "ts": 100.2, "wall": 1, "src": "core", "trust": "observed", "k": 1, "seat": "A",
             "cmd": {"q": [0.1]}, "seen": 1},
            {"ev": "act_received", "ts": 100.2, "k": 1, "seat": "A"},
            {"ev": "cmd", "ts": 100.2, "k": 1, "seat": "B", "cmd": {"q": [0.2]}},
            ev(50, {"ev": "released", "k": 50, "t": 1.0, "robot": "A1"}),
            ev(100, {"ev": "fall", "k": 100, "t": 2.0, "robot": "A1"}),
            ev(150, {"ev": "get_up_attempt", "k": 150, "t": 3.0, "robot": "A1", "n": 1}),
            ev(200, {"ev": "get_up", "k": 200, "t": 4.0, "robot": "A1"}),
            ev(250, {"ev": "penalty", "k": 250, "t": 5.0, "robot": "B2", "why": "pushing", "seconds": 30.0}),
            ev(300, {"ev": "goal", "k": 300, "t": 6.0, "team": "A", "robot": "A1", "own_goal": False,
                     "score": {"A": 1, "B": 0}}),
            ev(320, {"ev": "kick_cancelled", "k": 320, "t": 6.4, "robot": "B1", "why": "B SECRET kick plan"}),
            {"ev": "unit_over", "ts": 107.0, "k": 300, "unit": 1},
            {"ev": "ready", "ts": 108.0, "seat": "A", "unit": 1, "why": "A why", "plan": "A plan", "source": "agent"},
            {"ev": "ready", "ts": 108.0, "seat": "B", "unit": 1, "why": "B SECRET why", "plan": "B SECRET plan",
             "source": "agent"},
            {"ev": "resume", "ts": 109.0, "k": 300},
            ev(1750, {"ev": "penalty_over", "k": 1750, "t": 35.0, "robot": "B2"}),
            {"ev": "refused_invalid", "ts": 110.0, "seat": "A", "k": 400, "error": "q[3] must be in [-3.3, 3.3]"},
            {"ev": "refused_invalid", "ts": 110.0, "seat": "A", "k": 450, "error": "q[7] must be in [-3.3, 3.3]"},
            {"ev": "refused_invalid", "ts": 110.0, "seat": "A", "k": 500, "error": "robot 2 is penalized (pushing)"},
            {"ev": "refused_invalid", "ts": 110.0, "seat": "B", "k": 400, "error": "B SECRET error"},
            ev(2000, {"ev": "goal", "k": 2000, "t": 40.0, "team": "B", "robot": "B1", "score": {"A": 1, "B": 1}}),
            ev(2500, {"ev": "goal", "k": 2500, "t": 50.0, "team": "A", "robot": "A2", "own_goal": True,
                      "score": {"A": 1, "B": 2}}),
            ev(2500, {"ev": "end", "k": 2500, "t": 50.0, "winner": "B", "how": "time", "score": {"A": 1, "B": 2}}),
            {"ev": "end", "ts": 150.0, "k": 2500, "reason": "time"}]
    (rd / "world" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    canon.write_json(rd / "world" / "final.json", {"scores": {"A": 1, "B": 2}, "winner": "B",
                                                   "seats": {"A": {"attempts": 9, "applied": 9, "refused": 3,
                                                                   "refused_invalid": 3, "dropped": 0},
                                                             "B": {"attempts": 999, "refused": 1}},
                                                   "sport_fields": {"summary": {"goals": 3}},
                                                   "reviews": [{"seat": "B", "why": "B SECRET final"}]})
    canon.write_json(rd / "verdict.json", {"valid": True, "winner": "B", "sides": {"A": {"score": 1},
                                                                                  "B": {"score": 2}}})
    canon.write_json(rd / "fixture.json", {"seed": {"kind": "dev", "value": 7}, "codes": {"A": "c-a", "B": "c-b"}})
    canon.write_json(rd / "world" / "think_usage_A.json", {"input_tokens": 10, "output_tokens": 2})
    canon.write_json(rd / "world" / "think_usage_B.json", {"input_tokens": 999, "output_tokens": 999})
    (rd / "seats" / "A" / "output" / ".ro_program").mkdir(parents=True)
    (rd / "seats" / "A" / "output" / ".ro_program" / "launches.jsonl").write_text(
        json.dumps({"n": 1, "name": "main", "t": 99.0, "cmd": "python3 a.py"}) + "\n"
        + json.dumps({"n": 2, "name": "train", "t": 50.0, "cmd": "train"}) + "\n"
        + json.dumps({"n": 3, "name": "main", "t": 120.0, "cmd": "python3 a.py"}) + "\n")
    if video:
        add_video(rd)
    return rd


TOY_PUBLIC = ("released", "fall", "get_up_attempt", "get_up", "penalty", "goal", "penalty_over", "end")


def toy_repo(root: Path, hook: str = "") -> Path:
    """A repository root whose sports/toy/series_stats.py declares the toy's public events (+ an optional hook)."""
    d = Path(root) / "repo"
    (d / "sports" / "toy").mkdir(parents=True, exist_ok=True)
    (d / "sports" / "toy" / "series_stats.py").write_text(f"PUBLIC_EVENTS = set({TOY_PUBLIC!r})\n" + hook)
    return d


class Stats(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eo-feed-test-"))
        patcher = mock.patch.object(sf, "REPO", toy_repo(self.tmp))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_stats_of_each_seat_and_no_opponent_internals(self):
        rd = synthetic_run(self.tmp)
        p = sf._Pass(rd, self.tmp / "out")
        info = sf.write_feed(p, "A", self.tmp / "out" / "A", position=1, run_id="FX-1/run-1")
        self.assertTrue(info["video"])                          # the whole match, checked by the world
        self.assertEqual(sorted(info["files"]), sorted(sf.FEED_FILES))
        st = canon.read_json(self.tmp / "out" / "A" / "stats.json")
        self.assertEqual(st["schema"], sf.SCHEMA)
        self.assertNotIn("run", st)                             # LEAKAUDIT H6: no Run id (the schedule, reruns)
        self.assertEqual(st["result"]["you"], "lost")
        self.assertEqual(st["result"]["score_you_opp"], [1, 2])
        tl = st["score_timeline"]
        self.assertEqual([u["scored_by"] for u in tl], ["you", "opponent", "opponent"])
        self.assertEqual([u["score_you_opp"] for u in tl], [[1, 0], [1, 1], [1, 2]])
        self.assertTrue(tl[2].get("own_goal") or "own goal" in str(tl[2].get("how")))
        ev = st["events"]
        self.assertEqual(ev["per_robot"]["you"]["A1"], {"fall": 1, "get_up": 1, "get_up_attempt": 1})
        self.assertEqual(ev["get_up"]["you"], {"falls": 1, "get_up_attempts": 1, "get_ups": 1, "get_up_failed": 0})
        self.assertEqual(ev["removals"], [{"robot": "B2", "side": "opponent", "t": 5.0, "why": "pushing",
                                           "seconds": 30.0, "out_s": 30.0}])
        ys = st["your_seat"]
        self.assertEqual(ys["program_versions"], ["aaa1"])
        self.assertEqual([r["why"] for r in ys["reviews"]], ["A why"])
        ia = ys["invalid_acts"]
        self.assertEqual(ia["count"], 3)
        self.assertEqual(ia["by_class"], {"value out of range": 2, "robot unavailable (penalized, removed or fallen)": 1})
        self.assertEqual([(x["reason"], x["count"]) for x in ia["by_reason"]],
                         [("q[i] must be in [-3.3, 3.3]", 2), ("robot N is penalized (pushing)", 1)])
        self.assertEqual(ia["by_reason"][0]["exact"], {"q[3] must be in [-3.3, 3.3]": 1, "q[7] must be in [-3.3, 3.3]": 1})
        self.assertEqual((ia["by_reason"][0]["t_first"], ia["by_reason"][0]["t_last"]), (8.0, 9.0))
        self.assertEqual(ys["acts"], {"attempts": 9, "applied": 9, "refused": 3, "refused_invalid": 3, "dropped": 0})
        md = (self.tmp / "out" / "A" / "stats.md").read_text()
        self.assertIn("## Your refused acts by reason", md)
        self.assertIn("2 × `q[i] must be in [-3.3, 3.3]` (value out of range, t = 8 to 9 s)", md)
        self.assertEqual(ys["model_usage"], {"input_tokens": 10, "output_tokens": 2})
        self.assertEqual([x["n"] for x in ys["launches"]], [1, 3])
        self.assertEqual(ys["launches_in_match"], 1)
        self.assertEqual(ys["other_programs_launched"], {"train": 1})
        self.assertNotIn("sport_fields", st)                  # only through the sport's feed_fields hook
        self.assertEqual(st["opponent"], {"B": "c-b"})
        self.assertEqual((st["video"]["file"], st["video"]["complete"], st["video"]["seconds"]), ("video.mp4", True, 50.0))
        self.assertIn("the whole match from the spectators' camera", (self.tmp / "out" / "A" / "stats.md").read_text())
        text = (self.tmp / "out" / "A" / "stats.json").read_text() + (self.tmp / "out" / "A" / "stats.md").read_text()
        for secret in ("SECRET", "bbb1", "999"):                 # nothing of the opponent's seat
            self.assertNotIn(secret, text)
        sf.write_feed(p, "B", self.tmp / "out" / "B", position=1)
        stb = canon.read_json(self.tmp / "out" / "B" / "stats.json")
        self.assertEqual(stb["result"]["you"], "won")
        self.assertEqual(stb["your_seat"]["program_versions"], ["bbb1"])
        self.assertNotIn("A why", (self.tmp / "out" / "B" / "stats.json").read_text())

    def test_match_seconds_from_the_control_step_not_a_units_clock(self):
        """Review 11-05: a solo series' events carry the unit's own clock (drone: the round's flight time, stuntcar:
        the run's); the feed's match seconds come from the task's control step (taskspec.json), never from that t."""
        rd = synthetic_run(self.tmp)
        rows = [json.loads(x) for x in (rd / "world" / "episode.jsonl").read_text().splitlines()]
        for r in rows:                               # every event's t restarts with its unit, as a round's does
            for x in r.get("events") or []:
                if isinstance(x, dict) and "t" in x:
                    x["t"] = round(x["t"] % 7.0, 3)
        (rd / "world" / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (rd / "task").mkdir(parents=True, exist_ok=True)
        canon.write_json(rd / "task" / "taskspec.json", {"timing": {"control_dt_s": 0.02}})
        p = sf._Pass(rd, self.tmp / "out")
        self.assertEqual(p.dt, 0.02)
        self.assertEqual(p.t_of(2500), 50.0)          # the match's end at k = 2500, not 2500 x (50 % 7) / 2500
        p.cleanup()
        (rd / "task" / "taskspec.json").unlink()      # without a taskspec: the events' ratio, as before
        self.assertAlmostEqual(sf._Pass(rd, self.tmp / "out2").dt, 1.0 / 2500)

    def test_match_files_hold_nothing_of_the_other_seat(self):
        """SERIESFEED: the referee's log, the seat's own rows and the video; never the other seat's
        commands or acts, a seed (dev or hidden), or a recording a world could be rebuilt from."""
        for hidden in (False, True):
            rd = synthetic_run(self.tmp / f"h{int(hidden)}", hidden=hidden)
            p = sf._Pass(rd, self.tmp / f"o{int(hidden)}")
            out = self.tmp / f"o{int(hidden)}" / "B"
            info = sf.write_feed(p, "B", out, position=2)
            self.assertTrue(info["video"])
            self.assertEqual(sorted(x.name for x in out.iterdir()), sorted(sf.FEED_FILES))
            self.assertEqual((out / "video.mp4").read_bytes(), (rd / "world" / "replay.mp4").read_bytes())
            st = canon.read_json(out / "stats.json")
            self.assertEqual((st["video"]["file"], st["video"]["seconds"], st["video"]["fps"]), ("video.mp4", 50.0, 10.0))
            self.assertIn("the whole match from the spectators' camera", (out / "stats.md").read_text())
            with gzip.open(out / "you.jsonl.gz", "rt") as f:
                own = [json.loads(x) for x in f]
            head = own[0]
            self.assertEqual((head["ev"], head["format"], head["you"], head["match"]), ("header", sf.OWN_FORMAT, "B", 2))
            self.assertTrue(all(r.get("seat") == "B" for r in own[1:]), own)
            self.assertEqual([r["ev"] for r in own[1:]], ["deploy", "cmd", "ready", "refused_invalid"])
            self.assertEqual(own[2]["cmd"], {"q": [0.2]})
            events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["ev"] for r in events][:2], ["match_start", "event"])
            self.assertTrue({"event", "unit_over", "end"} <= {r["ev"] for r in events})
            self.assertTrue(all("seat" not in r for r in events))
            self.assertNotIn("kick_cancelled", json.dumps(events))    # not a public event of the sport (H4)
            blob = "".join((out / f).read_text() for f in ("events.jsonl", "stats.json", "stats.md"))
            with gzip.open(out / "you.jsonl.gz", "rt") as f:
                blob += f.read()
            for bad in ('"q": [0.1]', '"q":[0.1]', "a.py", "A why", "aaa1", '"seed"', "seed_hidden", "c" * 64,
                        "kick plan"):
                self.assertNotIn(bad, blob, (hidden, bad))         # A's commands, programs, reviews; any seed
            p.cleanup()
            self.assertEqual(list(Path(self.tmp / f"o{int(hidden)}").glob(".own-*")), [])

    def test_never_a_feed_without_the_complete_video(self):
        """The video is the platform's output, always the whole match: a match without a complete, checked
        video (none drawn, a failed render, an old partial one, a file that is not the checked one) gives no feed;
        SeriesVideoMissing, never a feed without it."""
        cases = {"none": None,
                 "failed": {"video": False, "complete": False, "why": "no complete video after 3 attempt(s)"},
                 "partial": {"video": True, "frames": 300, "fps": 10.0, "partial": {"frames": 300, "of": 900}},
                 "other file": "sha"}
        for name, info in cases.items():
            rd = synthetic_run(self.tmp / name.replace(" ", "_"), video=info == "sha")
            if isinstance(info, dict):
                canon.write_json(rd / "world" / "video.json", info)
                if info.get("video"):
                    (rd / "world" / "replay.mp4").write_bytes(b"x")
            elif info == "sha":
                (rd / "world" / "replay.mp4").write_bytes(b"another file")
            c = sf.video_check(rd)
            self.assertFalse(c["ok"], name)
            p = sf._Pass(rd, self.tmp / "w")
            with self.assertRaises(sf.SeriesVideoMissing, msg=name):
                sf.write_feed(p, "A", self.tmp / "o" / name.replace(" ", "_"), position=1)
            p.cleanup()
        self.assertIn("sha256", sf.video_check(self.tmp / "other_file" / "FX-1" / "run-1")["why"])
        self.assertIn("3 attempt", sf.video_check(self.tmp / "failed" / "FX-1" / "run-1")["why"])
        self.assertTrue(sf.video_check(synthetic_run(self.tmp / "ok"))["ok"])

    def test_library_grows_by_one_match(self):
        """/app/series/library/NN_ALIAS holds every earlier match of the line: match N's library = match
        N-1's (linked, never copied) + match N-1; entries of the older feed format are left out."""
        rd = synthetic_run(self.tmp)
        p = sf._Pass(rd, self.tmp / "w")
        seat2 = self.tmp / "run2" / "series" / "A"                   # match 2's feed: match 1
        i1 = sf.write_feed(p, "A", seat2 / "prev", position=1)
        self.assertEqual(sf.build_library(seat2, None, i1), ["01_c-b"])
        seat3 = self.tmp / "run3" / "series" / "A"                   # match 3's feed: match 2 (here the same Run again)
        i2 = sf.write_feed(p, "A", seat3 / "prev", position=2)
        (seat2 / "library" / "00_old").mkdir()
        canon.write_json(seat2 / "library" / "00_old" / "stats.json", {"schema": "eo-series-prev/1"})
        self.assertEqual(sf.build_library(seat3, seat2, i2), ["01_c-b", "02_c-b"])
        lib = seat3 / "library"
        self.assertEqual(sorted(x.name for x in lib.iterdir()), ["01_c-b", "02_c-b", "index.md"])
        a, b = lib / "01_c-b" / "stats.json", seat2 / "library" / "01_c-b" / "stats.json"
        self.assertEqual(a.stat().st_ino, b.stat().st_ino)            # linked
        md = (lib / "index.md").read_text()
        self.assertIn("| 1 | c-b | lost | 1 : 2 | yes | `library/01_c-b/` |", md)
        self.assertEqual(sf.entry_name(3, {}), "03_solo")
        self.assertEqual(sf.entry_name(4, {"B": "Opponent-7", "C": "Opponent-9"}), "04_Opponent-7+Opponent-9")

    def test_video_env(self):
        """The complete video (core 0.5.25): every frame at 848x480, 25 frames per second (11-05), checked and
        retried; one attempt's bound, never the post-match grace."""
        env = sf.video_env()
        self.assertEqual((env["RCB_RENDER_VIDEO"], env["RO_VIDEO_COMPLETE"]), ("1", "1"))
        self.assertEqual((env["RO_VIDEO_SIZE"], env["RO_VIDEO_FPS"]), ("848x480", "25"))
        self.assertEqual(int(env["RO_VIDEO_ATTEMPTS"]), sf.VIDEO_ATTEMPTS)
        self.assertEqual(float(env["RCB_VIDEO_TIMEOUT_S"]), sf.VIDEO_ATTEMPT_S)
        self.assertGreater(sf.video_wait_s(), sf.VIDEO_ATTEMPTS * sf.VIDEO_ATTEMPT_S)
        # a sport's own size (sport.toml [broadcast] video_size; soccer_ssl 1280x720, Chi 11-05); the rest unchanged
        with mock.patch.object(sf, "REPO", REPO):                    # the checkout's sports (setUp: a toy repo)
            ssl = sf.video_env("soccer_ssl")
            self.assertEqual(ssl["RO_VIDEO_SIZE"], "1280x720")
            self.assertEqual({k: v for k, v in ssl.items() if k != "RO_VIDEO_SIZE"},
                             {k: v for k, v in env.items() if k != "RO_VIDEO_SIZE"})
            for sport in (None, "", "no_such_sport", "soccer_hsl"):
                self.assertEqual(sf.video_env(sport), env, sport)

    def test_refusal_classes(self):
        for text, cls in (("q[7] must be in [-3.3, 3.3]", "value out of range"),
                          ("robot 3 is penalized (leaving the field)", "robot unavailable (penalized, removed or fallen)"),
                          ("robot 1 has fallen; it is stood up 3 s after the fall",
                           "robot unavailable (penalized, removed or fallen)"),
                          ("invalid action: the action layer could not read it (see /spec for the command schema)",
                           "malformed"),
                          ("v must be a finite number", "malformed"), ("something new", "other")):
            self.assertEqual(sf.refusal_class(text), cls, text)
        self.assertEqual(sf.refusal_reason("robot 3 is penalized (B2 pushed back)"), "robot N is penalized (B2 pushed back)")
        many = [{"k": i, "error": f"field_{i} must be in [0, 1]"} for i in range(sf.REASONS_MAX + 3)]
        out = sf.refusal_reasons(many, lambda k: k)
        self.assertEqual(len(out["by_reason"]), sf.REASONS_MAX)
        self.assertEqual(out["other_reasons"], {"reasons": 3, "count": 3})

    def test_md_block(self):
        md = "\n".join(sf.md_block({"time_added_s": 12.5, "per_robot": {"you": {"A1": {"touches": 3, "walked_m": 1.25}},
                                                                     "opponent": {"B1": {"touches": 1}}},
                                    "shootout": {"kicks": [{"n": 1, "result": "goal"}, {"n": 2, "result": "saved"}]}}))
        self.assertIn("- time added s: 12.5", md)
        self.assertIn("| A1 | 3 | 1.25 |", md)
        self.assertIn("| 2 | 2 | saved |", md)
        self.assertNotIn("\n\n\n", md)
        self.assertIn("more in stats.json", "\n".join(sf.md_block({"x": "y" * 50}, budget=20)))

    def test_solo_result_line(self):
        """PERSIST4 (11-03): a one-side event (a time trial, a trick show) has no opponent: the result line gives the
        seat's score alone."""
        st = {"match": 1, "result": {"you": "finished", "score_you_opp": [1.674282, None], "how": "match_over",
                                     "end_t": 77.77, "solo": True},
              "you": {"seat": "A", "side": "A", "side_index": 0}, "events": {}, "your_seat": {}}
        md = sf.stats_md(st)
        self.assertIn("- Result: your score 1.67 (no opponent in this event), ended by match_over at t = 77.77 s.", md)
        self.assertNotIn("you : opponent", md)
        self.assertNotIn("## Events per side", md)          # no events recorded: no empty heading
        st["events"] = {"per_side": {"you": {}}}
        self.assertNotIn("## Events per side", sf.stats_md(st))
        st["events"] = {"per_side": {"you": {"gate": 19}}}
        self.assertIn("## Events per side\n\n- you: gate 19", sf.stats_md(st))

    def test_score_label_with_the_score(self):
        """A sport's score_label hook names the score (the drone's course progress) and what
        stands next to it (its finished flights); stats.md and the library index print them with the score."""
        st = {"match": 1, "result": {"you": "finished", "score_you_opp": [1.335, None], "how": "match_over",
                                     "end_t": 358.89, "solo": True,
                                     "score_label": {"label": "course progress", "beside": "finished flights 2 of 3"}},
              "you": {"seat": "A", "side": "A", "side_index": 0}, "events": {}, "your_seat": {}}
        self.assertIn("- Result: your score (course progress; finished flights 2 of 3) 1.33 (no opponent in this "
                      "event)", sf.stats_md(st))
        self.assertEqual(sf.score_label_text({}), "")
        rd = synthetic_run(self.tmp)
        p = sf._Pass(rd, self.tmp / "out")
        with mock.patch.object(sf, "REPO", self.tmp / "repo"):
            (self.tmp / "repo" / "sports" / "toy").mkdir(parents=True, exist_ok=True)
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text(
                "def score_label(ctx):\n    return {'label': 'course progress', 'label_zh': 'x', 'beside': 'n 1'}\n")
            self.assertEqual(sf.build_stats(p, "A")["result"]["score_label"],
                             {"label": "course progress", "beside": "n 1"})
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text("def score_label(ctx):\n  1/0\n")
            self.assertNotIn("score_label", sf.build_stats(p, "A")["result"])
        dr = SportHooks.hook("drone")                    # the drone's own hook, on its standing
        ev = {"kind": "solo", "standings": {"A": {"flights": 3, "finished": 2}}}
        self.assertEqual(dr.score_label({"you_side": "A", "final": {"sport_fields": {"event": ev}}})["beside"],
                         "finished flights 2 of 3")

    def test_sport_hook(self):
        rd = synthetic_run(self.tmp)
        p = sf._Pass(rd, self.tmp / "out")
        hook = self.tmp / "hook.py"
        hook.write_text("def series_stats(ctx):\n    return {'n_events': len(ctx['events']), 'you': ctx['you_side']}\n")
        with mock.patch.object(sf, "REPO", self.tmp / "repo"):
            (self.tmp / "repo" / "sports" / "toy").mkdir(parents=True, exist_ok=True)
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text(hook.read_text())
            st = sf.build_stats(p, "A")
            self.assertEqual(st["sport_stats"], {"n_events": 10, "you": "A"})
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text(
                hook.read_text() + "def feed_fields(ctx):\n    return {'goals': ctx['final']['sport_fields']['summary']['goals']}\n")
            self.assertEqual(sf.build_stats(p, "A")["sport_fields"], {"goals": 3})
            (self.tmp / "repo" / "sports" / "toy" / "series_stats.py").write_text("def series_stats(ctx):\n  1/0\n")
            self.assertIn("ZeroDivisionError", sf.build_stats(p, "A")["sport_stats"]["error"])


class Previous(unittest.TestCase):
    def test_previous_match_per_seat(self):
        """The seat of the same line in the previous Run's fixture (a seat may change sides); without a line in both
        fixtures, no feed (LEAKAUDIT H3: never a guess, which could hand a seat the other seat's record)."""
        tmp = Path(tempfile.mkdtemp(prefix="eo-feed-prev-"))
        rd = synthetic_run(tmp)
        store = carry.SnapshotStore(tmp / "_snapshots")
        tar = tmp / "x.tar"
        tar.write_bytes(b"")
        d = store.put(tar, {"digest": "sha256:" + "1" * 64, "entries": []}, "FX-1/run-1", "B")
        fixture = {"continuity": "persistent", "carry_in": {
            "A": {"line": "L1", "position": 2, "of": 3, "snapshot": d, "from_run": "FX-1/run-1"},
            "B": {"line": "L2", "position": 1, "of": 3, "snapshot": "empty", "from_run": None}}}
        canon.write_json(rd / "fixture.json", {"carry_in": {"A": {"line": "L2"}, "B": {"line": "L1"}}})
        prev = sf.previous(fixture, store, tmp)
        self.assertEqual(set(prev), {"A"})
        self.assertEqual((prev["A"]["seat"], prev["A"]["position"], prev["A"]["run_dir"]), ("B", 1, rd))
        canon.write_json(rd / "fixture.json", {"carry_in": {"A": {"line": "L1"}, "B": {"line": "L2"}}})
        self.assertEqual(sf.previous(fixture, store, tmp)["A"]["seat"], "A")
        canon.write_json(rd / "fixture.json", {})                  # the previous fixture names no line: no feed
        self.assertEqual(sf.previous(fixture, store, tmp), {})
        canon.write_json(rd / "fixture.json", {"carry_in": {"A": {"line": "L1"}}})
        nol = {"continuity": "persistent", "carry_in": {"A": {**fixture["carry_in"]["A"], "line": None}}}
        self.assertEqual(sf.previous(nol, store, tmp), {})          # this fixture names no line: no feed
        self.assertEqual(sf.previous({"continuity": "fresh", "carry_in": {"A": "none"}}, store, tmp), {})


class SportHooks(unittest.TestCase):
    """The sports' feed hooks (LEAKAUDIT 11-04): allow-lists; the other side's internals never pass."""

    @staticmethod
    def hook(sport):
        import importlib.util  # noqa: PLC0415
        f = REPO / "sports" / sport / "series_stats.py"
        spec = importlib.util.spec_from_file_location(f"t_series_stats_{sport}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_every_feed_sport_declares_public_events(self):
        for sport in ("soccer_hsl", "soccer_ssl", "badminton_g1", "drone", "stuntcar", "flagfootball"):
            pub = sf.public_events(sport)
            self.assertTrue(pub, sport)
        self.assertIn("touchdown", sf.public_events("flagfootball"))          # (was in the sport's own tests)
        self.assertNotIn("snap_refused", sf.public_events("flagfootball"))
        self.assertNotIn("kick_cancelled", sf.public_events("soccer_hsl"))
        self.assertNotIn("hit", sf.public_events("badminton_g1"))
        self.assertEqual(sf.public_events("no_such_sport"), frozenset())

    def test_hsl_other_side_has_no_command_counts(self):
        m = self.hook("soccer_hsl")
        st = {"touches": 3, "kicks": 9, "kicks_cancelled": 2, "kick_t_command": [1.0], "receives": 4, "receives_ok": 2,
              "dribbles": 5, "dribble_s": 7.5, "passes_completed": 1, "falls": 1, "distance_m": 30.0, "goals": 1}
        final = {"sport_fields": {"score": {"A": 1, "B": 0}, "new_internal": {"B": 1},
                                  "summary": {"score": {"A": 1, "B": 0}, "stats": {"A1": dict(st), "B1": dict(st)},
                                              "new_summary_key": 1}}}
        ctx = {"events": [], "sides": {"A": "A", "B": "B"}, "you": "A", "you_side": "A", "header": {}, "dt": 0.02,
               "final": final}
        ff = m.feed_fields(ctx)
        self.assertNotIn("new_internal", ff)
        self.assertNotIn("new_summary_key", ff["summary"])
        self.assertEqual(ff["summary"]["stats"]["A1"], st)                    # the seat's own: all
        self.assertEqual(set(ff["summary"]["stats"]["B1"]), {"touches", "passes_completed", "falls", "distance_m",
                                                              "goals"})
        pr = m.series_stats(ctx)["per_robot"]
        self.assertIn("kicks", pr["you"]["A1"])
        self.assertFalse({"kicks", "receives", "receives_ok", "dribbles", "dribble_s"} & set(pr["opponent"]["B1"]))

    def test_drone_and_stunt_allow_lists(self):
        dr = self.hook("drone")
        final = {"sport_fields": {"version": "v", "final_hash": {"A": "h"}, "new_key": 1, "event": {
            "kind": "heat", "seats": ["A", "B"], "new_ev_key": 1,
            "heats": [{"number": 1, "winner": "B", "ticks": 9, "new_heat_key": 1,
                       "results": {"B": {"finished": True, "finish_time_s": 50.1, "gate_times": [1.0],
                                         "battery_v": [16.1], "ticks": 5000}}}],
            "standings": {"B": {"best_time_s": 50.1, "best_key": [[0, 1]]}}}}}
        ff = dr.feed_fields({"final": final, "you_side": "A"})
        self.assertEqual(set(ff), {"version", "event"})
        self.assertEqual(set(ff["event"]), {"kind", "seats", "heats", "standings"})
        self.assertEqual(ff["event"]["heats"][0]["results"]["B"], {"finished": True, "finish_time_s": 50.1,
                                                                   "gate_times": [1.0]})
        self.assertEqual(ff["event"]["standings"]["B"], {"best_time_s": 50.1})
        st = self.hook("stuntcar")
        ff = st.feed_fields({"final": {"sport_fields": {"total": 50.0, "results": [{"run": 1}], "final_hash": "h",
                                                        "new_key": 1}}})
        self.assertEqual(ff, {"total": 50.0, "results": [{"run": 1}]})

    def test_g1_other_side_shots(self):
        g = self.hook("badminton_g1")
        shot = {"k": 10, "point": 0, "serve": True, "side": 1, "racket_speed": 6.0, "m_eff": 0.05, "offcentre": 0.01,
                "pos": [1, 2, 3], "speed": 8.0}
        final = {"sport_fields": {"score": {"A": 1, "B": 2}, "opponent_decisions": [1], "shots": [dict(shot),
                                  {**shot, "side": 0}], "rejected_acts": {"A": 1, "B": 2},
                                  "toss_refused": [{"k": 1, "side": 1, "why": "B SECRET"}]},
                 "shots": [dict(shot), {**shot, "side": 0}]}
        ctx = {"final": final, "you_side": "A", "header": {"seats": ["A", "B"]}}
        ff = g.feed_fields(ctx)
        self.assertNotIn("opponent_decisions", ff)
        self.assertEqual(ff["shots"][0], {"k": 10, "point": 0, "serve": True, "side": 1})
        self.assertEqual(ff["shots"][1]["racket_speed"], 6.0)
        self.assertEqual(ff["rejected_acts"], {"A": 1})
        self.assertNotIn("SECRET", json.dumps(ff))
        stats = g.series_stats({**ctx, "events": [], "sides": {"A": "A", "B": "B"}})
        self.assertEqual(set(stats["mean_racket_speed_mps"]), {"you"})


class RunnerFeed(Base):
    def runner(self, be):
        from framework.run import runner  # noqa: PLC0415
        return runner.Runner(be, runs_dir=self.tmp / "runs", log=lambda *a: None, refused_wait_s=0)

    def test_match_two_gets_match_one(self):
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        first = fx.make(tv, ents, continuity="persistent",
                        carry_in={s: {"line": f"L-{s}", "position": 1, "of": 2, "snapshot": "empty", "from_run": None}
                                  for s in tv.seats})
        be1 = FakeBackend(seat_files={"A": {"app/output/HANDOFF.md": "a"}})
        r1 = self.runner(be1).run(first)[-1]
        self.assertTrue(r1["outcome"]["valid"])
        self.assertFalse((self.tmp / "runs" / first["fixture_id"] / "run-1" / "series").exists())   # match 1: none
        second = fx.make(tv, ents, continuity="persistent",
                         carry_in={s: {"line": f"L-{s}", "position": 2, "of": 2,
                                       "snapshot": r1["carry"][s]["out_candidate"], "from_run": r1["run_id"]}
                                   for s in tv.seats})
        be2 = FakeBackend()
        seen = {}

        def look(backend, h):                   # while match 2 runs: what each seat has at /app/series
            for s in tv.seats:
                d = h.root / s / "app" / "series" / "prev"
                seen[s] = sorted(x.name for x in d.iterdir()) if d.is_dir() else []
                seen[s + "_stats"] = canon.read_json(d / "stats.json") if d.is_dir() else None
                lib = h.root / s / "app" / "series" / "library"
                seen[s + "_lib"] = sorted(x.name for x in lib.iterdir()) if lib.is_dir() else []
            seen["env"] = dict(h.plan.world_env)
        r2 = self.runner(be2).run(second, hooks={"running": look})[-1]
        self.assertTrue(r2["outcome"]["valid"])
        for s in tv.seats:
            self.assertEqual(seen[s], sorted(sf.FEED_FILES))
            self.assertEqual(seen[s + "_lib"], ["01_" + first["codes"][[x for x in tv.seats if x != s][0]], "index.md"])
            self.assertEqual(seen[s + "_stats"]["you"]["seat"], s)
            self.assertNotIn("run", seen[s + "_stats"])
            self.assertEqual(seen[s + "_stats"]["match"], 1)
        self.assertEqual(seen["A_stats"]["result"]["you"], "won")       # the fake world: A wins 5:2
        self.assertEqual(seen["B_stats"]["result"]["score_you_opp"], [2, 5])
        rdir = self.tmp / "runs" / second["fixture_id"] / "run-1"
        feed = canon.read_json(rdir / "series" / "feed.json")
        self.assertEqual(set(feed["seats"]), set(tv.seats))
        ev = canon.read_json(rdir / "evidence.json")
        sealed = {i["path"]: i for i in ev["items"]}
        for f in ("series/feed.json", "series/A/prev/stats.json", "series/B/prev/you.jsonl.gz"):
            self.assertIn(f, sealed)                                    # sealed with the Run's evidence
        self.assertEqual(sealed["series/A/prev/stats.json"]["name"], "series:A/prev/stats.json")
        self.assertEqual(seen["env"]["RCB_RENDER_VIDEO"], "1")          # the world draws this match's video
        self.assertEqual(seen["env"]["RO_VIDEO_COMPLETE"], "1")         # whole, checked
        self.assertEqual(seen["A_stats"]["video"]["complete"], True)
        self.assertTrue(canon.read_json(rdir / "platform" / "series_video.json")["valid"])
        self.assertEqual(r2["carry"]["A"]["out_candidate"], r1["carry"]["A"]["out_candidate"])   # never carried
        events = [json.loads(x) for x in (rdir / "platform" / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sorted(e["seat"] for e in events if e.get("ev") == "series_feed"), sorted(tv.seats))
        r = self.runner(FakeBackend()).run(fx.make(tv, ents))[-1]          # fresh: no feed
        self.assertFalse((self.tmp / "runs" / r["run_id"].split("/")[0] / "run-1" / "series").exists())


    def line(self, tv, ents, n=2):
        return fx.make(tv, ents, continuity="persistent",
                       carry_in={s: {"line": f"L-{s}", "position": 1, "of": n, "snapshot": "empty", "from_run": None}
                                 for s in tv.seats})

    def next_of(self, tv, ents, r1, n=2):
        return fx.make(tv, ents, continuity="persistent",
                       carry_in={s: {"line": f"L-{s}", "position": 2, "of": n,
                                     "snapshot": r1["carry"][s]["out_candidate"], "from_run": r1["run_id"]}
                                 for s in tv.seats})

    def test_a_slow_video_holds_the_next_match_never_the_review_window(self):
        """Only the next match needs the video. A render slower than the review window
        (here the render 0.6 s, the seats' grace 0.2 s, slept) never delays the window: it opens at the match end while
        the video is still being drawn, the seats are reclaimed at match end + grace; the world alone goes on, the Run
        is collected only once the video is ready, so the line's next match (its feed and preparation) waits for it
        and shows it complete."""
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        first = self.line(tv, ents)
        logs = []
        from framework.run import runner  # noqa: PLC0415
        be = FakeBackend(video_s=0.6, grace_sleep=True)
        r = runner.Runner(be, runs_dir=self.tmp / "runs", log=logs.append, refused_wait_s=0,
                          options={"grace_s": 0.2})
        r1 = r.run(first)[-1]
        self.assertTrue(r1["outcome"]["valid"])
        rdir = self.tmp / "runs" / first["fixture_id"] / "run-1"
        events = [json.loads(x) for x in (rdir / "platform" / "events.jsonl").read_text().splitlines()]
        kinds = [e["ev"] for e in events]
        opened = next(e for e in events if e["ev"] == "post_match_open")
        self.assertEqual(opened["after_match_s"], 0.0)                     # the window opens at the whistle
        self.assertIn(opened["video"], ("pending", "drawing"))             # while the video is not drawn yet
        for e in (e for e in events if e["ev"] == "seat_reclaimed"):
            self.assertAlmostEqual(e["after_match_s"], 0.2, places=3)      # the grace from the match end
        self.assertLess(kinds.index("seat_reclaimed"), kinds.index("series_video_wait"))   # the world alone waits
        done = next(e for e in events if e["ev"] == "series_video")
        self.assertEqual(done["state"], "ready")
        self.assertGreaterEqual(done["waited_s"], 0.3)                    # the rest of the render after the grace
        self.assertGreaterEqual(next(e for e in events if e["ev"] == "collect_after_video")["after_match_s"], 0.6)
        self.assertLess(kinds.index("series_video"), len(kinds))
        self.assertLess(be.calls.index(("provision", r1["run_id"])), be.calls.index(("collect", r1["run_id"])))
        sv = canon.read_json(rdir / "platform" / "series_video.json")
        self.assertTrue(sv["valid"] and sv["state"] == "ready" and sv["waited_s"] >= 0.3, sv)
        self.assertTrue(any("series video complete" in str(x) for x in logs), logs)
        ev = canon.read_json(rdir / "evidence.json")
        self.assertIn("platform/series_video.json", {i["path"] for i in ev["items"]})
        seen = {}

        def look(backend, h):
            seen["video"] = (h.root / "A" / "app" / "series" / "prev" / "video.mp4").read_bytes()
        r2 = self.runner(FakeBackend()).run(self.next_of(tv, ents, r1), hooks={"running": look})[-1]
        self.assertTrue(r2["outcome"]["valid"])
        self.assertEqual(seen["video"], (rdir / "world" / "replay.mp4").read_bytes())

    def test_a_video_that_cannot_be_drawn_fails_loudly(self):
        """Every attempt failed: the match result stands, platform/series_video.json says the series step
        is invalid and why, the Runner logs an ERROR, and the line's next match is refused (RunnerError) instead of
        starting without the video."""
        from framework.run import runner  # noqa: PLC0415
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        first = self.line(tv, ents)
        logs = []
        r1 = runner.Runner(FakeBackend(video_fail=True), runs_dir=self.tmp / "runs", log=logs.append,
                           refused_wait_s=0).run(first)[-1]
        rdir = self.tmp / "runs" / first["fixture_id"] / "run-1"
        self.assertTrue(r1["outcome"]["valid"], (canon.read_json(rdir / "verdict.json") or {}).get("faults"))   # not voided
        sv = canon.read_json(rdir / "platform" / "series_video.json")
        self.assertFalse(sv["valid"])
        self.assertIn("3 attempt", sv["why"])
        self.assertEqual(sv["state"], "failed")
        self.assertTrue(any("SERIES VIDEO MISSING" in str(x) for x in logs), logs)
        be = FakeBackend()
        with self.assertRaises(runner.RunnerError) as cm:
            self.runner(be).run(self.next_of(tv, ents, r1))
        self.assertIn("no complete broadcast video", str(cm.exception))
        self.assertEqual(be.calls, [])                                     # nothing started

    def test_every_other_match_records_its_statelog(self):
        """LIVEPROD (11-04): a match without the series video (a fresh Open Arena match) records its StateLog for the
        live channel (RCB_RENDER_VIDEO=live: core 0.5.28, no post-match video); off with the Runner option statelog
        off, and left to the backend's own value when it draws every match's video (its `video` option)."""
        from framework.run import runner  # noqa: PLC0415
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        be = FakeBackend()
        self.assertTrue(self.runner(be).run(fx.make(tv, ents))[-1]["outcome"]["valid"])
        self.assertEqual(be.seen_env[0]["RCB_RENDER_VIDEO"], "live")
        self.assertNotIn("RO_VIDEO_COMPLETE", be.seen_env[0])                # no video, no wait
        be = FakeBackend()
        runner.Runner(be, runs_dir=self.tmp / "runs2", log=lambda *a: None, refused_wait_s=0,
                      options={"statelog": "off"}).run(fx.make(tv, ents))
        self.assertNotIn("RCB_RENDER_VIDEO", be.seen_env[0])
        be = FakeBackend()
        be.video = True
        self.runner(be).run(fx.make(tv, ents))
        self.assertNotIn("RCB_RENDER_VIDEO", be.seen_env[0])

    def test_a_check_match_is_no_series_match(self):
        """TEST1104: the post-match playable check (and a controller or growth re-test) plays a one-match persistent
        line of its own; it is never held to the series video (no video variables, no wait, no series_video.json) and
        never refused for a missing previous video; the check runner turns the feed off as well."""
        from framework.ckpt import replay  # noqa: PLC0415
        from framework.run import runner  # noqa: PLC0415
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        for by in runner.NOT_SERIES:
            fxc = fx.make(tv, ents, created_by=by, **replay.check_continuity(
                type("T", (), {"continuity": ("persistent",), "seats": list(tv.seats)})(), ents))
            be = FakeBackend(video_fail=True)
            r = self.runner(be).run(fxc)[-1]
            self.assertTrue(r["outcome"]["valid"], by)
            self.assertNotIn("RO_VIDEO_COMPLETE", be.seen_env[0])
            rdir = self.tmp / "runs" / fxc["fixture_id"] / "run-1"
            self.assertFalse((rdir / "platform" / "series_video.json").exists())
        import inspect  # noqa: PLC0415
        self.assertIn('"series_feed": "off"', inspect.getsource(replay.one_match))

    def test_carried_line_keeps_its_code(self):
        """`eo run --persistent --carry-from RUN` keeps each line's opponent code (the seats see the same
        opponent under the same alias match after match); a new line draws a fresh one."""
        import os  # noqa: PLC0415
        from framework import cli  # noqa: PLC0415
        tv = self.view(TT)
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        first = fx.make(tv, ents, continuity="persistent",
                        carry_in={s: {"line": f"L-{s}", "position": 1, "of": 3, "snapshot": "empty", "from_run": None}
                                  for s in tv.seats})
        r1 = self.runner(FakeBackend()).run(first)[-1]
        d = self.tmp / "runs" / first["fixture_id"] / "run-1"
        got = []
        with mock.patch.dict(os.environ, {"EO_RUNS_DIR": str(self.tmp / "runs")}), \
                mock.patch.object(cli, "_execute", lambda a, fixture, task, ents: got.append(fixture) or 0):
            cli.main(["run", "--task", tv.key, "--entry", "oracle", "--persistent", "--carry-from", str(d)])
        self.assertEqual(got[0]["codes"], first["codes"])
        self.assertEqual({s: c["from_run"] for s, c in got[0]["carry_in"].items()}, {s: r1["run_id"] for s in tv.seats})


if __name__ == "__main__":
    unittest.main(verbosity=1)
