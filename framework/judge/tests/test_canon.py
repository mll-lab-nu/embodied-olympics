#!/usr/bin/env python3
"""The platform's one canonical JSON form (framework/judge/canon.py, re-exported by framework/canon.py): RFC 8785
number and key order vectors, and every package's canon module producing the same bytes (FWINT2 10-20).

    python3 framework/judge/tests/test_canon.py
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework import canon  # noqa: E402
from framework.competition import canon as comp_canon  # noqa: E402
from framework.judge import canon as judge_canon  # noqa: E402
from framework.run import canon as run_canon  # noqa: E402
from framework.task import canon as task_canon  # noqa: E402

# ECMAScript Number.prototype.toString (RFC 8785 section 3.2.2.3)
NUMBERS = [(0.0, "0"), (-0.0, "0"), (5.0, "5"), (-1.5, "-1.5"), (0.1, "0.1"), (1e-6, "0.000001"),
           (1.5e-6, "0.0000015"), (9.5e-7, "9.5e-7"), (1e-7, "1e-7"), (1.23e-18, "1.23e-18"), (1e16, "10000000000000000"),
           (9007199254740994.0, "9007199254740994"), (1.2345678901234568e20, "123456789012345680000"),
           (1e21, "1e+21"), (1.5e300, "1.5e+300"), (123456789.0, "123456789"), (333333333.3333333, "333333333.3333333"),
           (5e-324, "5e-324"), (1.7976931348623157e308, "1.7976931348623157e+308"), (17, "17")]


class Vectors(unittest.TestCase):
    def test_numbers(self):
        for x, want in NUMBERS:
            self.assertEqual(canon.jcs(x), want.encode(), x)

    def test_keys_and_strings(self):
        self.assertEqual(canon.jcs({"b": 1, "a": [True, None, "é\n"], "€": 0, "\U0001f600": 1, "דּ": 2}),
                         '{"a":[true,null,"é\\n"],"b":1,"€":0,"\U0001f600":1,"דּ":2}'.encode())
        with self.assertRaises(ValueError):
            canon.jcs(float("nan"))


class OneImplementation(unittest.TestCase):
    def test_every_package_agrees(self):
        rng = random.Random(7)
        leaves = [x for x, _ in NUMBERS] + ["a", "é", " ", "\x01", '"', "\\", ""] + [True, False, None, 10 ** 15]

        def gen(depth=0):
            k = rng.random()
            if depth > 3 or k < 0.35:
                return rng.choice(leaves)
            if k < 0.65:
                return [gen(depth + 1) for _ in range(rng.randrange(4))]
            return {f"k{rng.randrange(9)}{rng.choice(['', 'é', 'Z'])}": gen(depth + 1) for _ in range(rng.randrange(4))}

        for _ in range(3000):
            o = gen()
            want = judge_canon.jcs(o)
            self.assertEqual(run_canon.jcs(o), want)
            self.assertEqual(comp_canon.jcs(o), want)
            self.assertEqual(task_canon.canonical(o), want)
            self.assertEqual(run_canon.digest(o), judge_canon.digest(o))
            self.assertEqual(task_canon.digest_json(o), judge_canon.digest(o))


if __name__ == "__main__":
    unittest.main()
