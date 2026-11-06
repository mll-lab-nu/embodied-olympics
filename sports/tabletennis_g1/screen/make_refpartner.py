"""Build the practice player's own copy of our reference program (g1tt-12, C3-strong: the practice player is our
strongest program; the plan of the release card's B7 and badminton_g1's G1FIX, where the Engineer reference is the
practice player).

    python3 sports/tabletennis_g1/screen/make_refpartner.py          (from the repository root; rewrites the files)

It writes practice_player/refkit/ from the reference library lowlevel/reference/ (ttplan.py, striker.py, capability.py,
rallyplan.py: each with a header naming its source; the two weight files re-saved as numpy archives of the same arrays)
and practice_player/refplayer.py from builtin_players.py (the camera-only reference: cameras, detection, the flight fit,
the Player, OpenReference; without its live HTTP loop, which the practice service does not use), its library directory
pointed at refkit/. The practice player (practice_player/refpartner.py) imports refplayer only: no official module and
no file with an official file's content (framework/task/practice.py). Disclosed: the striker's weights are the same
network as the reference's (and the platform opponent's body controller); README.md "The practice player".
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

SPORT = Path(__file__).resolve().parents[1]
SRC = SPORT / "lowlevel" / "reference"
PP = SPORT / "practice_player"
KIT = PP / "refkit"
MODULES = ("ttplan.py", "striker.py", "capability.py", "rallyplan.py")
WEIGHTS = ("g1tt_striker.npz", "g1tt_capnet.npz")


def header(src: str) -> str:
    return (f"# The practice player's copy of sports/tabletennis_g1/{src} (screen/make_refpartner.py; C3-strong: the\n"
            "# practice player is our reference program). Loaded by file path from practice_player/refplayer.py.\n")


def refplayer(text: str) -> str:
    """builtin_players.py -> refplayer.py: the library from refkit/, no live loop (play, _Perception, the control loop),
    no Stand / Idle."""
    doc_end = text.index('"""', 3) + 3
    doc = ('"""The practice player\'s copy of our reference program (builtin_players.OpenReference, g1tt-12; built by\n'
           'screen/make_refpartner.py, do not edit by hand): camera-only perception (detection, triangulation, the flight\n'
           'fit), the capability-aware stroke choice and the G1 serve repertoire, driving all 29 joints with the learned\n'
           'striker at 50 Hz. In-process form only: every act() is one control cycle and plans at once (the practice\n'
           'service calls it like core/local.py). Its library is refkit/ (copies of lowlevel/reference)."""')
    body = text[doc_end:]
    i = body.index("def _libdir() -> str:")
    j = body.index("LIB = _libdir()")
    body = body[:i] + ('def _libdir() -> str:\n    """The practice player\'s copy of the reference library."""\n'
                       '    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "refkit")\n\n\n') + body[j:]
    body = body.replace('spec_from_file_location(f"g1tt_ref_{name}"', 'spec_from_file_location(f"g1tt_pp_{name}"')
    body = body.replace('CL = _load("control_loop")\n', "")
    # cut the live loop: OpenReference.play and everything after it (_cmd_out, _Perception, Stand, Idle)
    k = body.index("    def play(self, c):")
    body = body[:k].rstrip() + "\n"
    body = re.sub(r"\n        if self\.period is not None:  +# live: the control loop.*?return None\n", "\n", body,
                  count=1, flags=re.S)
    for mod in ("collections", "json", "sys"):           # used by the live loop only
        body = body.replace(f"import {mod}\n", "", 1)
    return doc + body


def main() -> int:
    KIT.mkdir(parents=True, exist_ok=True)
    for m in MODULES:
        (KIT / m).write_text(header(f"lowlevel/reference/{m}") + (SRC / m).read_text())
    for w in WEIGHTS:
        z = np.load(SRC / w)
        np.savez_compressed(KIT / w, **{k: z[k] for k in z.files})
        z2 = np.load(KIT / w)
        assert all(np.array_equal(z[k], z2[k]) for k in z.files)
    (PP / "refplayer.py").write_text(refplayer((SPORT / "builtin_players.py").read_text()))
    print("wrote", KIT, PP / "refplayer.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
