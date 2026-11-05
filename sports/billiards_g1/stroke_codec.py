"""The compact form of a stroke command's columns (billiards_g1's low level; public: the simulator decodes with it,
the seat's toolkit has it at /opt/robot/stroke_codec.py). A request to the match or the practice service is at most
64 KiB and a JSON string at most 8192 characters (core/http.py, core/sport.py check_body), so a whole stroke (up to
1500 rows of 29 joints for rows, qd, tau, kp and kd) goes as integers on a fixed grid, coded along time:

    rows_z = encode(rows, SCALES["rows"])      # -> a list of base64 strings (chunks of at most CHUNK characters)
    rows   = decode(rows_z, SCALES["rows"])    # -> an n x 29 float array, exactly (integer x scale)

The bytes, before zlib (level 9) and base64: b"RZ1", n (uint16 LE), m (uint8: the columns), the first row as m int32
LE, then each column's n - 1 steps (row i+1 minus row i) as int16 LE, column after column; b"RZ2" is the same with
int32 steps, which encode writes only when a step does not fit int16 (32767 grid units: 3.3 rad in a row, 33 rad/s,
328 N m, 3277 in a gain; a joint speed target that jumps at the stroke's start does). The grid (SCALES): q targets
1e-4 rad, joint speeds 1e-3 rad/s, torques 1e-2 N m, gains 0.1; encode rounds to it (a value is then integer x
scale). numpy, zlib and base64 only; deterministic."""
import base64
import struct
import zlib

import numpy as np

SCALES = {"rows": 1e-4, "qd": 1e-3, "tau": 1e-2, "kp": 0.1, "kd": 0.1}
CHUNK = 8000                       # base64 characters per string (a JSON string of a request: at most 8192)
MAGIC, MAGIC32 = b"RZ1", b"RZ2"     # steps as int16 / int32
MAX_ROWS, MAX_COLS = 1500, 64       # rows: the stroke's 15 s (plugin.MAX_STROKE_ROWS)


def quantize(a, scale: float) -> np.ndarray:
    """a on the grid: integer x scale (what decode(encode(a)) gives)."""
    return np.rint(np.asarray(a, float) / scale) * scale


def encode(a, scale: float) -> list:
    """An n x m array (n <= MAX_ROWS) as a list of base64 strings."""
    q = np.rint(np.atleast_2d(np.asarray(a, float)) / scale).astype(np.int64)
    n, m = q.shape
    if not (1 <= n <= MAX_ROWS and 1 <= m <= MAX_COLS):
        raise ValueError(f"{n} x {m}: at most {MAX_ROWS} rows of at most {MAX_COLS} columns")
    d = np.diff(q, axis=0)
    if np.abs(q[0]).max() >= 2 ** 31 or (d.size and np.abs(d).max() >= 2 ** 31):
        raise ValueError("a value or a step is beyond the grid's range (int32)")
    wide = bool(d.size) and np.abs(d).max() > 32767
    raw = (MAGIC32 if wide else MAGIC) + struct.pack("<HB", n, m) + q[0].astype("<i4").tobytes() + \
        d.T.astype("<i4" if wide else "<i2").tobytes()
    s = base64.b64encode(zlib.compress(raw, 9)).decode()
    return [s[i:i + CHUNK] for i in range(0, len(s), CHUNK)]


def decode(chunks, scale: float, m: int | None = None) -> np.ndarray:
    """The n x m float array of encode's chunks (ValueError if they are not one; m: the columns required)."""
    if isinstance(chunks, str):
        chunks = [chunks]
    if not isinstance(chunks, list) or not chunks or not all(isinstance(c, str) for c in chunks):
        raise ValueError("a list of base64 strings")
    try:
        z = base64.b64decode("".join(chunks), validate=True)
        dz = zlib.decompressobj()
        raw = dz.decompress(z, len(MAGIC) + 3 + 4 * MAX_COLS + 4 * MAX_COLS * MAX_ROWS)
    except (ValueError, zlib.error) as e:
        raise ValueError(f"not base64 of zlib data: {e}") from None
    if dz.unconsumed_tail or not dz.eof or raw[:3] not in (MAGIC, MAGIC32) or len(raw) < 6:
        raise ValueError("not an RZ1/RZ2 block (or too large)")
    w = 4 if raw[:3] == MAGIC32 else 2
    n, mm = struct.unpack("<HB", raw[3:6])
    if not (1 <= n <= MAX_ROWS and 1 <= mm <= MAX_COLS) or (m is not None and mm != m):
        raise ValueError(f"{n} x {mm}: at most {MAX_ROWS} rows" + (f" of {m} columns" if m is not None else ""))
    if len(raw) != 6 + 4 * mm + w * mm * (n - 1):
        raise ValueError("an RZ block of the wrong length")
    first = np.frombuffer(raw, "<i4", mm, 6).astype(np.int64)
    d = np.frombuffer(raw, f"<i{w}", mm * (n - 1), 6 + 4 * mm).astype(np.int64).reshape(mm, n - 1).T
    return np.vstack([first, first + np.cumsum(d, axis=0)]) * scale
