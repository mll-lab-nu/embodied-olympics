"""[site] verify = job: the match's job controller checks every SIF the match runs against the sha256 its
provenance records, on the node, before any container starts (the submit side then only checks that the SIF and
its provenance exist). Python >= 3.6, standard library only (it runs with the nodes' Python)."""
import hashlib
import os
import time


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def check(entries):
    """entries [{"sif": path, "sha256": "sha256:..."}] -> {"ok", "seconds", "sifs": [{sif, want, got, ok}]}; a
    missing file or an entry without an expected digest fails."""
    t0 = time.time()
    rows = []
    for e in entries or []:
        p, want = e.get("sif"), e.get("sha256")
        try:
            got = sha256_of(p) if p and os.path.isfile(p) else None
        except (OSError, IOError):
            got = None
        rows.append({"sif": p, "want": want, "got": got, "ok": bool(want) and got == want})
    return {"ok": all(r["ok"] for r in rows), "seconds": round(time.time() - t0, 1), "sifs": rows}
