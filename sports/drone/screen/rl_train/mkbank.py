"""Course bank: seeds 10_000_000 + i (never a screening or match seed), levels 1-3."""
import sys, time, numpy as np
from multiprocessing import Pool
import dronevec as DV

def one(sl):
    return DV.make_bank([sl])

if __name__ == "__main__":
    per, out = int(sys.argv[1]), sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000
    jobs = [(off + 10 * i + L, L) for i in range(per) for L in (1, 2, 3)]
    t = time.time()
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as p:
        parts = p.map(one, jobs, chunksize=16)
    bank = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    bank["seed"] = np.array([s for s, _ in jobs])
    np.savez_compressed(out, **bank)
    print(len(jobs), "courses", round(time.time() - t, 1), "s")
