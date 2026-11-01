"""The players' camera meshes by vertex clustering (sport.toml [observation.camera_lod] meshes, models/NOTICE.md): each
vertex of a binary STL moved to the mean of its cell (a grid of CELL m in the mesh's frame), degenerate and repeated
faces dropped; a mesh left with under 4 faces kept as it is. The shape stays within about one cell of the original's
(no spikes on the G1's thin shells, which quadric decimation at a few % leaves); numpy only, deterministic.
usage (from the repository's root):
    python sports/baseball/screen/lod_cluster.py bodies/unitree_g1/meshes sports/baseball/models/camera_lod_cluster 0.04
writes the meshes and <out_dir>.json (each file's faces in and out, sha256)."""
import sys, os, glob, json, hashlib
import numpy as np
src, out, cell = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(out, exist_ok=True)


def read(f):
    b = open(f, 'rb').read()
    n = int(np.frombuffer(b, '<u4', 1, 80)[0])
    rec = np.frombuffer(b, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), n, 84)
    return rec['v'].reshape(-1, 3).astype(np.float64)


def write(f, tri):
    n = len(tri)
    rec = np.zeros(n, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    nn = np.cross(b - a, c - a)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    rec['n'], rec['v'] = nn, tri
    data = b'\0' * 80 + np.uint32(n).tobytes() + rec.tobytes()
    open(f, 'wb').write(data)
    return data


rep, tin, tout = {}, 0, 0
for f in sorted(glob.glob(os.path.join(src, '*.stl'))):
    v = read(f)
    n = len(v) // 3
    key = np.floor(v / cell).astype(np.int64)
    _, cid, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    cid = cid.reshape(-1)
    mean = np.zeros((cnt.size, 3))
    np.add.at(mean, cid, v)
    mean /= cnt[:, None]
    fc = cid.reshape(-1, 3)
    ok = (fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 0] != fc[:, 2])
    fc = fc[ok]
    srt = np.sort(fc, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    fc = fc[np.sort(first)]
    if len(fc) < 4:                        # a tiny part: keep it as it is
        tri = v.reshape(-1, 3, 3)
    else:
        tri = mean[fc]
    data = write(os.path.join(out, os.path.basename(f)), tri)
    rep[os.path.basename(f)] = {"faces": [n, len(tri)], "sha256": hashlib.sha256(data).hexdigest()}
    tin += n; tout += len(tri)
json.dump(rep, open(out.rstrip('/') + '.json', 'w'), indent=1)
print(f'cell {cell}: faces {tin} -> {tout}')
