"""只评估 R6 (out_real9) 的连通性, 与 eval8.py 口径一致。"""
from cli_paths import parse_paths
P = parse_paths('eval9')

import os
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = str(P.work_dir)


def read_ply(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    nv = nf = 0
    start = None
    for k, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("element vertex"):
            nv = int(s.split()[-1])
        elif s.startswith("element face"):
            nf = int(s.split()[-1])
        elif s == "end_header":
            start = k + 1
            break
    V = np.empty((nv, 3))
    for i, ln in enumerate(lines[start: start + nv]):
        p = ln.split()
        V[i] = (float(p[0]), float(p[1]), float(p[2]))
    F = np.array([[int(x) for x in ln.split()[1:4]]
                  for ln in lines[start + nv: start + nv + nf]], dtype=np.int64)
    return V, F


p = os.path.join(HERE, "out_real9", "reconstruction.ply")
V, F = read_ply(p)
nv = len(V)
a, b, c = F[:, 0], F[:, 1], F[:, 2]
rows = np.concatenate([a, b, c, a, c, b])
cols = np.concatenate([b, c, a, c, b, a])
G = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(nv, nv))
ncomp, lab = connected_components(G, directed=False)
sizes = np.bincount(lab)
big = sizes[sizes >= 100]
print(f"R6 out_real9: verts {nv}  faces {len(F)}  largest {sizes.max()/nv*100:.1f}%  "
      f"frag {(nv-big.sum())/nv*100:.1f}%  components {ncomp}  "
      f"bbox diag {np.linalg.norm(V.max(0)-V.min(0)):.2f}")
