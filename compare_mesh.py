"""对比两版 PLY 的网格连通性: 碎片越少、最大连通块占比越高, 越接近连续腔体。"""
from cli_paths import parse_paths
P = parse_paths('compare mesh')

import os
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = str(P.work_dir)


def read_ply_faces(path):
    nv = nf = 0
    faces = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    i = 0
    for ln in lines:
        s = ln.strip()
        if s.startswith("element vertex"):
            nv = int(s.split()[-1])
        elif s.startswith("element face"):
            nf = int(s.split()[-1])
        elif s == "end_header":
            break
    # ASCII PLY: 先 nv 行顶点, 再 nf 行面
    start = None
    for k, ln in enumerate(lines):
        if ln.strip() == "end_header":
            start = k + 1
            break
    for ln in lines[start + nv: start + nv + nf]:
        p = ln.split()
        if len(p) >= 4 and p[0] == "3":
            faces.append([int(p[1]), int(p[2]), int(p[3])])
    return np.asarray(faces, dtype=np.int64)


def stats(tag, path):
    F = read_ply_faces(path)
    n = int(F.max()) + 1
    a = F[:, 0]; b = F[:, 1]; c = F[:, 2]
    rows = np.concatenate([a, b, c, a, c, b])
    cols = np.concatenate([b, c, a, c, b, a])
    G = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                   shape=(n, n))
    ncomp, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    big = sizes[sizes >= 100]
    print(f"{tag}: 顶点 {n}  面 {len(F)}")
    print(f"  连通块总数 {ncomp}, 最大块 {sizes.max()} 顶点 "
          f"({sizes.max()/n*100:.1f}%), >=100 顶点的块 {len(big)} 个")
    print(f"  小碎片(<100顶点) {ncomp - len(big)} 个, "
          f"其顶点占比 {(n - big.sum())/n*100:.1f}%")
    return ncomp, sizes.max() / n


for tag, p in [("旧 run_real4 (55帧/b=-225/trunc4)",
                os.path.join(HERE, "out_real4", "reconstruction.ply")),
               ("新 run_real5 (100帧/b=0/trunc12)",
                os.path.join(HERE, "out_real5", "reconstruction.ply"))]:
    if os.path.exists(p):
        stats(tag, p)
        print()
    else:
        print(f"{tag}: 文件不存在 {p}")
