"""剔除网格里的孤立小碎片, 生成干净的 PLY + 在线查看器。"""
from cli_paths import parse_paths
P = parse_paths('clean mesh')

import os
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from endoscope3d.viz import write_viewer_html, downsample

HERE = str(P.work_dir)
SRC = os.path.join(HERE, "out_real5", "reconstruction.ply")
DST = os.path.join(HERE, "out_real5", "reconstruction_clean.ply")
VIEW = os.path.join(HERE, "out_real5", "viewer_clean.html")
MIN_SIZE = 500          # 小于该顶点数的连通块视为噪声碎片

lines = open(SRC, "r", encoding="utf-8", errors="ignore").read().splitlines()
hi = lines.index("end_header")
nv = nf = 0
for l in lines[:hi]:
    if l.startswith("element vertex"):
        nv = int(l.split()[-1])
    elif l.startswith("element face"):
        nf = int(l.split()[-1])
vlines = lines[hi + 1: hi + 1 + nv]
flines = lines[hi + 1 + nv: hi + 1 + nv + nf]
faces = np.array([[int(x) for x in l.split()[:4]] for l in flines], dtype=np.int64)

a, b, c = faces[:, 1], faces[:, 2], faces[:, 3]
rows = np.concatenate([a, b, c])
cols = np.concatenate([b, c, a])
G = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(nv, nv))
_, lab = connected_components(G, directed=False)
sizes = np.bincount(lab)
keep = sizes[lab] >= MIN_SIZE
newid = np.full(nv, -1, dtype=np.int64)
newid[keep] = np.arange(int(keep.sum()))

new_faces = []
for f in faces:
    if keep[f[1]] and keep[f[2]] and keep[f[3]]:
        new_faces.append(f"3 {newid[f[1]]} {newid[f[2]]} {newid[f[3]]}")

header = []
for l in lines[:hi + 1]:
    if l.startswith("element vertex"):
        header.append(f"element vertex {int(keep.sum())}")
    elif l.startswith("element face"):
        header.append(f"element face {len(new_faces)}")
    else:
        header.append(l)
with open(DST, "w", encoding="utf-8") as f:
    f.write("\n".join(header) + "\n")
    f.write("\n".join(vlines[i] for i in np.nonzero(keep)[0]) + "\n")
    f.write("\n".join(new_faces) + "\n")
print(f"清理: {nv} -> {int(keep.sum())} 顶点, {nf} -> {len(new_faces)} 面, "
      f"保留 {int((sizes >= MIN_SIZE).sum())} 个连通块 (>= {MIN_SIZE})")

verts = np.array([[float(x) for x in l.split()[:3]] for l in vlines])[keep]
write_viewer_html(VIEW,
                  [{"points": downsample(verts, 60000), "color": "#cfd8e3", "size": 1.2}],
                  title="内镜重建 · 去碎片版 (run_real5)",
                  stats=(f"前 100 帧 · b=0 恢复纵深 · trunc=12 体素 · "
                         f"已剔除 <{MIN_SIZE} 顶点的孤立碎片"))
print(f"已写出 {DST}\n       {VIEW}")
