"""统一评估: 五版重建的规模 + 连通性 (论文第 4 章表格的数据源)。

指标口径:
  - 最大连通块顶点占比  -> 主体是否连成一片 (越高越好)
  - <100 顶点碎片顶点占比 -> 盐粒状碎屑有多少 (越低越好)
  - 连通块总数
输出: eval8_log.txt, 同时写 results_table.md
"""
from cli_paths import parse_paths
P = parse_paths('eval8')

import os
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = str(P.work_dir)

CASES = [
    ("R1", "out_real4", "55 frames, interpolated poses, b=-225, trunc=4"),
    ("R2", "out_real5", "100 frames, interpolated poses, b=0, trunc=12"),
    ("R3", "out_real6", "100 frames, interpolated poses, b=0, window-norm (W=7)"),
    ("R4", "out_real7", "100 frames, interpolated poses, b=0, per-frame norm (W=1)"),
    ("R5", "out_real8", "100 frames, PnP poses, b=0, trunc=8, thr=0.6, mask-4%"),
    ("R6", "out_real9", "100 frames, PnP poses, b=0, trunc=12, thr=0.4 (pose-only ablation)"),
]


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
    V = np.empty((nv, 3), dtype=np.float64)
    for i, ln in enumerate(lines[start: start + nv]):
        p = ln.split()
        V[i] = (float(p[0]), float(p[1]), float(p[2]))
    F = np.empty((nf, 3), dtype=np.int64)
    for i, ln in enumerate(lines[start + nv: start + nv + nf]):
        p = ln.split()
        F[i] = (int(p[1]), int(p[2]), int(p[3]))
    return V, F


def connectivity(nv, F):
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    rows = np.concatenate([a, b, c, a, c, b])
    cols = np.concatenate([b, c, a, c, b, a])
    G = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                   shape=(nv, nv))
    ncomp, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    sizes = sizes[sizes > 0]
    big = sizes[sizes >= 100]
    frag_ratio = (nv - big.sum()) / nv
    return ncomp, sizes.max() / nv, frag_ratio


rows = []
for tag, sub, desc in CASES:
    p = os.path.join(HERE, sub, "reconstruction.ply")
    if not os.path.exists(p):
        print(f"{tag}: MISSING {p}")
        continue
    V, F = read_ply(p)
    nv = len(V)
    ncomp, big_ratio, frag_ratio = connectivity(nv, F)
    # 包围盒对角线, 看尺度是否自洽
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    rows.append(dict(tag=tag, sub=sub, desc=desc, nv=nv, nf=len(F),
                     ncomp=ncomp, big=big_ratio, frag=frag_ratio, diag=diag))
    print(f"[{tag}] {sub}: 顶点 {nv} 面 {len(F)} | 最大块 {big_ratio*100:.1f}% | "
          f"碎片占比 {frag_ratio*100:.1f}% | 连通块 {ncomp} | 包围盒对角 {diag:.2f}")

print()
hdr = f"{'ver':>4} {'vertices':>9} {'faces':>9} {'largest':>8} {'frag%':>7} {'comps':>7}"
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r['tag']:>4} {r['nv']:>9d} {r['nf']:>9d} "
          f"{r['big']*100:>7.1f}% {r['frag']*100:>6.1f}% {r['ncomp']:>7d}")

out = os.path.join(HERE, "results_table.md")
with open(out, "w", encoding="utf-8") as f:
    f.write("# Reconstruction variants: quantitative comparison\n\n")
    f.write("All variants: 1920x1080, 100 frames (or 55 for R1), true intrinsics "
            "(fx=733.42, fy=733.63, cx=944.95, cy=473.76), TSDF + marching cubes.\n\n")
    f.write("| ID | Depth rescaling | Poses | Fusion params | Vertices | Faces | "
            "Largest CC | Frag. vertices | Components |\n")
    f.write("|---|---|---|---|---|---|---|---|---|\n")
    meta = {
        "R1": ("$z=500/(r+225)$, 55 fr", "interp. (55)", "trunc=4, thr=1.0, stride=1"),
        "R2": ("$z=a/r$ (global)", "interp.", "trunc=12, thr=0.4, stride=3"),
        "R3": ("window norm, W=7", "interp.", "trunc=12, thr=0.4, stride=3"),
        "R4": ("per-frame norm, W=1", "interp.", "trunc=12, thr=0.4, stride=3"),
        "R5": ("$z=a/r$ (global)", "PnP", "trunc=8, thr=0.6, stride=3, mask$-$4\\%"),
        "R6": ("$z=a/r$ (global)", "PnP", "trunc=12, thr=0.4, stride=3 (pose-only)"),
    }
    for r in rows:
        d, p_, fp = meta[r["tag"]]
        f.write(f"| {r['tag']} | {d} | {p_} | {fp} | {r['nv']:,} | {r['nf']:,} | "
                f"{r['big']*100:.1f}\\% | {r['frag']*100:.1f}\\% | {r['ncomp']:,} |\n")
print(f"\nwrote {out}")
