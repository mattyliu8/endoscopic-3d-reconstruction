"""评估窗口自归一化的效果（不重跑 TSDF）。

三个量化指标，三种深度方案横向对比（同一套位姿/内参/采样点，公平）：
  global : run_real5 的 z = a/r                (不校正刻度)
  w1     : 每帧减去本帧中位数、除本帧 IQR     (上轮"各归各的"方案)
  w7     : 减/除 7 帧滑动中值共识             (run_real6 采用的窗口方案)

指标 1 跨帧深度一致性: 帧 i 的点按深度反投影 -> 位姿变换到帧 j -> 投影回帧 j
        读该处深度, 相对误差中位数。越低 = 同一表面在不同帧报得越一致。
指标 2 刻度离散度: 各帧深度中位数 / IQR 的帧间 std。越低 = 刻度越统一。
指标 3 结构保留度: 帧内 P5~P95 深度跨度 / 中位深度。防止"恒定深度"假最优
        (恒定深度会让指标 1 虚低, 必须一起看)。

另: 对比 out_real5 / out_real6 网格连通性, 并生成 out_real6 去碎片版 + viewer。
"""
from cli_paths import parse_paths
P = parse_paths('evaluate real6')

import os
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from endoscope3d.core import CameraModel, to_world, to_camera
from endoscope3d.io_utils import _tum_row_to_T
from endoscope3d.viz import write_viewer_html, downsample

ROOT = str(P.data_root)
DEP_DIR = os.path.join(ROOT, "outputs", "3_npy")
POSES = os.path.join(ROOT, "data", "poses_full.txt")
HERE = str(P.work_dir)
CALIB = os.path.join(HERE, "oneslam_2out", "calibration.json")
N = 100
TARGET_MED_Z = 1.25
WIN = 7
RATIO_CLIP = (0.4, 2.5)
R_CLIP = (0.35, 2.0)
GAP = 4          # 跨帧间隔: 避开"相邻帧基线太短、视差不足"的坑
STRIDE = 8       # 采样网格


def log(s):
    print(s, flush=True)


def slide_median(x, w):
    half = w // 2
    xp = np.pad(x, (half, half), mode="edge")
    return np.array([np.median(xp[i:i + w]) for i in range(len(x))])


# ---- 数据 ----
poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], float))

with open(CALIB) as f:
    c = json.load(f)["intrinsics"]
cam = CameraModel(width=1920, height=1080, fx=c["fx"], fy=c["fy"],
                  cx=c["cx"], cy=c["cy"])

raws, masks = [], []
for i in range(1, N + 1):
    r = np.load(os.path.join(DEP_DIR, f"{i:08d}_depth.npy"))
    raws.append(r)
    masks.append(np.isfinite(r) & (r > 0))
log(f"读入 {len(raws)} 帧, 有效区占比 {np.mean([m.mean() for m in masks]):.3f}")

vals = [r[m] for r, m in zip(raws, masks)]
med_i = np.array([np.median(v) for v in vals])
scale_i = np.array([np.percentile(v, 75) - np.percentile(v, 25) for v in vals])
R0 = float(np.median(np.concatenate(vals)))
S0 = float(np.median(scale_i))
a = TARGET_MED_Z * R0
med_w = slide_median(med_i, WIN)
scale_w = slide_median(scale_i, WIN)
ratio_w = np.clip(S0 / np.maximum(scale_w, 1e-6), *RATIO_CLIP)
lo, hi = R_CLIP[0] * R0, R_CLIP[1] * R0
log(f"R0={R0:.2f} S0={S0:.2f} a={a:.4f}  (WIN={WIN}, GAP={GAP})")
log("")


def make_depths(mode):
    out = []
    for k, r in enumerate(raws):
        if mode == "global":
            r_al = r
        elif mode == "w1":
            rr = np.clip(S0 / max(scale_i[k], 1e-6), *RATIO_CLIP)
            r_al = np.clip(R0 + (r - med_i[k]) * rr, lo, hi)
        else:
            r_al = np.clip(R0 + (r - med_w[k]) * ratio_w[k], lo, hi)
        z = a / r_al
        z[~masks[k]] = np.nan
        z[~np.isfinite(z)] = np.nan
        z[z <= 0] = np.nan
        out.append(z)
    return out


def metrics(tag, depths):
    # 指标 2: 刻度离散
    m = np.array([np.nanmedian(z) for z in depths])
    s = np.array([np.nanpercentile(z, 75) - np.nanpercentile(z, 25) for z in depths])
    # 指标 3: 结构保留 (帧内跨度/中位, 取各帧中位)
    struct = np.nanmedian([(np.nanpercentile(z, 95) - np.nanpercentile(z, 5))
                           / max(np.nanmedian(z), 1e-9) for z in depths])
    # 指标 1: 跨帧一致性
    uu = np.arange(0, 1920, STRIDE)
    vv = np.arange(0, 1080, STRIDE)
    U, V = np.meshgrid(uu, vv)
    U = U.ravel().astype(float)
    V = V.ravel().astype(float)
    rel = []
    for i in range(0, N - GAP, 4):
        j = i + GAP
        zi = depths[i][V.astype(int), U.astype(int)]
        ok = masks[i][V.astype(int), U.astype(int)] & np.isfinite(zi) & (zi > 0)
        if ok.sum() < 200:
            continue
        ui, vi, z = U[ok], V[ok], zi[ok]
        Pc = cam.unproject(ui, vi, z)
        Pw = to_world(Pc, poses[i + 1])
        Pcj = to_camera(Pw, poses[j + 1])
        uj, vj, zj = cam.project_camera(Pcj)
        iu = np.rint(uj).astype(int)
        iv = np.rint(vj).astype(int)
        good = (iu >= 0) & (iu < 1920) & (iv >= 0) & (iv < 1080) & (zj > 0)
        if good.sum() < 100:
            continue
        iu2, iv2, zj2 = iu[good], iv[good], zj[good]
        zo = depths[j][iv2, iu2]
        g = np.isfinite(zo) & (zo > 0)
        if g.sum() < 100:
            continue
        rel.append(np.median(np.abs(zj2[g] - zo[g]) / np.maximum(zo[g], 1e-9)))
    log(f"[{tag}]")
    log(f"  跨帧相对深度误差中位 = {np.median(rel):.4f}  (帧对 {len(rel)} 个)")
    log(f"  各帧深度中位数 std   = {m.std():.4f}   IQR std = {s.std():.4f}")
    log(f"  帧内结构 P5~P95/中位 = {struct:.4f}  (不能塌成 0)")
    log("")
    return float(np.median(rel)), float(m.std()), float(struct)


log("=== 三种深度方案横向对比 ===")
res = {}
for mode in ("global", "w1", "w7"):
    res[mode] = metrics(mode, make_depths(mode))

log("=== 结论 ===")
g, w1, w7 = res["global"], res["w1"], res["w7"]
log(f"  一致性(越低越好): global {g[0]:.4f} -> w1 {w1[0]:.4f} -> w7 {w7[0]:.4f}")
log(f"  刻度离散(越低越好): global {g[1]:.4f} -> w1 {w1[1]:.4f} -> w7 {w7[1]:.4f}")
log(f"  结构保留(应接近): global {g[2]:.4f} -> w1 {w1[2]:.4f} -> w7 {w7[2]:.4f}")
improvement = (g[0] - w7[0]) / max(g[0], 1e-9) * 100
log(f"  w7 相对 global 的一致性改善 = {improvement:+.1f}%")


# ---- 网格连通性对比 ----
def read_ply_faces(path):
    lines = open(path, "r", encoding="utf-8", errors="ignore").read().splitlines()
    nv = nf = 0
    hi_ = lines.index("end_header")
    for l in lines[:hi_]:
        if l.startswith("element vertex"):
            nv = int(l.split()[-1])
        elif l.startswith("element face"):
            nf = int(l.split()[-1])
    faces = []
    for l in lines[hi_ + 1 + nv: hi_ + 1 + nv + nf]:
        p = l.split()
        if len(p) >= 4 and p[0] == "3":
            faces.append([int(p[1]), int(p[2]), int(p[3])])
    return np.asarray(faces, dtype=np.int64), nv


def conn(tag, path):
    F, nv = read_ply_faces(path)
    a_, b_, c_ = F[:, 0], F[:, 1], F[:, 2]
    rows = np.concatenate([a_, b_, c_])
    cols = np.concatenate([b_, c_, a_])
    G = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(nv, nv))
    ncomp, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    big = sizes[sizes >= 100]
    log(f"{tag}: 顶点 {nv} 面 {len(F)} | 最大块 {sizes.max()/nv*100:.1f}% | "
        f"<100顶点碎片顶点占比 {(nv-big.sum())/nv*100:.1f}% | 连通块 {ncomp}")
    return sizes.max() / nv


log("")
log("=== 网格连通性 ===")
for tag, p in [("out_real5", os.path.join(HERE, "out_real5", "reconstruction.ply")),
               ("out_real6 (W=7)", os.path.join(HERE, "out_real6", "reconstruction.ply")),
               ("out_real7 (W=1)", os.path.join(HERE, "out_real7", "reconstruction.ply"))]:
    if os.path.exists(p):
        conn(tag, p)
    else:
        log(f"{tag}: 不存在 {p}")

# ---- 各版去碎片版 + viewer ----
MIN_SIZE = 500


def make_clean(outdir, title, note):
    SRC = os.path.join(outdir, "reconstruction.ply")
    if not os.path.exists(SRC):
        log(f"make_clean 跳过(不存在): {SRC}")
        return
    DST = os.path.join(outdir, "reconstruction_clean.ply")
    VIEW = os.path.join(outdir, "viewer_clean.html")
    lines = open(SRC, "r", encoding="utf-8", errors="ignore").read().splitlines()
    hi_ = lines.index("end_header")
    nv = nf = 0
    for l in lines[:hi_]:
        if l.startswith("element vertex"):
            nv = int(l.split()[-1])
        elif l.startswith("element face"):
            nf = int(l.split()[-1])
    vlines = lines[hi_ + 1: hi_ + 1 + nv]
    flines = lines[hi_ + 1 + nv: hi_ + 1 + nv + nf]
    faces = np.array([[int(x) for x in l.split()[:4]] for l in flines], dtype=np.int64)
    a_, b_, c_ = faces[:, 1], faces[:, 2], faces[:, 3]
    grow = np.concatenate([a_, b_, c_])
    gcol = np.concatenate([b_, c_, a_])
    G = coo_matrix((np.ones(len(grow), np.uint8), (grow, gcol)), shape=(nv, nv))
    _, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    keep = sizes[lab] >= MIN_SIZE
    newid = np.full(nv, -1, dtype=np.int64)
    newid[keep] = np.arange(int(keep.sum()))
    new_faces = [f"3 {newid[f[1]]} {newid[f[2]]} {newid[f[3]]}" for f in faces
                 if keep[f[1]] and keep[f[2]] and keep[f[3]]]
    header = []
    for l in lines[:hi_ + 1]:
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
    verts = np.array([[float(x) for x in l.split()[:3]] for l in vlines])[keep]
    write_viewer_html(VIEW,
                      [{"points": downsample(verts, 60000), "color": "#cfd8e3", "size": 1.2}],
                      title=title, stats=note)
    log(f"clean {os.path.basename(outdir)}: {nv} -> {int(keep.sum())} 顶点, "
        f"保留 {(sizes >= MIN_SIZE).sum()} 块")
    log(f"  已写出 {VIEW}")


for _d, _t, _n in [
        ("out_real6", "内镜重建 · W=7 窗口自归一化 (run_real6)",
         "前 100 帧 · W=7 窗口共识刻度 · 体素与 run_real5 相同 · 已剔除 <500 顶点碎片"),
        ("out_real7", "内镜重建 · W=1 逐帧自归一化 (run_real7)",
         "前 100 帧 · 逐帧用本帧中位数/IQR · 体素与 run_real5 相同 · 已剔除 <500 顶点碎片")]:
    make_clean(os.path.join(HERE, _d), _t, _n)
