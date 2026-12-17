"""跨帧一致性定标: 搜索全局深度语义与 (a, b).

原理: 对相邻两个有位姿的帧 i, j:
  用候选模型把帧 i 的 DAv2 值 r 反演成深度 z -> 反投影成 3D 点
  -> 用相对位姿变换到帧 j -> 投影回帧 j 像素, 读该像素的 r, 再反演成 z'
  如果 (a, b, 语义) 正确, 同一表面在两帧里算出的深度应当一致。
  损失 = 全部配对的 |z - z'| 中位数。
在 log 网格上搜 a、b, 同时测试 c2w/w2c 两种位姿方向。
"""
from cli_paths import parse_paths
P = parse_paths('calib scale')

import os
import sys
import numpy as np

sys.path.insert(0, str(P.work_dir))

from endoscope3d.core import CameraModel, to_world, inv_pose
from endoscope3d.io_utils import _tum_row_to_T, _read_image, _read_depth
from endoscope3d.pipeline import gray_of
from endoscope3d.mask import EndoscopeMasker, sdf_image

ROOT = str(P.data_root)
IMG_DIR = os.path.join(ROOT, "data", "3", "image")
DEP_DIR = os.path.join(ROOT, "outputs", "3_npy")
POSES = os.path.join(ROOT, "data", "3", "poses_pred.txt")
CALIB = str(P.oneslam_dir / "calibration.json")
STRIDE = 8          # 像素采样步长


def log(msg):
    print(msg, flush=True)


poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], dtype=np.float64))

import json
with open(CALIB) as f:
    c = json.load(f)["intrinsics"]
cam = CameraModel(width=1920, height=1080, fx=c["fx"], fy=c["fy"],
                  cx=c["cx"], cy=c["cy"])
log(f"内参 fx={c['fx']:.2f} fy={c['fy']:.2f} cx={c['cx']:.2f} cy={c['cy']:.2f}")

masker = EndoscopeMasker()
frames = {}
for idx in sorted(poses):
    img = _read_image(os.path.join(IMG_DIR, f"{idx:08d}.jpg"))
    d = _read_depth(os.path.join(DEP_DIR, f"{idx:08d}_depth.npy"))
    m, fit = masker(gray_of(img))
    frames[idx] = (d, m, fit, poses[idx])

idxs = sorted(frames)
pairs = [(a, b) for a, b in zip(idxs[:-1], idxs[1:])]
log(f"相邻位姿帧对 {len(pairs)} 个")

H, W = 1080, 1920
vv, uu = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
uu = uu.reshape(-1).astype(float)
vv = vv.reshape(-1).astype(float)
rays = cam.unproject(uu, vv, np.ones_like(uu))          # (N,3) 相机系方向, z=1


def depth_from_r(r, a, b, model):
    if model == "disparity":
        den = r - b
        return np.where(np.abs(den) > 1e-6, a / den, np.nan)
    if model == "depth":
        return a * r + b
    if model == "log_depth":
        return np.exp((r - b) / a)
    raise ValueError(model)


def pair_loss(d_i, m_i, fit_i, T_i, d_j, m_j, fit_j, T_j, conv, a, b, model):
    sdf_i = sdf_image((H, W), fit_i) if fit_i is not None else None
    m_i2 = m_i if sdf_i is None else (m_i & (sdf_i > 6.0))
    r_i = d_i[vv.astype(int), uu.astype(int)]
    ok = m_i2[vv.astype(int), uu.astype(int)] & np.isfinite(r_i)
    if ok.sum() < 100:
        return np.inf
    z = depth_from_r(r_i[ok], a, b, model)
    Xc = rays[ok] * z[:, None]                          # 帧 i 相机系
    if conv == "c2w":
        Xw = to_world(Xc, T_i)
        T_jc = inv_pose(T_j)
    else:  # 给的位姿其实是 w2c
        Xw = Xc @ T_i[:3, :3] + T_i[:3, 3]              # w2c 的逆 = c2w
        T_jc = T_j
    Xj = Xw @ T_jc[:3, :3].T + T_jc[:3, 3]
    zj = Xj[:, 2]
    front = zj > 1e-6
    if front.sum() < 100:
        return np.inf
    uj = Xj[front, 0] / zj[front] * cam.fx + cam.cx
    vj = Xj[front, 1] / zj[front] * cam.fy + cam.cy
    inb = (uj >= 0) & (uj < W - 1) & (vj >= 0) & (vj < H - 1)
    if inb.sum() < 100:
        return np.inf
    ui2 = uj[inb].astype(int)
    vi2 = vj[inb].astype(int)
    good = np.isfinite(d_j[vi2, ui2]) & m_j[vi2, ui2]
    if good.sum() < 100:
        return np.inf
    r_j = d_j[vi2[good], ui2[good]]
    z_pred = depth_from_r(r_j, a, b, model)
    z_true = zj[front][inb][good]
    diff = np.abs(z_pred - z_true)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 100:
        return np.inf
    return float(np.median(diff)) / max(np.median(z_true), 1e-9)


# ---- 粗搜 ----
models = ["disparity", "depth", "log_depth"]
convs = ["c2w", "w2c"]
best = None
sub = pairs[::5]           # 粗搜用 1/5 的帧对
for model in models:
    for conv in convs:
        for a in np.geomspace(0.05, 50, 25):
            for b in ([0.0] if model != "disparity" else np.linspace(-60, 60, 13)):
                losses = []
                for i, j in sub:
                    d_i, m_i, f_i, T_i = frames[i]
                    d_j, m_j, f_j, T_j = frames[j]
                    losses.append(pair_loss(d_i, m_i, f_i, T_i, d_j, m_j, f_j, T_j,
                                            conv, a, b, model))
                L = float(np.median(losses))
                if best is None or L < best[0]:
                    best = (L, model, conv, a, b)
                    log(f"  新最优: loss={L:.4f} model={model} conv={conv} a={a:.4f} b={b:.3f}")
L, model, conv, a, b = best
log(f"粗搜最优: {model} / {conv} / a={a:.4f} b={b:.3f} / 相对损失 {L:.4f}")

# ---- 细搜 ----
ga = np.geomspace(a * 0.5, a * 2, 15)
gb = np.linspace(b - 10, b + 10, 9) if model == "disparity" else [b]
for a2 in ga:
    for b2 in gb:
        losses = [pair_loss(frames[i][0], frames[i][1], frames[i][2], frames[i][3],
                            frames[j][0], frames[j][1], frames[j][2], frames[j][3],
                            conv, a2, b2, model) for i, j in pairs]
        L2 = float(np.median(losses))
        if L2 < L:
            L, a, b = L2, a2, b2
log(f"细搜最优: a={a:.5f} b={b:.4f} 相对损失 {L:.4f}")

# 位姿方向确定后, 把所有位姿转成标准 c2w
if conv == "w2c":
    log("位姿是 w2c, 全部转成 c2w")
    for k in frames:
        T = frames[k][3]
        Ti = np.eye(4)
        Ti[:3, :3] = T[:3, :3].T
        Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
        frames[k] = (frames[k][0], frames[k][1], frames[k][2], Ti)

np.savez(str(P.oneslam_dir / "global_align.npz"),
         model=model, conv=conv, a=a, b=b, loss=L)
log("已保存 oneslam_2out/global_align.npz")
