"""改进版跨帧定标: 大基线帧对 + 扩大搜索范围。"""
from cli_paths import parse_paths
P = parse_paths('calib scale2')

import os, sys, json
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
STRIDE = 8
GAP = 5          # 帧对间隔: 帧序 i 与 i+GAP (更大的位姿基线)

poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], dtype=np.float64))

with open(CALIB) as f:
    c = json.load(f)["intrinsics"]
cam = CameraModel(width=1920, height=1080, fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"])
print(f"内参 fx={c['fx']:.2f} cy={c['cy']:.2f}", flush=True)

masker = EndoscopeMasker()
frames = {}
for idx in sorted(poses):
    img = _read_image(os.path.join(IMG_DIR, f"{idx:08d}.jpg"))
    d = _read_depth(os.path.join(DEP_DIR, f"{idx:08d}_depth.npy"))
    m, fit = masker(gray_of(img))
    frames[idx] = (d, m, fit, poses[idx])

idxs = sorted(frames)
pairs = [(idxs[k], idxs[k + GAP]) for k in range(len(idxs) - GAP)]
print(f"间隔{GAP}的帧对 {len(pairs)} 个", flush=True)

H, W = 1080, 1920
vv, uu = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
uu = uu.reshape(-1).astype(float); vv = vv.reshape(-1).astype(float)
rays = cam.unproject(uu, vv, np.ones_like(uu))


def depth_from_r(r, a, b, model):
    if model == "disparity":
        den = r - b
        return np.where(np.abs(den) > 1e-6, a / den, np.nan)
    if model == "depth":
        return a * r + b
    raise ValueError(model)


def pair_loss(fi, fj, conv, a, b, model):
    d_i, m_i, fit_i, T_i = frames[fi]
    d_j, m_j, fit_j, T_j = frames[fj]
    sdf_i = sdf_image((H, W), fit_i) if fit_i is not None else None
    m_i2 = m_i if sdf_i is None else (m_i & (sdf_i > 6.0))
    r_i = d_i[vv.astype(int), uu.astype(int)]
    ok = m_i2[vv.astype(int), uu.astype(int)] & np.isfinite(r_i)
    if ok.sum() < 100:
        return np.inf
    z = depth_from_r(r_i[ok], a, b, model)
    if not np.isfinite(z).all() or np.nanmedian(z) <= 0:
        return np.inf
    Xc = rays[ok] * z[:, None]
    if conv == "c2w":
        Xw = to_world(Xc, T_i)
        T_jc = inv_pose(T_j)
    else:
        Xw = Xc @ T_i[:3, :3] + T_i[:3, 3]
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
    ui2 = uj[inb].astype(int); vi2 = vj[inb].astype(int)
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


with np.errstate(all="ignore"):
    models = ["disparity", "depth"]
    convs = ["c2w", "w2c"]
    best = None
    sub = pairs[::3]
    for model in models:
        for conv in convs:
            if model == "disparity":
                grid_a = np.geomspace(0.05, 500, 30)
                grid_b = np.linspace(-300, 300, 25)
            else:
                grid_a = np.geomspace(0.005, 5, 30)
                grid_b = np.linspace(-50, 50, 11)
            for a in grid_a:
                for b in grid_b:
                    losses = [pair_loss(i, j, conv, a, b, model) for i, j in sub]
                    L = float(np.median(losses))
                    if best is None or L < best[0]:
                        best = (L, model, conv, a, b)
                        print(f"  新最优: loss={L:.4f} {model}/{conv} a={a:.4f} b={b:.2f}", flush=True)
    L, model, conv, a, b = best
    print(f"粗搜最优: {model}/{conv} a={a:.4f} b={b:.3f} 损失 {L:.4f}", flush=True)

    # 细搜
    ga = np.geomspace(a * 0.6, a * 1.7, 13)
    gb = np.linspace(b - 0.1 * (abs(b) + 10), b + 0.1 * (abs(b) + 10), 9) if model == "disparity" else np.linspace(b - 1, b + 1, 9)
    for a2 in ga:
        for b2 in gb:
            losses = [pair_loss(i, j, conv, a2, b2, model) for i, j in pairs]
            L2 = float(np.median(losses))
            if L2 < L:
                L, a, b = L2, a2, b2
    print(f"细搜最优: {model}/{conv} a={a:.5f} b={b:.4f} 损失 {L:.4f}", flush=True)

if conv == "w2c":
    print("位姿是 w2c, 转 c2w")
    for k in frames:
        T = frames[k][3]
        Ti = np.eye(4)
        Ti[:3, :3] = T[:3, :3].T
        Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
        frames[k] = (frames[k][0], frames[k][1], frames[k][2], Ti)

np.savez(str(P.oneslam_dir / "global_align.npz"),
         model=model, conv=conv, a=a, b=b, loss=L, gap=GAP)
print("已保存 global_align.npz", flush=True)
