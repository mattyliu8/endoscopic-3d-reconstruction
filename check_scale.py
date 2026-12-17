"""检查位姿平移尺度与定标深度的自洽性, 并生成定标后的深度图。"""
from cli_paths import parse_paths
P = parse_paths('check scale')

import os, sys, json
import numpy as np
sys.path.insert(0, str(P.work_dir))

ROOT = str(P.data_root)
POSES = os.path.join(ROOT, "data", "3", "poses_pred.txt")
from endoscope3d.io_utils import _tum_row_to_T

poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], dtype=np.float64))

idxs = sorted(poses)
Ts = [poses[i] for i in idxs]
# 相邻帧相对平移（假定位姿是 c2w）
disp = []
for a, b in zip(Ts[:-1], Ts[1:]):
    rel = np.linalg.inv(a) @ b
    disp.append(np.linalg.norm(rel[:3, 3]))
disp = np.array(disp)
print("c2w 假设: 相邻帧平移 中位=%.6f 总长=%.4f" % (np.median(disp), disp.sum()))

al = np.load(str(P.oneslam_dir / "global_align.npz"))
print("定标结果:", dict(al))

# 读几个深度图看 r 范围
from endoscope3d.io_utils import _read_depth
for idx in idxs[:3]:
    d = _read_depth(os.path.join(ROOT, "outputs", "3_npy", f"{idx:08d}_depth.npy"))
    ok = np.isfinite(d)
    print(f"帧{idx}: r 范围 {np.nanmin(d):.1f}~{np.nanmax(d):.1f} 中位 {np.nanmedian(d):.1f}")
    z = al["a"] * d[ok] + al["b"]
    print(f"  depth 模型 z: {z.min():.3f}~{z.max():.3f} 中位 {np.median(z):.3f}")

# 一致性: 视差像素量级 fx*T/z
t = np.median(disp)
for zmed in [0.06, 1.0, np.nan]:
    pass
print(f"\n若深度中位 ~5-14 (a*r): 视差 = fx*T/z = {733.4*t/10:.4f} px (几乎为零)")
print(f"若深度中位 ~0.1: 视差 = {733.4*t/0.1:.2f} px")
