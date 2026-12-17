"""验证 poses_full.txt 能否直接喂给 run_real4.py。"""
from cli_paths import parse_paths
P = parse_paths('verify interp')

import os, sys
import numpy as np
sys.path.insert(0, str(P.work_dir))
from endoscope3d.io_utils import _tum_row_to_T

DATA = str(P.data_root / "data")
IMG = os.path.join(DATA, "3", "image")
DEP = str(P.depth_dir)

def load(p):
    d = {}
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            q = line.split()
            d[int(round(float(q[0])))] = np.array(q[1:], dtype=np.float64)
    return d

orig = load(os.path.join(DATA, "poses_pred.txt"))
full = load(os.path.join(DATA, "poses_full.txt"))
print(f"原始位姿 {len(orig)} 帧, 帧号 {min(orig)}..{max(orig)}")
print(f"插值位姿 {len(full)} 帧, 帧号 {min(full)}..{max(full)}")

# 1) 原始帧号处数值是否保持
errs = [np.max(np.abs(full[k] - orig[k])) for k in orig]
print(f"原始 55 帧数值最大偏差: {max(errs):.2e}  (应 <= 1e-6, 只是写文件时四舍五入)")

# 2) 四元数单位性 + 旋转矩阵正交性
qn = [np.linalg.norm(v[3:]) for v in full.values()]
print(f"四元数模长范围: {min(qn):.6f} ~ {max(qn):.6f} (应为 1)")
Ts = [_tum_row_to_T(v) for v in full.values()]
orth = max(np.max(np.abs(T[:3,:3].T @ T[:3,:3] - np.eye(3))) for T in Ts)
print(f"旋转矩阵最大非正交误差: {orth:.2e}")

# 3) 220 帧对应的图片/深度是否都存在
missing = [k for k in full
           if not os.path.exists(os.path.join(IMG, f"{k:08d}.jpg"))
           or not os.path.exists(os.path.join(DEP, f"{k:08d}_depth.npy"))]
print(f"缺失图片或深度的帧: {len(missing)} 个 {missing[:5]}")

# 4) 相邻帧平移步长
def steps(d):
    ks = sorted(d)
    ts = np.array([d[k][:3] for k in ks])
    return np.linalg.norm(np.diff(ts, axis=0), axis=1)
s0, s1 = steps(orig), steps(full)
print(f"原 55 帧: 相邻平移中位 {np.median(s0):.6f}, 总长 {s0.sum():.4f}")
print(f"新 220 帧: 相邻平移中位 {np.median(s1):.6f}, 总长 {s1.sum():.4f}")
print(f"步长缩小倍数: {np.median(s0)/np.median(s1):.2f}x")

# 5) 尾部外推
for k in [216, 217, 218, 219, 220]:
    print(f"  帧{k}: t={np.round(full[k][:3],5)} q={np.round(full[k][3:],5)}")
