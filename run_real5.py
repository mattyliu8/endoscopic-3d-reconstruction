"""三步改进版重建（run_real5）。保留 run_real4.py 原样，便于新旧对比。

相对 run_real4.py 的改动：
  1) 位姿: 用 data/poses_full.txt（插值补齐的 220 帧），只取连续前 N_FRAMES 帧
  2) 深度: 改成纯视差 z = a/r (b=0)，恢复帧内纵深；a 由"中位深度不变"反推
  3) 融合: 截断带 4→12 体素、提面权重阈值 1.0→0.4、像素网格抽样加速
输出目录: out_real5/
"""
from cli_paths import parse_paths
P = parse_paths('run real5')

import os
import sys
import json
import numpy as np

sys.path.insert(0, str(P.work_dir))

from endoscope3d.core import CameraModel, FrameData
from endoscope3d.io_utils import _tum_row_to_T, _read_image, _read_depth
from endoscope3d.pipeline import Pipeline, PipelineConfig
from endoscope3d.tsdf import TSDFConfig

ROOT = str(P.data_root)
IMG_DIR = os.path.join(ROOT, "data", "3", "image")
DEP_DIR = os.path.join(ROOT, "outputs", "3_npy")
POSES = os.path.join(ROOT, "data", "poses_full.txt")          # 改动 1
HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "oneslam_2out", "calibration.json")
OUT = str(P.out_dir or P.work_dir / "out_real5")

# ---------------- 可调参数 ----------------
N_FRAMES = 100          # 只取前 100 帧（帧号 1..100，连续）
TARGET_MED_Z = 1.25     # 保持中位深度与 run_real4 一致，只放开动态范围
TRUNC_VOXELS = 12.0     # 改动 3: 截断带 4 → 12 体素
WEIGHT_THRESHOLD = 0.4  # 改动 3: 提面权重阈值 1.0 → 0.4
PIXEL_STRIDE = 3        # 每 3x3 像素取 1 条射线，约 9 倍加速
# -----------------------------------------


def log(msg):
    print(msg, flush=True)


# ---- 1) 位姿: 按帧号解析, 只取连续前 100 帧 ----
poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], dtype=np.float64))

idxs = sorted(poses)[:N_FRAMES]
if idxs != list(range(1, N_FRAMES + 1)):
    raise RuntimeError(f"前 {N_FRAMES} 帧不连续: {idxs[:5]} ... {idxs[-5:]}")
log(f"位姿文件 {len(poses)} 行, 取连续前 {N_FRAMES} 帧: {idxs[0]}..{idxs[-1]}")

with open(CALIB) as f:
    c = json.load(f)["intrinsics"]
cam = CameraModel(width=1920, height=1080, fx=c["fx"], fy=c["fy"],
                  cx=c["cx"], cy=c["cy"])
log(f"内参 fx={c['fx']:.2f} fy={c['fy']:.2f} cx={c['cx']:.2f} cy={c['cy']:.2f}")

frames = []
for idx in idxs:
    ip = os.path.join(IMG_DIR, f"{idx:08d}.jpg")
    dp = os.path.join(DEP_DIR, f"{idx:08d}_depth.npy")
    if not (os.path.exists(ip) and os.path.exists(dp)):
        raise FileNotFoundError(f"帧 {idx} 缺图片或深度")
    fr = FrameData(index=idx)
    fr.image = _read_image(ip)
    fr.depth_raw = _read_depth(dp)
    fr.T_c2w = poses[idx]
    frames.append(fr)
log(f"可用 {len(frames)} 帧")

pipe = Pipeline(frames, np.zeros((0, 3)), cam,
                PipelineConfig(out_dir=OUT), log_fn=log)
pipe.run_mask()

# ---- 2) 深度换算: b=0 的纯视差 z = a/r ----
r_all = [fr.depth_raw[fr.mask & np.isfinite(fr.depth_raw)] for fr in pipe.frames]
r_med = float(np.median(np.concatenate(r_all)))
a = TARGET_MED_Z * r_med
b = 0.0
log(f"深度换算 z = {a:.4f}/r  (b=0, 原为 500/(r+225)); r 中位 {r_med:.2f}")

for fr in pipe.frames:
    z = a / fr.depth_raw
    dd = np.full_like(fr.depth_raw, np.nan)
    ok = fr.mask & np.isfinite(z) & (z > 1e-6)
    dd[ok] = z[ok]
    fr.depth_calib = dd
    fr.a, fr.b = a, b
    fr.fit_ok = True
    fr.fit_info = {"model": "global_disparity_b0", "n_samples": int(ok.sum()),
                   "n_inliers": 0, "residual": float("nan"),
                   "note": "b=0 恢复纵深; 位姿插值; 前100帧"}

d_all = np.concatenate([fr.depth_calib[np.isfinite(fr.depth_calib)]
                        for fr in pipe.frames])
med_z = float(np.median(d_all))
span = float(np.percentile(d_all, 95) - np.percentile(d_all, 5))
voxel = max(med_z / 100.0, span / 100.0)
log(f"深度: 中位 {med_z:.4f}, P5~P95 跨度 {span:.4f} (原 0.7124) -> 体素 {voxel:.5f}")

# ---- 3) 融合参数 ----
cfg = PipelineConfig(out_dir=OUT)
cfg.weight_threshold = WEIGHT_THRESHOLD
cfg.tsdf = TSDFConfig(voxel_size=voxel, trunc_voxels=TRUNC_VOXELS,
                      block_size=8, pixel_stride=PIXEL_STRIDE)
pipe.cfg = cfg
log(f"融合: trunc={TRUNC_VOXELS} 体素 ({TRUNC_VOXELS*voxel:.4f}), "
    f"权重阈值 {WEIGHT_THRESHOLD}, 像素步长 {PIXEL_STRIDE}")

pipe.run_fusion()
res = pipe.finish()
log("")
log("=== 逐帧质量表 ===")
log(res.quality_table())
log("")
for name, path in res.files.items():
    log(f"  {name}: {path}")
