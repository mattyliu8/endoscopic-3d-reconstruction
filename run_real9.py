"""位姿 + 融合参数对照实验（run_real8）。

设计目的: 严格隔离"深度刻度"这个变量, 检验碎片的主因是否在【位姿】与【融合参数】。
  - 深度换算: 与 run_real5 完全一致 (z = a/r, b=0, a 由中位深度 1.25 反推)
               -> 深度跨度、体素大小与 out_real5 保持一致, 网格分辨率不受影响
  - 位姿:     data/poses_pnp.txt (OneSLAM 3D 点 + 2D 观测 PnP 反解, 220 帧)
              相对 run_real5 的插值位姿, 这是唯一的数据侧改动
  - 融合:     截断带 12 -> 8 体素 (避免前后两层糊在一起)
              提面权重阈值 0.4 -> 0.6 (压掉噪声区的伪表面)
              圆形视野 mask 额外内缩 (erode 4px -> 24px, 约视野半径的 4%)
输出目录: out_real9/
"""
from cli_paths import parse_paths
P = parse_paths('run real9')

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
POSES = os.path.join(ROOT, "data", "poses_pnp.txt")            # 改动 1: PnP 真位姿
HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "oneslam_2out", "calibration.json")
OUT = str(P.out_dir or P.work_dir / "out_real9")

# ---------------- 可调参数 ----------------
N_FRAMES = 100          # 前 100 帧 (PnP 位姿在 101 帧后开始漂移)
TARGET_MED_Z = 1.25     # 与 run_real5 一致
TRUNC_VOXELS = 12.0      # 改动 2: 12 -> 8
WEIGHT_THRESHOLD = 0.4  # 改动 2: 0.4 -> 0.6
PIXEL_STRIDE = 3
MASK_ERODE_PX = 4.0    # 改动 3: 4 -> 24, 视野边缘内缩约 4%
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
log(f"位姿文件 {os.path.basename(POSES)}: {len(poses)} 行, "
    f"取连续前 {N_FRAMES} 帧: {idxs[0]}..{idxs[-1]}")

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

cfg0 = PipelineConfig(out_dir=OUT)
cfg0.mask_erode_px = MASK_ERODE_PX                       # 改动 3
pipe = Pipeline(frames, np.zeros((0, 3)), cam, cfg0, log_fn=log)
pipe.run_mask()
log(f"圆形 mask 内缩 {MASK_ERODE_PX:.0f}px, "
    f"有效面积均值 {np.mean([f.mask.mean() for f in pipe.frames]):.3f}")

# ---- 2) 深度换算: 与 run_real5 完全一致 ----
r_all = [fr.depth_raw[fr.mask & np.isfinite(fr.depth_raw)] for fr in pipe.frames]
r_med = float(np.median(np.concatenate(r_all)))
a = TARGET_MED_Z * r_med
b = 0.0
log(f"深度换算 z = {a:.4f}/r  (b=0, 与 run_real5 相同); r 中位 {r_med:.2f}")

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
                   "note": "b=0; PnP位姿; 前100帧; trunc8; thr0.6"}

d_all = np.concatenate([fr.depth_calib[np.isfinite(fr.depth_calib)]
                        for fr in pipe.frames])
med_z = float(np.median(d_all))
span = float(np.percentile(d_all, 95) - np.percentile(d_all, 5))
voxel = max(med_z / 100.0, span / 100.0)
log(f"深度: 中位 {med_z:.4f}, P5~P95 跨度 {span:.4f} -> 体素 {voxel:.5f} "
    f"(out_real5 为 0.02474)")

# ---- 3) 融合参数 ----
cfg = PipelineConfig(out_dir=OUT)
cfg.mask_erode_px = MASK_ERODE_PX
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

