"""跑真实数据(数据集3): OneSLAM 位姿(带帧号) + DAv2 深度 -> PLY 网格.

两条路线:
  A) 有可用的稀疏地图点 -> 逐帧尺度对齐(精确)
  B) 没有 -> 全局尺度降级: Z = a/r, a 由相机轨迹长度定标(近似, 形状对、比例不可信)
"""
from cli_paths import parse_paths
P = parse_paths('run real3')

import os
import sys
import numpy as np

sys.path.insert(0, str(P.work_dir))

from endoscope3d.core import CameraModel, FrameData
from endoscope3d.io_utils import load_points, _tum_row_to_T, _read_image, _read_depth
from endoscope3d.pipeline import Pipeline, PipelineConfig, gray_of
from endoscope3d.tsdf import TSDFConfig
from endoscope3d.mask import EndoscopeMasker

ROOT = str(P.data_root)
IMG_DIR = os.path.join(ROOT, "data", "3", "image")
DEP_DIR = os.path.join(ROOT, "outputs", "3_npy")
POSES = os.path.join(ROOT, "data", "poses_pred.txt")
POINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "oneslam_2out", "map_points_filt.npy")  # 2_output/points.pickle 提取
OUT = str(P.out_dir or P.work_dir / "out_real3")


def log(msg):
    print(msg, flush=True)


# ---- 1) 位姿: 按帧号解析 ----
poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], dtype=np.float64))
log(f"位姿 {len(poses)} 帧, 帧号 {min(poses)}..{max(poses)}")

frames = []
for idx in sorted(poses):
    img_p = os.path.join(IMG_DIR, f"{idx:08d}.jpg")
    dep_p = os.path.join(DEP_DIR, f"{idx:08d}_depth.npy")
    if not (os.path.exists(img_p) and os.path.exists(dep_p)):
        continue
    fr = FrameData(index=idx)
    fr.image = _read_image(img_p)
    fr.depth_raw = _read_depth(dep_p)
    fr.T_c2w = poses[idx]
    frames.append(fr)
log(f"可用 {len(frames)} 帧")

H, W = frames[0].image.shape[:2]
FX = W * 0.52
cam = CameraModel(width=W, height=H, fx=FX, fy=FX, cx=W / 2.0, cy=H / 2.0)
log(f"[warn] 无标定, 近似内参 fx=fy={FX:.0f}")

# ---- 2) 尝试逐帧对齐(路线 A) ----
cfg = PipelineConfig(out_dir=OUT)
cfg.dump_every = 10
cfg.align.min_samples = 30
pts = None
try:
    pts = load_points(POINTS, max_points=300000)
except Exception as e:
    log(f"稀疏点读取失败: {e}")

pipe = Pipeline(frames, pts, cam, cfg, log_fn=log)
pipe.run_mask()
aligned = False
if pts is not None:
    try:
        pipe.run_align()
        n_ok = sum(1 for f in pipe.frames if f.fit_ok)
        aligned = n_ok > 0
        log(f"路线 A(逐帧对齐): {n_ok}/{len(pipe.frames)} 帧成功")
    except RuntimeError as e:
        log(f"路线 A 失败: {e}")

# ---- 3) 路线 B: 全局尺度降级 ----
if not aligned:
    log("== 降级: 用全局尺度 (Z = a/r, a 由轨迹长度定标) ==")
    # 轨迹长度作为尺度锚: 让"场景中位深度"等于"相机走过的总路程"
    ts = np.array([fr.T_c2w[:3, 3] for fr in pipe.frames])
    L = float(np.sum(np.linalg.norm(np.diff(ts, axis=0), axis=1)))
    log(f"相机轨迹总长 {L:.4f} (SLAM 单位) -> 场景中位深度定标为 {L:.4f}")
    r_meds = []
    for fr in pipe.frames:
        r = fr.depth_raw[fr.mask & np.isfinite(fr.depth_raw)]
        r_meds.append(np.median(r))
    r_med = float(np.median(r_meds))
    a = L * r_med
    for fr in pipe.frames:
        d = np.full_like(fr.depth_raw, np.nan)
        m = fr.mask & np.isfinite(fr.depth_raw) & (fr.depth_raw > 1e-6)
        d[m] = a / fr.depth_raw[m]
        fr.depth_calib = d
        fr.a, fr.b = a, 0.0
        fr.fit_ok = True
        fr.fit_info = {"model": "global_disparity", "n_samples": int(m.sum()),
                       "n_inliers": 0, "residual": float("nan"),
                       "note": "全局尺度降级(无稀疏点)"}
    log(f"全局 a={a:.4f} (r 中位 {r_med:.2f})")

# ---- 4) 定体素尺寸并融合 ----
d_all = np.concatenate([fr.depth_calib[np.isfinite(fr.depth_calib)]
                        for fr in pipe.frames if fr.depth_calib is not None])
med_z = float(np.median(d_all))
span = float(np.percentile(d_all, 95) - np.percentile(d_all, 5))
voxel = max(med_z / 250.0, span / 120.0)
log(f"校准深度: 中位 {med_z:.4f}, P5~P95 跨度 {span:.4f} -> 体素 {voxel:.5f}")

cfg.tsdf = TSDFConfig(voxel_size=voxel, trunc_voxels=4.0, block_size=8)
pipe.cfg = cfg
pipe.run_fusion()
res = pipe.finish()

log("")
log("=== 逐帧质量表 ===")
log(res.quality_table())
log("")
for name, path in res.files.items():
    log(f"  {name:<22} {path}")
