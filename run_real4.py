"""最终融合: 用跨帧一致性定标结果 (global_align.npz) 生成校准深度并融合 PLY。"""
from cli_paths import parse_paths
P = parse_paths('run real4')

import os, sys, json
import numpy as np
sys.path.insert(0, str(P.work_dir))

from endoscope3d.core import CameraModel, FrameData
from endoscope3d.io_utils import _tum_row_to_T, _read_image, _read_depth
from endoscope3d.pipeline import Pipeline, PipelineConfig, gray_of
from endoscope3d.tsdf import TSDFConfig
from endoscope3d.mask import EndoscopeMasker

ROOT = str(P.data_root)
IMG_DIR = os.path.join(ROOT, "data", "3", "image")
DEP_DIR = os.path.join(ROOT, "outputs", "3_npy")
POSES = os.path.join(ROOT, "data", "poses_pred.txt")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = str(P.out_dir or P.work_dir / "out_real4")

AL_PATH = os.path.join(HERE, "oneslam_2out", "global_align_manual.npz")
if os.path.exists(AL_PATH):
    al = np.load(AL_PATH)
else:
    al = np.load(os.path.join(HERE, "oneslam_2out", "global_align.npz"))
model = str(al["model"]); a = float(al["a"]); b = float(al["b"])
print(f"定标: model={model} a={a:.4f} b={b:.3f} loss={float(al['loss']):.4f}", flush=True)

def depth_from_r(r):
    if model == "disparity":
        den = r - b
        return np.where(np.abs(den) > 1e-6, a / den, np.nan)
    return a * r + b

# ---- 位姿: 按帧号解析; w2c 则转 c2w ----
poses = {}
with open(POSES, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses[int(round(float(p[0])))] = _tum_row_to_T(np.array(p[1:], dtype=np.float64))
if str(al["conv"]) == "w2c":
    print("位姿是 w2c -> 转成 c2w", flush=True)
    for k in poses:
        T = poses[k]
        Ti = np.eye(4)
        Ti[:3, :3] = T[:3, :3].T
        Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
        poses[k] = Ti

with open(os.path.join(HERE, "oneslam_2out", "calibration.json")) as f:
    c = json.load(f)["intrinsics"]
cam = CameraModel(width=1920, height=1080, fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"])
print(f"内参 fx={c['fx']:.2f} fy={c['fy']:.2f} cx={c['cx']:.2f} cy={c['cy']:.2f}", flush=True)

frames = []
masker = EndoscopeMasker()
for idx in sorted(poses):
    ip = os.path.join(IMG_DIR, f"{idx:08d}.jpg")
    dp = os.path.join(DEP_DIR, f"{idx:08d}_depth.npy")
    if not (os.path.exists(ip) and os.path.exists(dp)):
        continue
    fr = FrameData(index=idx)
    fr.image = _read_image(ip)
    fr.depth_raw = _read_depth(dp)
    fr.T_c2w = poses[idx]
    frames.append(fr)
print(f"可用 {len(frames)} 帧", flush=True)

pipe = Pipeline(frames, np.zeros((0, 3)), cam, PipelineConfig(out_dir=OUT), log_fn=lambda s: print(s, flush=True))
pipe.run_mask()

# ---- 校准深度 ----
d_all = []
for fr in pipe.frames:
    m = fr.mask & np.isfinite(fr.depth_raw)
    dd = np.full_like(fr.depth_raw, np.nan)
    z2 = depth_from_r(fr.depth_raw)
    ok = m & np.isfinite(z2) & (z2 > 1e-6)
    dd[ok] = z2[ok]
    fr.depth_calib = dd
    fr.a, fr.b = a, b
    fr.fit_ok = True
    fr.fit_info = {"model": f"global_{model}", "n_samples": int(m.sum()),
                   "n_inliers": 0, "residual": float("nan"), "note": "跨帧一致性定标"}
    d_all.append(dd[np.isfinite(dd)])
d_all = np.concatenate(d_all)
med_z = float(np.median(d_all))
span = float(np.percentile(d_all, 95) - np.percentile(d_all, 5))
voxel = max(med_z / 100.0, span / 50.0)
print(f"深度: 中位 {med_z:.4f} P5~P95 {span:.4f} -> 体素 {voxel:.5f}", flush=True)

cfg = PipelineConfig(out_dir=OUT)
cfg.tsdf = TSDFConfig(voxel_size=voxel, trunc_voxels=4.0, block_size=8)
pipe.cfg = cfg
pipe.run_fusion()
res = pipe.finish()
print(res.quality_table(), flush=True)
for name, path in res.files.items():
    print(f"  {name}: {path}", flush=True)
