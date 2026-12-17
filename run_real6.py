"""便宜版"窗口自归一化"检验 (run_real6)。

相对 run_real5.py, 只替换【第 2 段深度换算】; 其余全部保持一致以便控制变量:
  - 位姿 data/poses_full.txt (插值, 不换成 poses_pnp)
  - 前 100 帧 / TARGET_MED_Z=1.25 / TRUNC_VOXELS=12 / WEIGHT_THRESHOLD=0.4 / PIXEL_STRIDE=3
  - 体素写死 0.02474 (与 out_real5 日志一致), 避免深度跨度变化间接改变网格分辨率

深度换算改为: 每帧先按"邻域共识刻度"对齐, 再套统一的 z = a/r_aligned
  r_aligned = clip( R0 + (r - med_win) * ratio , 0.35*R0, 2.0*R0 )
  med_win   = 滑动中值(每帧 r 中位数序列, W=7)   <- 窗口优化, 不是各帧独立
  ratio     = clip( S0 / IQR_win, 0.4, 2.5 )      <- 同时对齐 offset 和 scale
输出: out_real6/
"""
from cli_paths import parse_paths
P = parse_paths('run real6')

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
POSES = os.path.join(ROOT, "data", "poses_full.txt")
HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, "oneslam_2out", "calibration.json")
OUT = str(P.out_dir or P.work_dir / "out_real6")

# ---------------- 可调参数 ----------------
N_FRAMES = 100
TARGET_MED_Z = 1.25
TRUNC_VOXELS = 12.0
WEIGHT_THRESHOLD = 0.4
PIXEL_STRIDE = 3
FIXED_VOXEL = 0.02474     # 与 out_real5 完全一致, 控制变量

WIN = 7                   # 滑动中值窗口(帧数, 奇数): 对应实测 10~20 帧相关长度
RATIO_CLIP = (0.4, 2.5)  # 每帧最多放大/压缩 2.5 倍, 防 IQR 极小的帧炸开
R_CLIP = (0.35, 2.0)     # r_aligned 相对 R0 的允许范围
# -----------------------------------------


def log(msg):
    print(msg, flush=True)


def slide_median(x, w):
    """对 1D 序列做滑动中值, 边界用 edge 填充。"""
    half = w // 2
    xp = np.pad(x, (half, half), mode="edge")
    return np.array([np.median(xp[i:i + w]) for i in range(len(x))])


# ---- 1) 位姿 / 相机 / 读帧 (与 run_real5 逐行相同) ----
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

# ---- 2) 窗口自归一化 (本轮唯一改动) ----
vals = [fr.depth_raw[fr.mask & np.isfinite(fr.depth_raw)] for fr in pipe.frames]
med_i = np.array([np.median(v) for v in vals])
scale_i = np.array([np.percentile(v, 75) - np.percentile(v, 25) for v in vals])

R0 = float(np.median(np.concatenate(vals)))   # 全局参考中心
S0 = float(np.median(scale_i))                # 全局参考跨度
a = TARGET_MED_Z * R0

med_win = slide_median(med_i, WIN)
scale_win = slide_median(scale_i, WIN)
ratio = np.clip(S0 / np.maximum(scale_win, 1e-6), *RATIO_CLIP)
lo, hi = R_CLIP[0] * R0, R_CLIP[1] * R0

log(f"自归一化: W={WIN} 滑动中值, R0={R0:.2f}, S0={S0:.2f}, a={a:.4f}")
log(f"  ratio 范围 {ratio.min():.3f}~{ratio.max():.3f}; r_aligned 限幅 [{lo:.1f}, {hi:.1f}]")


def aligned_stats(tag, med_arr, scale_arr):
    """给定某种对齐参数, 量化对齐后每帧刻度的离散度(越小=刻度越统一)。
    同时报告被抹掉的帧间偏移, 用来对照 W=1 与 W=7 谁保留了真实变化。"""
    rr = np.clip(S0 / np.maximum(scale_arr, 1e-6), *RATIO_CLIP)
    m_after, s_after = [], []
    for k, fr in enumerate(pipe.frames):
        r_al = np.clip(R0 + (fr.depth_raw - med_arr[k]) * rr[k], lo, hi)
        v = r_al[fr.mask & np.isfinite(r_al)]
        m_after.append(np.median(v))
        s_after.append(np.percentile(v, 75) - np.percentile(v, 25))
    m_after = np.array(m_after)
    s_after = np.array(s_after)
    log(f"  [{tag}] 对齐后每帧 r 中位数 std={m_after.std():.2f}, "
        f"IQR std={s_after.std():.2f}, 帧间中位极差={m_after.max()-m_after.min():.2f}")
    return float(m_after.std()), float(s_after.std())


log("=== 刻度离散度诊断 (自证: 变换是否生效) ===")
log(f"  对齐前       每帧 r 中位数 std={med_i.std():.2f}, IQR std={scale_i.std():.2f}, "
    f"帧间中位极差={med_i.max()-med_i.min():.2f}")
aligned_stats("W=1 逐帧归零", med_i, scale_i)          # 上轮方案: 完全消掉帧间偏移
aligned_stats(f"W={WIN} 窗口共识", med_win, scale_win)    # 本轮方案: 保留相对邻域的变化

for k, fr in enumerate(pipe.frames):
    r_aligned = np.clip(R0 + (fr.depth_raw - med_win[k]) * ratio[k], lo, hi)
    z = a / r_aligned
    dd = np.full_like(fr.depth_raw, np.nan)
    ok = fr.mask & np.isfinite(z) & (z > 1e-6)
    dd[ok] = z[ok]
    fr.depth_calib = dd
    fr.a, fr.b = a, 0.0
    fr.fit_ok = True
    fr.fit_info = {"model": f"window_selfnorm_w{WIN}", "n_samples": int(ok.sum()),
                   "n_inliers": 0, "residual": float("nan"),
                   "note": f"W={WIN} 窗口自归一化; 其余同 run_real5"}

d_all = np.concatenate([fr.depth_calib[np.isfinite(fr.depth_calib)]
                        for fr in pipe.frames])
med_z = float(np.median(d_all))
span = float(np.percentile(d_all, 95) - np.percentile(d_all, 5))
voxel = FIXED_VOXEL
log(f"深度: 中位 {med_z:.4f}, P5~P95 跨度 {span:.4f}; "
    f"体素固定 {voxel:.5f} (与 out_real5 一致, 控制变量)")

diag = {"R0": R0, "S0": S0, "a": a, "W": WIN,
        "med_i_std": float(med_i.std()), "scale_i_std": float(scale_i.std()),
        "med_z": med_z, "span": span, "voxel": voxel,
        "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max())}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "norm_diag.json"), "w") as f:
    json.dump(diag, f, indent=2)

# ---- 3) 融合参数 (与 run_real5 逐行相同) ----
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
