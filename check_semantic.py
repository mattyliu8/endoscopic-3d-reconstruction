"""检查 DAv2 值的空间分布: 若值随距视野中心距离增大而减小, 则大=近(disparity 语义)。"""
from cli_paths import parse_paths
P = parse_paths('check semantic')

import os, sys
import numpy as np
sys.path.insert(0, str(P.work_dir))
from endoscope3d.io_utils import _read_depth, _read_image
from endoscope3d.pipeline import gray_of
from endoscope3d.mask import EndoscopeMasker

ROOT = str(P.data_root)
masker = EndoscopeMasker()
rs = []
for idx in [1, 5, 9, 49, 97, 145, 193, 217]:
    p = os.path.join(ROOT, "outputs", "3_npy", f"{idx:08d}_depth.npy")
    ip = os.path.join(ROOT, "data", "3", "image", f"{idx:08d}.jpg")
    d = _read_depth(p)
    img = _read_image(ip)
    m, fit = masker(gray_of(img))
    H, W = d.shape
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = fit.center if hasattr(fit, "center") else (W/2, H/2)
    rad = np.sqrt((xx - cx)**2 + (yy - cy)**2)
    ok = m & np.isfinite(d)
    r = rad[ok]; v = d[ok]
    # 按 r 的四分位分桶看 v
    qs = np.percentile(r, [10, 30, 50, 70, 90])
    bins = np.digitize(r, qs)
    means = [np.mean(v[bins == k]) for k in range(5)]
    rs.append(means)
    print(f"帧{idx}: 中心→边缘 r 距离5桶的 DAv2 均值: " +
          " ".join(f"{x:.1f}" for x in means))
arr = np.array(rs)
print("\n趋势: 中心桶均值 vs 边缘桶均值:",
      f"{np.mean(arr[:,0]):.1f} vs {np.mean(arr[:,-1]):.1f}")
print("=> 若中心 > 边缘: 大=近 (disparity 语义, z = a/(r-b))")
print("=> 若中心 < 边缘: 大=远 (depth 语义, z = a*r+b)")
