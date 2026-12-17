"""Final diagnostics: (A) PnP pose error by frame band, (B) can SLAM map points serve as depth anchors?"""
from cli_paths import parse_paths
P = parse_paths('final diag')

import os, sys, pickle, json
import numpy as np
import cv2
from scipy.stats import spearmanr

sys.path.insert(0, str(P.work_dir))
from endoscope3d.io_utils import _read_depth

HERE = str(P.work_dir)
ROOT = str(P.data_root)

with open(os.path.join(HERE, "oneslam_2out", "points.pickle"), "rb") as f:
    pts = pickle.load(f)
with open(os.path.join(HERE, "oneslam_2out", "pose_point_map.pickle"), "rb") as f:
    m = pickle.load(f)
with open(os.path.join(HERE, "oneslam_2out", "keyframes.pickle"), "rb") as f:
    kfs = pickle.load(f)
with open(os.path.join(HERE, "oneslam_2out", "calibration.json")) as f:
    c = json.load(f)["intrinsics"]
K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], float)

gt = {}
with open(os.path.join(ROOT, "data", "poses_pred.txt"), encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            p = line.split()
            gt[int(round(float(p[0])))] = np.array(p[1:], float)

def q_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])

def pairs(fr):
    X, uv = [], []
    for pid, p2 in m.get(fr, []):
        if pid in pts:
            X.append(pts[pid][0]); uv.append(p2)
    return np.asarray(X, float).reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2)

# ---------- Part A: PnP error by band ----------
rows = []
for fr in kfs:
    if fr not in gt: continue
    X, uv = pairs(fr)
    if len(X) < 8: continue
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=300, reprojectionError=4.0,
        confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: continue
    Rw, _ = cv2.Rodrigues(rvec)
    t_c2w = -Rw.T @ tvec.ravel()
    g = gt[fr]; R_gt = q_to_R(g[3:7])
    dR = Rw.T @ R_gt.T
    ang = np.degrees(np.arccos(np.clip((np.trace(dR)-1)/2, -1, 1)))
    dt = np.linalg.norm(t_c2w - g[:3])
    rows.append((fr, ang, dt, len(inl)))

print("=== A) PnP pose error by frame band (vs poses_pred.txt ground truth)")
for lo, hi in [(1, 50), (51, 100), (101, 150), (151, 220)]:
    sub = [r for r in rows if lo <= r[0] <= hi]
    if not sub: continue
    a = np.array([[r[1], r[2], r[3]] for r in sub])
    print(f"  frames {lo:3d}-{hi:3d}: n={len(sub):2d}  rot_deg med={np.median(a[:,0]):.3f} "
          f"p90={np.percentile(a[:,0],90):.3f} | dt med={np.median(a[:,1]):.5f} "
          f"p90={np.percentile(a[:,1],90):.5f} | inliers med={np.median(a[:,2]):.0f}")

# ---------- Part B: depth anchor correlation ----------
print("\n=== B) Spearman(r_DAv2, z_map) on keyframes (z from map point in camera frame)")
rhos, zmed, ns = [], [], []
for fr in kfs:
    if fr not in gt: continue
    dp = os.path.join(ROOT, "outputs", "3_npy", f"{fr:08d}_depth.npy")
    if not os.path.exists(dp): continue
    d = _read_depth(dp).astype(float)
    X, uv = pairs(fr)
    g = gt[fr]; R = q_to_R(g[3:7]); t = g[:3]
    Xc = (R.T @ (X - t).T).T
    z = Xc[:, 2]
    u = np.clip(np.rint(uv[:, 0]).astype(int), 0, d.shape[1]-1)
    v = np.clip(np.rint(uv[:, 1]).astype(int), 0, d.shape[0]-1)
    r = d[v, u]
    ok = np.isfinite(r) & np.isfinite(z) & (z > 0)
    if ok.sum() < 30: continue
    rho = spearmanr(r[ok], z[ok]).correlation
    rhos.append(rho); zmed.append(np.median(z[ok])); ns.append(ok.sum())

rhos = np.array(rhos); zmed = np.array(zmed)
print("  frames tested =", len(rhos), " median n_pairs =", int(np.median(ns)))
print("  rho(r, z)     median =", round(float(np.median(rhos)), 4),
      " min/max =", round(float(rhos.min()), 3), round(float(rhos.max()), 3),
      " |rho|>0.3 frames =", int((np.abs(rhos) > 0.3).sum()))
print("  sign flips: positive =", int((rhos > 0).sum()), " negative =", int((rhos < 0).sum()))
print("  map z median across frames =", round(float(np.median(zmed)), 4),
      " p5/p95 =", np.round(np.percentile(zmed, [5, 95]), 3))
