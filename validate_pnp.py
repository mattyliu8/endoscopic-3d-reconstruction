"""Validate: can we recover true per-frame poses from OneSLAM map points + 2D tracks?
Use the 55 keyframes (whose poses are known in poses_pred.txt) as ground truth.
"""
from cli_paths import parse_paths
P = parse_paths('validate pnp')

import os, pickle, json
import numpy as np
import cv2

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
print("K =", np.round(K, 2).tolist())

gt = {}
with open(os.path.join(ROOT, "data", "poses_pred.txt"), encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            p = line.split()
            gt[int(round(float(p[0])))] = np.array(p[1:], float)  # tx ty tz qx qy qz qw

def q_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                     [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])

rows = []
for fr in kfs:
    if fr not in gt or fr not in m:
        continue
    obs = m[fr]
    X, uv = [], []
    for pid, p2 in obs:
        if pid in pts:
            X.append(pts[pid][0]); uv.append(p2)
    X = np.asarray(X, float).reshape(-1, 3)
    uv = np.asarray(uv, float).reshape(-1, 2)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=300, reprojectionError=4.0,
        confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        rows.append((fr, len(X), 0, np.nan, np.nan)); continue
    R_w2c, _ = cv2.Rodrigues(rvec)
    R_c2w = R_w2c.T
    t_c2w = -R_w2c.T @ tvec.ravel()
    g = gt[fr]
    R_gt = q_to_R(g[3:7]); t_gt = g[0:3]
    dR = R_c2w @ R_gt.T
    ang = np.degrees(np.arccos(np.clip((np.trace(dR)-1)/2, -1, 1)))
    dt = np.linalg.norm(t_c2w - t_gt)
    # reprojection RMSE of inliers
    proj, _ = cv2.projectPoints(X[inl.ravel()], rvec, tvec, K, None)
    rp = np.sqrt(np.mean(np.sum((proj.reshape(-1,2)-uv[inl.ravel()])**2, 1)))
    rows.append((fr, len(X), len(inl), ang, dt, rp))

arr = np.array([[r[2], r[3], r[4], r[5]] for r in rows], float)
print("\nframes tested =", len(rows))
print("inliers  min/median/max =", np.round([np.nanmin(arr[:,0]), np.nanmedian(arr[:,0]), np.nanmax(arr[:,0])], 1))
print("rot err (deg) median/p90 =", np.round([np.nanmedian(arr[:,1]), np.nanpercentile(arr[:,1], 90)], 3))
print("trans err     median/p90 =", np.round([np.nanmedian(arr[:,2]), np.nanpercentile(arr[:,2], 90)], 5))
print("reproj RMSE (px) median =", np.round(np.nanmedian(arr[:,3]), 2))
print("\nfirst 8 rows (frame, n_pairs, inliers, rot_deg, dt, reproj_px):")
for r in rows[:8]:
    print("   ", r[0], r[1], r[2], np.round(r[3], 3), np.round(r[4], 5), np.round(r[5], 2))
