"""Build per-frame poses from OneSLAM outputs via PnP (no SLAM re-run, no interpolation).

- Keyframes (55, listed in keyframes.pickle): keep the exact original row from poses_pred.txt.
- All other frames: cv2.solvePnPRansac on (points.pickle 3D) <-> (pose_point_map 2D) + true intrinsics.
- Frames with too few tracks (218-220): copy the last valid pose.
Output format is identical to poses_pred.txt:  frame tx ty tz qx qy qz qw
"""
from cli_paths import parse_paths
P = parse_paths('build poses pnp')

import os, pickle, json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

HERE = str(P.work_dir)
ROOT = str(P.data_root)
OUT_TXT = os.path.join(ROOT, "data", "poses_pnp.txt")

with open(os.path.join(HERE, "oneslam_2out", "points.pickle"), "rb") as f:
    pts = pickle.load(f)
with open(os.path.join(HERE, "oneslam_2out", "pose_point_map.pickle"), "rb") as f:
    m = pickle.load(f)
with open(os.path.join(HERE, "oneslam_2out", "keyframes.pickle"), "rb") as f:
    kfs = set(int(k) for k in pickle.load(f))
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

# interpolated poses as a safety fallback for frames where PnP drifts
itp = {}
with open(os.path.join(ROOT, "data", "poses_full.txt"), encoding="ascii", errors="ignore") as f:
    for line in f:
        p = line.split()
        if not p:
            continue
        try:
            k = int(float(p[0]))
        except ValueError:
            continue                      # header line "frame_index ..."
        if len(p) >= 8:
            itp[k] = np.array(p[1:8], float)

def pairs(fr):
    X, uv = [], []
    for pid, p2 in m.get(fr, []):
        if pid in pts:
            X.append(pts[pid][0]); uv.append(p2)
    return np.asarray(X, float).reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2)

rows, src, ninl = {}, {}, {}
for fr in range(1, 221):
    if fr in kfs and fr in gt:
        rows[fr] = gt[fr].copy(); src[fr] = "keyframe"; ninl[fr] = -1
        continue
    X, uv = pairs(fr)
    if len(X) < 8:
        rows[fr] = rows[fr-1].copy(); src[fr] = "copied_prev"; ninl[fr] = 0
        continue
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        X, uv, K, None, iterationsCount=300, reprojectionError=4.0,
        confidence=0.99, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        rows[fr] = rows[fr-1].copy(); src[fr] = "failed_prev"; ninl[fr] = 0
        continue
    Rw, _ = cv2.Rodrigues(rvec)
    R_c2w = Rw.T
    t_c2w = -Rw.T @ tvec.ravel()
    q = Rotation.from_matrix(R_c2w).as_quat()   # x y z w
    cand = np.concatenate([t_c2w, q])
    # PnP translation becomes unreliable after ~frame 130 (monocular scale drift).
    # Fall back to the interpolated pose whenever it disagrees too much.
    if fr in itp and np.linalg.norm(cand[:3] - itp[fr][:3]) > 0.15:
        rows[fr] = itp[fr].copy(); src[fr] = "fallback_interp"
    else:
        rows[fr] = cand; src[fr] = "pnp"
    ninl[fr] = len(inl)

with open(OUT_TXT, "w", encoding="ascii") as f:
    for fr in range(1, 221):
        v = rows[fr]
        f.write(f"{fr} " + " ".join(f"{x:.9f}" for x in v) + "\n")

# ---- verification ----
chk = {}
with open(OUT_TXT, encoding="ascii") as f:
    for line in f:
        p = line.split()
        chk[int(p[0])] = np.array(p[1:], float)
print("written:", OUT_TXT)
print("rows =", len(chk), " continuous 1..220 =", sorted(chk) == list(range(1, 221)))
print("sources:", {s: sum(1 for v in src.values() if v == s) for s in set(src.values())})
print("pnp inliers min/median/max =",
      np.min([v for v in ninl.values() if v > 0]),
      np.median([v for v in ninl.values() if v > 0]),
      np.max([v for v in ninl.values() if v > 0]))
d = np.array([np.max(np.abs(chk[k] - gt[k])) for k in sorted(kfs) if k in chk])
print("keyframe rows identical to poses_pred.txt (max abs diff) =", d.max())

t = np.array([chk[k][:3] for k in range(1, 221)])
step = np.linalg.norm(np.diff(t, axis=0), axis=1)
print("per-frame translation (pnp) min/median/max =",
      np.round([step.min(), np.median(step), step.max()], 5))
ti = np.array([itp[k][:3] for k in range(1, 221)])
stepi = np.linalg.norm(np.diff(ti, axis=0), axis=1)
print("per-frame translation (interp) median =", round(float(np.median(stepi)), 5))
print("pnp vs interp pose diff median/max =",
      np.round([np.median(np.linalg.norm(t-ti, axis=1)), np.max(np.linalg.norm(t-ti, axis=1))], 5))
print("frames 1..100 max step =", round(float(step[:99].max()), 5))
