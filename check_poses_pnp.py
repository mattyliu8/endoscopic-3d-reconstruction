"""Diagnose smoothness of poses_pnp.txt, especially frames 1..100."""
from cli_paths import parse_paths
P = parse_paths('check poses pnp')

import os
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = str(P.data_root)

def load(path):
    d = {}
    with open(path, encoding="ascii", errors="ignore") as f:
        for line in f:
            p = line.split()
            if not p: continue
            try: k = int(float(p[0]))
            except ValueError: continue
            if len(p) < 8: continue
            d[k] = np.array(p[1:8], float)
    return d

pnp = load(os.path.join(ROOT, "data", "poses_pnp.txt"))
itp = load(os.path.join(ROOT, "data", "poses_full.txt"))
gt  = load(os.path.join(ROOT, "data", "poses_pred.txt"))
print("pnp rows", len(pnp), "interp rows", len(itp), "gt rows", len(gt))

def steps(d, lo, hi):
    t = np.array([d[k][:3] for k in range(lo, hi+1)])
    s = np.linalg.norm(np.diff(t, axis=0), axis=1)
    qs = np.array([d[k][3:7] for k in range(lo, hi+1)])
    rr = Rotation.from_quat(qs)
    ang = np.degrees(rr[:-1].inv().magnitude() if False else
                     np.array([(rr[i].inv()*rr[i+1]).magnitude() for i in range(len(qs)-1)]))
    return s, ang

for lo, hi in [(1,50),(51,100),(101,150),(151,220),(1,100)]:
    s, a = steps(pnp, lo, hi)
    si, ai = steps(itp, lo, hi)
    print(f"frames {lo:3d}-{hi:3d}: PNP step med/max={np.median(s):.5f}/{s.max():.4f} "
          f"rot med/max={np.median(a):.3f}/{a.max():.2f} deg | "
          f"INTERP step med={np.median(si):.5f} rot med={np.median(ai):.3f}")

s, a = steps(pnp, 1, 220)
print("\njump frames (step>0.20):", [(i+1, round(float(s[i]),3)) for i in range(len(s)) if s[i] > 0.20][:30])
print("rot jump frames (>8 deg):", [(i+1, round(float(a[i]),2)) for i in range(len(a)) if a[i] > 8][:30])

d = np.array([np.linalg.norm(pnp[k][:3]-itp[k][:3]) for k in range(1, 221)])
print("\npnp vs interp |dt| : median", round(float(np.median(d)),5),
      "p90", round(float(np.percentile(d,90)),5), "max", round(float(d.max()),5))
print("frames 1..100 : median", round(float(np.median(d[:100])),5),
      "max", round(float(d[:100].max()),5))
