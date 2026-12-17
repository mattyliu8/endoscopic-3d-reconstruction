"""Check whether per-frame 2D tracks can be matched to 3D map points (PnP feasibility)."""
from cli_paths import parse_paths
P = parse_paths('check pnp')

import os, pickle
import numpy as np

HERE = str(P.work_dir)
with open(os.path.join(HERE, "oneslam_2out", "points.pickle"), "rb") as f:
    pts = pickle.load(f)
with open(os.path.join(HERE, "oneslam_2out", "pose_point_map.pickle"), "rb") as f:
    m = pickle.load(f)

pkeys = set(pts.keys())
print("points.pickle n =", len(pts), "key sample =", list(pkeys)[:5])
print("pts value sample =", repr(next(iter(pts.values())))[:200])

f0 = sorted(m)[0]
print("pose_point_map frame sample =", f0, "n_obs =", len(m[f0]))
print("obs sample =", repr(m[f0][:3])[:300])

# how many 2D obs per frame have a matching 3D point
def pid(o):
    return o[0] if isinstance(o, (tuple, list)) else o

match = {}
for k, obs in m.items():
    n = sum(1 for o in obs if pid(o) in pkeys)
    match[int(k)] = n
ks = sorted(match)
c = np.array([match[k] for k in ks], float)
print("\nmatched 3D-2D pairs per frame: min/median/max =", c.min(), np.median(c), c.max())
print("first 10 frames =", [(k, match[k]) for k in ks[:10]])
print("frames with <8 matched pairs =", [(k, match[k]) for k in ks if match[k] < 8][:20])
print("frames 1..100 all >=8 ?", all(match[k] >= 8 for k in range(1, 101)))

# fraction of map points actually observed
seen = set()
for obs in m.values():
    for o in obs:
        seen.add(pid(o))
print("\nunique track ids =", len(seen), "of which in points.pickle =", len(seen & pkeys))

try:
    import cv2
    print("cv2 available =", cv2.__version__)
except Exception as e:
    print("cv2 NOT available:", type(e).__name__)

# keyframes structure
with open(os.path.join(HERE, "oneslam_2out", "keyframes.pickle"), "rb") as f:
    kf = pickle.load(f)
print("\nkeyframes type =", type(kf).__name__, "len =", len(kf))
print("keyframes sample =", repr(list(kf)[:8] if isinstance(kf, (dict, list)) else kf)[:300])
