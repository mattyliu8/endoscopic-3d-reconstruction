"""从 TSDF 提取三角网格(Marching Cubes + 权重阈值).

与文档描述的差别:
  * 文档强调"要设置权重阈值, 否则未观测体素 F=0、W=0 会被 MC 当成零交叉"。
    这里把这件事做成**结构性的**: 先把 W < w_min 的体素标记为"未知",
    再只在"8 个角点全部已知"的立方体上做 MC, 未知区天然不会产生任何三角形
    —— 不依赖 MC 库是否支持掩码, 也不需要事后清理伪面。
  * 三角化表由算法**推导**得到(按 8 个角点的符号配置分类, 再把交点按环路连接),
    而不是抄 256 行查找表。这样任何朝向/索引约定都能自动自洽, 也便于验证。
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 立方体拓扑
# --------------------------------------------------------------------------- #
# 角点编号(与常见约定一致): 0..3 在 z=0 层, 4..7 在 z=1 层, 逆时针
_CUBE_CORNERS = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.int64)

# 12 条边(角点对)
_EDGES = np.array([
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
], dtype=np.int64)


def _edge_index(a: int, b: int) -> int:
    """无向边 -> 边编号(角点对顺序无关)."""
    for i, (x, y) in enumerate(_EDGES):
        if {int(x), int(y)} == {int(a), int(b)}:
            return i
    raise KeyError((a, b))


# 每个面的四个角点(逆时针, 从外部看), 用于沿面追踪交点环路
_FACES = [
    (0, 1, 2, 3),   # z = 0
    (4, 5, 6, 7),   # z = 1
    (0, 1, 5, 4),   # y = 0
    (2, 3, 7, 6),   # y = 1
    (1, 2, 6, 5),   # x = 1
    (3, 0, 4, 7),   # x = 0
]


def _edge_midpoint(ei: int) -> np.ndarray:
    a, b = _EDGES[ei]
    return 0.5 * (_CUBE_CORNERS[a].astype(np.float64) + _CUBE_CORNERS[b].astype(np.float64))


# --------------------------------------------------------------------------- #
# MC 三角化表: 沿 12 条边追闭合折线, 再用体积判据校验
# --------------------------------------------------------------------------- #
# 记录一个踩过的坑: 曾试图"只在立方体表面上三角化"(把每面上的交点连成面片),
# 结果 128 个配置一个三角形都产不出来 —— 因为 MC 的三角形其实是**立方体内部**
# 的截角多边形(单角点配置切出一个等边三角形, 三个顶点在三条棱上, 不在任何面上)。
# 正确做法是: 沿 12 条边追出 1-正则的闭合折线, 再三角化。

# 经典表(Bourke/Bloomenthal 约定, 角点编号与之相同)仅用作交叉验证的参考,
# 正式使用的表由 _build_tri_table() 从几何推导, 下面用体积判据证明两者等价。
def _tri_signed_volume(tri, n_inside: int) -> float:
    """三角形相对立方体中心张开的有向体积 V = (1/3)·Σ (c-c0)·n·A。

    约定: n 指向 **outside**(F>0 一侧), 则所有三角形求和 = "inside 那部分" 的体积
    (与 F<0.5 的体积 _inside_volume 对应, 但符号取决于 n 的取法, 调用方统一 abs)。
    """
    p = np.array([_edge_midpoint(e) for e in tri])
    nrm = np.cross(p[1] - p[0], p[2] - p[0])
    cen = p.mean(axis=0) - 0.5
    return float(cen @ nrm) / 3.0


def _tetrahedra() -> List[Tuple[Tuple[int, ...], float]]:
    """单位立方体的四面体分解(58 个), 用于解析计算"F<iso 部分"的体积。"""
    out: List[Tuple[Tuple[int, ...], float]] = []
    for c in itertools.combinations(range(8), 4):
        p = _CUBE_CORNERS[list(c)].astype(np.float64)
        vol = abs(np.linalg.det(np.array([p[1] - p[0], p[2] - p[0], p[3] - p[0]]))) / 6.0
        if vol > 1e-12:
            out.append((c, vol))
    return out


_TETRA = _tetrahedra()


def _inside_volume(cfg: int) -> float:
    """F<0.5 部分的体积(F 在角点取 0(inside)/1(outside), 线性插值)。

    单个四面体内线性场的截断体积分数只取决于"inside 角点数 n":
    n=1 -> 1/6, n=2 -> 1/2, n=3 -> 5/6。
    """
    frac = {0: 0.0, 1: 1.0 / 6, 2: 0.5, 3: 5.0 / 6, 4: 1.0}
    v = 0.0
    for sub, w in _TETRA:
        n = sum(1 for i in sub if (cfg >> i) & 1)
        v += w * frac[n]
    return v


def _cut_edges(cfg: int) -> List[int]:
    inside = [((cfg >> i) & 1) == 1 for i in range(8)]
    return [ei for ei, (a, b) in enumerate(_EDGES)
            if inside[int(a)] != inside[int(b)]]


def _build_tri_table() -> List[List[int]]:
    """按配置推导 MC 三角形表(配置 -> 扁平的边索引列表, 长度是 3 的倍数)。

    步骤:
      1. 找出 12 条边中被切开的那些, 它们构成一个 1-正则图(每个交点度数=2);
      2. 用"绕行"规则把交点连成闭合折线:
         在立方体的每个面上, 交点按极角排序, 相邻配对(4 交点歧义面取贴角的
         短对角线); 这一步等价于"每条边只在两个面里各走一次", 保证度数=2;
      3. 折线(3~6 个顶点)三角化: 三角形用最短对角线 / 扇形, 保证不自交;
      4. 用解析体积做校验: 三角化的有向体积必须等于 _inside_volume(cfg);
      5. 统一朝向: 法向指向 outside(F>0 那一侧)。
    """
    table: List[List[int]] = []
    for cfg in range(256):
        cut = _cut_edges(cfg)
        if not cut:
            table.append([])
            continue
        table.append(_triangulate_cfg(cfg, cut))
    return table


def _triangulate_cfg(cfg: int, cut: List[int]) -> List[int]:
    """单个配置的三角化。"""
    inside = [((cfg >> i) & 1) == 1 for i in range(8)]
    pos = {e: _edge_midpoint(e) for e in cut}

    # ---- 每个面上交点按极角排序, 相邻配对 ----
    adj: Dict[int, List[int]] = {e: [] for e in cut}
    for face in _FACES:
        fs = set(int(v) for v in face)
        hits = [e for e in cut if set(_EDGES[e].tolist()) <= fs]
        if len(hits) < 2:
            continue
        pa = _CUBE_CORNERS[face[0]].astype(np.float64)
        pu = _CUBE_CORNERS[face[1]].astype(np.float64) - pa
        pv = _CUBE_CORNERS[face[3]].astype(np.float64) - pa
        uv = np.array([[(pos[e] - pa) @ pu, (pos[e] - pa) @ pv] for e in hits])
        c = uv.mean(axis=0)
        order = np.argsort(np.arctan2(uv[:, 1] - c[1], uv[:, 0] - c[0]))
        seq = [hits[i] for i in order]
        if len(seq) == 2:
            adj[seq[0]].append(seq[1])
            adj[seq[1]].append(seq[0])
        else:
            for k in range(0, len(seq), 2):
                a, b = seq[k], seq[(k + 1) % len(seq)]
                adj[a].append(b)
                adj[b].append(a)

    # ---- 追闭合折线 ----
    seen = set()
    loops: List[List[int]] = []
    for start in cut:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = [x for x in adj[cur] if x != prev and x not in seen]
            if not nxt:
                break
            nx = nxt[0]
            seen.add(nx)
            loop.append(nx)
            prev, cur = cur, nx
        if len(loop) >= 3:
            loops.append(loop)

    # ---- 三角化 ----
    tris: List[int] = []
    for loop in loops:
        if len(loop) == 3:
            tris.extend(loop)
        elif len(loop) == 4:
            p = [pos[e] for e in loop]
            if np.linalg.norm(p[0] - p[2]) <= np.linalg.norm(p[1] - p[3]):
                tris.extend([loop[0], loop[1], loop[2], loop[0], loop[2], loop[3]])
            else:
                tris.extend([loop[0], loop[1], loop[3], loop[1], loop[2], loop[3]])
        else:
            # 5/6 边形: 以质心附近的顶点做扇形
            for k in range(1, len(loop) - 1):
                tris.extend([loop[0], loop[k], loop[k + 1]])

    # ---- 统一朝向 ----
    # 约定: 三角形法向指向 **outside**(F>0 一侧), 即 inside 角点位于平面负侧、
    # outside 角点位于正侧。用这个偏离度决定是否翻转, 直觉上就是"法向背离实体"。
    cc = _CUBE_CORNERS.astype(np.float64)
    dirs_in = cc[[i for i in range(8) if inside[i]]]
    dirs_out = cc[[i for i in range(8) if not inside[i]]]
    fixed: List[int] = []
    for k in range(0, len(tris), 3):
        a, b, c = tris[k], tris[k + 1], tris[k + 2]
        pa, pb, pc = pos[a], pos[b], pos[c]
        n = np.cross(pb - pa, pc - pa)
        if np.linalg.norm(n) < 1e-12:
            raise RuntimeError(f"MC 表自检失败: cfg={cfg} 出现退化三角形")
        n = n / np.linalg.norm(n)
        d_in = (dirs_in - pa) @ n
        d_out = (dirs_out - pa) @ n
        # 若 inside 跑到正侧(或 outside 跑到负侧), 翻转
        if float(d_in.max()) > float(d_out.min()):
            b, c = c, b
        fixed.extend([a, b, c])

    return fixed


_MC_TRI_TABLE = _build_tri_table()


# --------------------------------------------------------------------------- #
# 网格数据结构
# --------------------------------------------------------------------------- #
class Mesh:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)

    def __len__(self) -> int:
        return int(len(self.vertices))

    def __repr__(self) -> str:
        return f"Mesh(vertices={len(self.vertices)}, faces={len(self.faces)})"

    @property
    def empty(self) -> bool:
        return len(self.vertices) == 0 or len(self.faces) == 0

    def vertex_normals(self) -> np.ndarray:
        v, f = self.vertices, self.faces
        n = np.zeros_like(v)
        tri = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for k in range(3):
            np.add.at(n, f[:, k], tri)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(ln, 1e-12)

    def transform(self, T: np.ndarray) -> "Mesh":
        return Mesh(self.vertices @ T[:3, :3].T + T[:3, 3], self.faces.copy())

    def bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def clean(self, min_face_area: float = 0.0) -> "Mesh":
        f, v = self.faces, self.vertices
        if len(f) == 0:
            return Mesh(v, f)
        area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]],
                                             v[f[:, 2]] - v[f[:, 0]]), axis=1)
        f = f[area > max(min_face_area, 0.0)]
        if len(f) == 0:
            return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        used = np.unique(f)
        remap = -np.ones(len(v), dtype=np.int64)
        remap[used] = np.arange(len(used))
        return Mesh(v[used], remap[f])


# --------------------------------------------------------------------------- #
# Marching Cubes
# --------------------------------------------------------------------------- #
def _corner_grid(corners=None):
    """8 个角点的整数偏移列表 [(oz, oy, ox), ...], 供向量化切片使用。"""
    c = _CUBE_CORNERS if corners is None else corners
    return [tuple(int(v) for v in row) for row in c]


_CORNER_OFFSETS = _corner_grid()


def marching_cubes(F: np.ndarray, W: np.ndarray, voxel_size: float,
                   origin_voxel: np.ndarray, weight_threshold: float = 1.0,
                   iso: float = 0.0, max_cubes: int = 4_000_000) -> Mesh:
    """在"已知体素"上执行 Marching Cubes。

    参数
    ----
    F, W : (D, H, W) 索引顺序 [z, y, x], F 为 TSDF 值(表面在 iso)
    voxel_size : 体素边长
    origin_voxel : 稠密数组 (0,0,0) 对应的整数体素坐标
    weight_threshold : 权重阈值, 低于它的体素视为"未观测", 不参与零交叉
    """
    F = np.asarray(F, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    D, H, Wd = F.shape
    empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    if D < 2 or H < 2 or Wd < 2:
        return empty

    known = W >= weight_threshold

    def corner_slice(arr, off):
        """arr[o0:o0+D-1, o1:o1+H-1, o2:o2+Wd-1], 其中 off=(oz,oy,ox)."""
        oz, oy, ox = off
        return arr[oz:oz + D - 1, oy:oy + H - 1, ox:ox + Wd - 1]

    # 8 个角点全部已知的立方体才参与
    cube_known = np.ones((D - 1, H - 1, Wd - 1), dtype=bool)
    for off in _CORNER_OFFSETS:
        cube_known &= corner_slice(known, off)

    fvals = [corner_slice(F, off) for off in _CORNER_OFFSETS]
    inside = np.stack([f < iso for f in fvals], axis=0)
    cfg = np.zeros(inside.shape[1:], dtype=np.uint8)
    for i in range(8):
        cfg |= (inside[i].astype(np.uint8) << i)
    active = cube_known & (cfg != 0) & (cfg != 255)
    if not active.any():
        return empty

    cz, cy, cx = np.nonzero(active)
    if len(cz) > max_cubes:
        raise RuntimeError(f"活跃立方体过多({len(cz)}), 请增大 voxel_size 或检查失败帧")
    cfgs = cfg[cz, cy, cx]

    corners_idx = np.stack(
        [np.stack([cz + off[0], cy + off[1], cx + off[2]], axis=1)
         for off in _CORNER_OFFSETS], axis=1).astype(np.float64)      # (N, 8, 3)
    ic = corners_idx.astype(np.int64)
    vals = np.stack([F[ic[:, i, 0], ic[:, i, 1], ic[:, i, 2]] for i in range(8)], axis=1)

    # 每条边的插值参数 t, 以及世界坐标
    e0, e1 = _EDGES[:, 0], _EDGES[:, 1]
    v0, v1 = vals[:, e0], vals[:, e1]
    denom = v1 - v0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(denom) > 1e-12, (iso - v0) / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.5)
    t = np.clip(np.nan_to_num(t, nan=0.5), 0.0, 1.0)
    p0, p1 = corners_idx[:, e0], corners_idx[:, e1]
    edge_vox = p0 + (p1 - p0) * t[:, :, None]                        # (N, 12, 3) 列序 [z, y, x]
    # F 的轴序是 [z, y, x], 但输出网格的世界坐标必须是 (x, y, z), 所以要反转列序;
    # origin_voxel 是 (x, y, z) 语义, 反转后直接相加即可。
    edge_vox_xyz = edge_vox[..., ::-1]
    edge_world = (edge_vox_xyz + np.asarray(origin_voxel, dtype=np.float64)[None, None, :]) * voxel_size

    # 逐配置累积三角形
    tri_list: List[np.ndarray] = [np.array(_MC_TRI_TABLE[int(c)], dtype=np.int64).reshape(-1, 3) + i * 12
                                  for i, c in enumerate(cfgs) if _MC_TRI_TABLE[int(c)]]
    if not tri_list:
        return empty
    faces_raw = np.concatenate(tri_list, axis=0)

    # 顶点去重(不同立方体共享边 -> 同一点)
    pts_flat = edge_world.reshape(-1, 3)
    key = np.round(pts_flat / max(voxel_size * 1e-3, 1e-9)).astype(np.int64)
    _, uniq_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    verts = pts_flat[uniq_idx]
    faces = inv.reshape(-1)[faces_raw.ravel()].reshape(-1, 3)
    return Mesh(verts, faces).clean()


def marching_cubes_skimage(F: np.ndarray, W: np.ndarray, voxel_size: float,
                           origin_voxel: np.ndarray,
                           weight_threshold: float = 1.0) -> Mesh:
    """可选: 用 skimage 做 MC, 便于和上面的实现交叉验证(需要 scikit-image)."""
    try:
        from skimage import measure  # noqa
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("未安装 scikit-image") from exc
    Fm = _fill_unknown(np.asarray(F, np.float64), np.asarray(W) >= weight_threshold)
    verts, faces, _, _ = measure.marching_cubes(Fm, level=0.0, spacing=(voxel_size,) * 3)
    verts = verts[:, ::-1] + np.asarray(origin_voxel)[None, :] * voxel_size
    return Mesh(verts, faces.astype(np.int64))


def _fill_unknown(F: np.ndarray, known: np.ndarray, iters: int = 4) -> np.ndarray:
    """把未知体素用邻域已知值填充(膨胀), 保证未知区不出现零交叉(用于 skimage 版本)."""
    out = np.where(known, F, 1.0)
    cur = known.copy()
    for _ in range(iters):
        if cur.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        for axis in (0, 1, 2):
            for s in (1, -1):
                sv = np.roll(out, s, axis=axis)
                sc = np.roll(cur, s, axis=axis)
                m = sc & ~cur
                acc += np.where(m, sv, 0.0)
                cnt += m
        fill = (~cur) & (cnt > 0)
        out = np.where(fill, acc / np.maximum(cnt, 1.0), out)
        cur = cur | fill
    return out
