"""纯 numpy 向量化 TSDF(截断带符号距离场) 融合.

与文档描述的"对每个体素投影 -> 查 mask -> 查深度 -> 更新"实现相比, 这里有三个主要不同:

1. **稀疏体素(block / 块)而非稠密网格**。
   内镜视野窄、轨迹长, 稠密网格里 90% 以上体素永远观测不到。这里按 BS×BS×BS 的块分配,
   只维护"至少被一帧有效深度覆盖"的块, 内存从 (W*H*D) 降到"实际表面附近的体素",
   才能在几百万体素量级上跑得动纯 python。
2. **射线段体素化(逐像素拉一条射线, 一次性更新整条截断带)**,
   而不是"遍历体素 -> 投影回图像"。前者天然只访问被观测到的体素, 免去全网格投影;
   后者是标准 KinectFusion 写法。两者数学等价: 都更新 |d - z| < trunc 的体素,
   不同只在于遍历顺序。mask 检查被挪到"像素级"——mask 外的像素直接不发射线,
   于是黑边**根本没有射线**, 不可能在体素里雕出虚假表面, 比"每个体素查一次 mask"更彻底。
3. **深度图里 NaN 即无效**, 不信"0 = 无效"的约定; 每帧还可以额外传 valid mask(双保险)。

TSDF 数值约定:
    sdf = clip(z - d, -trunc, +trunc) / trunc  ->  in [-1, 1], 表面在 0
    W   = 累计权重(默认按 cos(入射角)/z 加权, 每个体素封顶 w_max)
    F   = 加权平均 sdf
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .core import CameraModel


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class TSDFConfig:
    voxel_size: float = 0.02         # 体素边长(SLAM 单位; 若做了绝对尺度, 就是 mm 或 m)
    trunc_voxels: float = 4.0        # 截断距离 = trunc_voxels * voxel_size
    max_weight: float = 64.0         # 单个体素权重上限, 让早期观测不会永远锁死
    weight_by_cosine: bool = True    # 按 cos(入射角)/z^2 加权
    block_size: int = 8              # 块尺寸
    ray_step_ratio: float = 0.5      # 沿射线的采样步长 = ratio * voxel_size
    pixel_stride: int = 1            # 像素网格抽样步长(1=全量); 3 表示每 3x3 取 1 条射线
    euclidean_sdf: bool = True       # True: sdf=(P-Q)·n 切平面欧氏距离; False: sdf=z-d 投影式
    max_range: float = np.inf        # 超过该深度不融合(相对 SLAM 单位)
    min_range: float = 1e-6


# --------------------------------------------------------------------------- #
# 稀疏体素容器
# --------------------------------------------------------------------------- #
class SparseVolume:
    """按块组织的稀疏 TSDF 体积。

    内部数据结构:
        self.blocks : dict[block_key -> BlockData]
        BlockData   : F(BS^3 float32), W(BS^3 float32), 已展平的顺序为 (z, y, x)
    对外提供 `dense()` 把用到的块拼成一块稠密数组, 供 Marching Cubes 使用。
    """

    def __init__(self, config: TSDFConfig):
        self.cfg = config
        self.BS = int(config.block_size)
        self.blocks: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.weights: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.n_updates = 0

    # ---------------- 内部 ----------------
    def _get_block(self, key: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        if key not in self.blocks:
            shape = (self.BS, self.BS, self.BS)
            self.blocks[key] = np.zeros(shape, dtype=np.float32)
            self.weights[key] = np.zeros(shape, dtype=np.float32)
        return self.blocks[key], self.weights[key]

    # ---------------- 更新 ----------------
    def integrate(self, depth: np.ndarray, T_c2w: np.ndarray, cam: CameraModel,
                  mask: Optional[np.ndarray] = None) -> int:
        """融合一帧。depth 单位与 voxel_size 相同(NaN = 无效)。

        流程: 像素级筛 mask/有效性 -> 每条有效像素沿视线拉一段 [z-trunc, z+trunc]
        -> 采样点回投取精确 sdf -> 按块 bincount 累加。

        返回本次实际更新的体素数。
        """
        cfg = self.cfg
        H, W = depth.shape
        depth_px = np.asarray(depth, dtype=np.float64)
        # ---- 1) 像素级筛选: mask 外 / 深度无效的像素根本不发射线 ----
        valid = np.isfinite(depth_px) & (depth_px > cfg.min_range) & (depth_px < cfg.max_range)
        if mask is not None:
            valid &= mask
        if not valid.any():
            return 0
        rows, cols = np.nonzero(valid)
        # 规则网格抽样: 一个体素在该深度下横跨约 8 个像素, 全量发射线是过采样。
        # 用 (row%stride, col%stride) 而不用 [::stride], 避免展平索引与行宽共振出条纹。
        stride = max(1, int(cfg.pixel_stride))
        if stride > 1:
            grid = (rows % stride == 0) & (cols % stride == 0)
            rows, cols = rows[grid], cols[grid]
        z = depth_px[rows, cols]

        # ---- 2) 像素 -> 世界系射线(z 分量为 1, 便于直接用 z 作为参数) ----
        rays_c = cam.unproject(cols.astype(np.float64), rows.astype(np.float64),
                               np.ones_like(z))                    # (N, 3)
        R_c2w = T_c2w[:3, :3]
        t_c2w = T_c2w[:3, 3]
        dirs_w = rays_c @ R_c2w.T

        # ---- 3) 采样: tau = z + t, t ∈ [-trunc, trunc] ----
        # 因为 dirs_w 的 z 分量恰为 1, 所以 P = t_c2w + dirs_w * tau 的"相机系深度"
        # 正好等于 tau —— 用 tau 直接参数化, 不必按 |dirs_w| 换算, 数值更稳。
        trunc = cfg.trunc_voxels * cfg.voxel_size
        step = max(cfg.ray_step_ratio * cfg.voxel_size, 1e-9)
        n_steps = int(np.ceil(2 * trunc / step)) + 1
        t_off = np.arange(n_steps)[None, :] * step - trunc          # (1, S)
        tau = z[:, None] + t_off                                    # (N, S)
        valid_k = np.abs(t_off) <= trunc + 1e-12
        P = t_c2w[None, None, :] + dirs_w[:, None, :] * tau[:, :, None]

        # ---- 4) 采样点回投, 读深度, 求带符号距离 ----
        Pt = P - t_c2w[None, None, :]
        P_cam_new = Pt @ R_c2w                                      # 相机系坐标 (N,S,3)
        z_new = P_cam_new[..., 2]
        zn = np.maximum(z_new, 1e-9)
        xd, yd = cam.distort(P_cam_new[..., 0] / zn, P_cam_new[..., 1] / zn)
        un = cam.fx * xd + cam.cx
        vn = cam.fy * yd + cam.cy
        ok = (np.isfinite(un) & np.isfinite(vn) & (z_new > cfg.min_range)
              & (vn >= 0) & (vn < H - 1) & (un >= 0) & (un < W - 1))
        ui = np.clip(np.nan_to_num(un).astype(np.int64), 0, W - 2)
        vi = np.clip(np.nan_to_num(vn).astype(np.int64), 0, H - 2)

        # 双线性插值读深度。**必须插值, 不能取最近邻**:
        # 最近邻会把"采样点偏离该像素视线"的横向偏移 (可达半个像素 * z / f)
        # 整份算成深度差, 在掠射区再被 1/cosθ 放大, 于是零等值面沿视线整体后移
        # (实测球面上偏 2 体素)。插值把横向偏移消掉后才谈得上"法向距离"。
        fu = np.clip(np.nan_to_num(un) - ui, 0.0, 1.0)
        fv = np.clip(np.nan_to_num(vn) - vi, 0.0, 1.0)
        if mask is not None:
            # mask 用最严格的 4 邻域判定(任一邻域在遮罩外就视为不可信),
            # 避免在圆形视野边界处插值进黑边像素。
            m00 = mask[vi, ui] & mask[vi, ui + 1] & mask[vi + 1, ui] & mask[vi + 1, ui + 1]
        else:
            m00 = True
        d00 = depth_px[vi, ui]
        d01 = depth_px[vi, ui + 1]
        d10 = depth_px[vi + 1, ui]
        d11 = depth_px[vi + 1, ui + 1]
        all_d = np.isfinite(d00) & np.isfinite(d01) & np.isfinite(d10) & np.isfinite(d11)
        d_new = ((1 - fu) * (1 - fv) * np.nan_to_num(d00)
                 + fu * (1 - fv) * np.nan_to_num(d01)
                 + (1 - fu) * fv * np.nan_to_num(d10)
                 + fu * fv * np.nan_to_num(d11))
        ok &= all_d & m00
        # 近距离遮挡: 采样点前面还有更近的表面, 说明它被挡住, 不能更新
        ok &= (d_new >= z_new - trunc)

        # ---- 5) 距离取值 ----
        # 两种模式:
        #  (a) 投影式 (euclidean_sdf=False): sdf = z - d
        #      KinectFusion 经典写法。测的是"沿这一条视线的深度差", 简单抗噪,
        #      但在掠射角(内镜贴壁看)下与真实距离差几倍, 网格会沿视线鼓出来。
        #  (b) 欧氏距离 (euclidean_sdf=True, 默认): sdf = (P - Q)·n
        #      P    = 采样点(相机系)
        #      Q    = P 所在像素对应的**表面点** unproject(u, v, d), 一定在表面上
        #      n    = Q 处的单位法向, 由 Q 周围 (u±1, v±1) 的相邻表面点叉积得到
        #      这样 sdf 就是"采样点到局部切平面的垂直距离", 与视角无关,
        #      掠射区也准。早期版本用 (z-d)*cosθ 近似, 在掠射区仍然差 2 体素:
        #      视线与表面交点在很远的地方, 局部平面假设已不成立。
        diff = z_new - d_new
        if cfg.euclidean_sdf:
            # Q: 用插值后的深度反投影到的表面点 (相机系)
            rays_q = cam.unproject(un, vn, d_new)
            # 相邻 4 个**整数像素**的表面点, 用于叉积求法向。
            # 注意必须成对取同列/同行: u 方向是 (ui,·)-(ui+1,·), v 方向是 (·,vi)-(·,vi+1),
            # 否则如果把 d11(对角) 当成 v 邻点, 法向会凭空多出横向分量。
            q_u0 = cam.unproject(ui, vn, d00)
            q_u1 = cam.unproject(ui + 1, vn, d01)
            q_v0 = cam.unproject(un, vi, d00)
            q_v1 = cam.unproject(un, vi + 1, d10)
            nvec = np.cross(q_u1 - q_u0, q_v1 - q_v0)
            nlen = np.linalg.norm(nvec, axis=-1, keepdims=True)
            nvec = nvec / np.maximum(nlen, 1e-12)
            # 法向朝相机(与 -Q 同向), 保证 sdf 在表面前方为正
            sgn = np.where(np.sum(nvec * (-rays_q), axis=-1, keepdims=True) >= 0, 1.0, -1.0)
            nvec = nvec * sgn
            sdf_raw = np.sum((P_cam_new - rays_q) * nvec, axis=-1)
            # 法向退化(平地/无效邻域)时退回投影式, 避免整片 NaN
            bad_n = (~np.isfinite(sdf_raw)) | (nlen[..., 0] < 1e-9)
            sdf_raw = np.where(bad_n, diff, sdf_raw)
            # cosθ: 表面法向与视线的夹角余弦(用于加权)
            ray_dir = P_cam_new / np.maximum(np.linalg.norm(P_cam_new, axis=-1, keepdims=True), 1e-12)
            cos_theta = np.abs(np.sum(nvec * ray_dir, axis=-1))
        else:
            sdf_raw = diff
            cos_theta = np.ones_like(diff)
        sdf = np.where(ok, np.clip(sdf_raw / trunc, -1.0, 1.0), np.nan)

        bs = self.BS
        g = np.floor(P / cfg.voxel_size).astype(np.int64)      # (N, S, 3) 体素坐标

        # ---- 6) 权重 ----
        # w = cosθ / z²: 近处更可信, 并且掠射角(cosθ 小)的证据打折 ——
        # 掠射区的深度是靠深度图横向梯度推出来的, 噪声被放大, 不能和平视像素同权。
        # 下限 0.25 而不是 0.05: 压得太狠会让掠射区体素的累计权重够不到
        # marching_cubes 的 weight_threshold, 那片区域干脆没有网格(实测顶点数从
        # 5761 掉到 2601)。0.25 相当于"掠射证据最多打 4 折", 既降噪又不丢覆盖。
        if cfg.weight_by_cosine:
            w_frame = 1.0 / np.maximum(z[:, None] ** 2, 1e-12)
            w_frame = np.broadcast_to(w_frame, sdf.shape).copy()
            if cfg.euclidean_sdf:
                w_frame *= np.clip(cos_theta, 0.25, 1.0)
        else:
            w_frame = np.ones_like(sdf)
        keep = valid_k & np.isfinite(sdf)

        # ---- 7) 按块分组批量写入 ----
        # 关键: 这里是 (N, S, 3) 的三维数组, 必须先 resahpe(-1,3) 再按 keep 展平掩膜取,
        # 否则 _flatten_key 内部的 reshape(-1,3) 会把相邻 (S,3) 的行尾拼在一起, 块坐标
        # 整体错乱(曾经的 bug)。下面统一只在"展平后的 (n,3) 数组"上做所有操作。
        flat = keep.reshape(-1)
        g_flat = g.reshape(-1, 3)[flat]                        # (n, 3) 顺序 (gx, gy, gz)
        if g_flat.size == 0:
            return 0
        sdf_flat = sdf.reshape(-1)[flat]
        w_flat = np.broadcast_to(w_frame, sdf.shape).reshape(-1)[flat]

        block_flat = np.floor_divide(g_flat, bs)
        key_flat = self._flatten_key(block_flat)

        order = np.argsort(key_flat, kind="stable")
        key_sorted = key_flat[order]
        uniq, starts = np.unique(key_sorted, return_index=True)
        ends = np.append(starts[1:], len(key_sorted))
        g_flat = g_flat[order]
        sdf_flat = sdf_flat[order]
        w_flat = w_flat[order]

        n_vox = bs * bs * bs
        count = 0
        for kb, s0, e0 in zip(uniq, starts, ends):
            key = self._unflatten_key(kb)
            F, Wt = self._get_block(key)
            loc = g_flat[s0:e0] - np.array(key, dtype=np.int64)[None, :] * bs  # (lx, ly, lz)
            sv = sdf_flat[s0:e0]
            wv = w_flat[s0:e0]
            # 块内数组轴序是 [z, y, x]
            idx = (loc[:, 2] * bs + loc[:, 1]) * bs + loc[:, 0]
            w_sum = np.bincount(idx, weights=wv, minlength=n_vox)
            sw_sum = np.bincount(idx, weights=wv * sv, minlength=n_vox)
            touched = w_sum > 0
            if not touched.any():
                continue
            Ff = F.reshape(-1)
            Wf = Wt.reshape(-1)
            new_w = Wf[touched] + w_sum[touched]
            Ff[touched] = ((Ff[touched] * Wf[touched] + sw_sum[touched])
                           / np.maximum(new_w, 1e-12)).astype(np.float32)
            Wf[touched] = np.minimum(new_w, cfg.max_weight).astype(np.float32)
            count += int(touched.sum())
        self.n_updates += 1
        return count

    @staticmethod
    def _flatten_key(block_key: np.ndarray) -> np.ndarray:
        """块坐标 -> 单列 int64 key, 便于 argsort/unique.

        位宽分配: bx 占 bit 42..62, by 占 21..41, bz 占 0..20(坐标允许 ±1e6),
        解包时严格按同一顺序取, 否则块坐标会被静默互换(曾经踩过这个坑)。
        """
        bk = block_key.reshape(-1, 3).astype(np.int64)
        off = 1 << 20
        return (((bk[:, 0] + off) << 42)
                | ((bk[:, 1] + off) << 21)
                | (bk[:, 2] + off))

    @staticmethod
    def _unflatten_key(key: int) -> Tuple[int, int, int]:
        off = 1 << 20
        mask = (1 << 21) - 1
        k = int(key)
        bx = ((k >> 42) & mask) - off
        by = ((k >> 21) & mask) - off
        bz = (k & mask) - off
        return bx, by, bz

    # ---------------- 导出 ----------------
    def dense(self, shape: Optional[Tuple[int, int, int]] = None,
              origin: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """把稀疏块拼成稠密数组。

        默认只覆盖"实际有块的包围盒", 并在外包一层 0(权重 0)以保证 Marching Cubes
        不会在边界处产生开口错误。

        Returns
        -------
        F, W : (D, H, W) float32  索引顺序为 [z, y, x]
        origin_voxel : (3,) int64  稠密数组 (0,0,0) 对应的体素整数坐标, 按 **(x, y, z)** 顺序
                      给出(世界坐标语义)。轴序换算只在 marching_cubes 内部做一次。
        """
        if not self.blocks:
            raise RuntimeError("TSDF 为空, 没有任何帧被融合")
        bs = self.BS
        keys = np.array(list(self.blocks.keys()), dtype=np.int64)
        if shape is not None:
            # 由调用方指定: 体素坐标范围 [0, shape), shape 的轴序为 (x, y, z)
            shp = np.asarray(shape, dtype=np.int64)
            lo = np.zeros(3, dtype=np.int64)
            hi = np.ceil(shp / bs).astype(np.int64) - 1
        else:
            lo = keys.min(axis=0) - 1
            hi = keys.max(axis=0) + 1
        nblk = hi - lo + 1
        # 数组轴序是 [z, y, x], 块键是 (bx, by, bz), 所以每一维的长度要按 (bz, by, bx) 取
        nx, ny, nz = nblk.tolist()
        # 注意: 数组轴序是 [z, y, x], 而块键是 (bx, by, bz) —— 这里必须换成 (bz, by, bx)
        F = np.zeros((nz * bs, ny * bs, nx * bs), dtype=np.float32)
        Wt = np.zeros((nz * bs, ny * bs, nx * bs), dtype=np.float32)
        for k, Fb in self.blocks.items():
            bx, by, bz = (int(v) for v in k)
            blk = np.array([bx, by, bz], dtype=np.int64)
            if np.any(blk < lo) or np.any(blk > hi):
                continue
            ox, oy, oz = ((blk - lo) * bs).tolist()
            F[oz:oz + bs, oy:oy + bs, ox:ox + bs] = Fb
            Wt[oz:oz + bs, oy:oy + bs, ox:ox + bs] = self.weights[(bx, by, bz)]
        origin_voxel = np.array([lo[0] * bs, lo[1] * bs, lo[2] * bs], dtype=np.int64)
        return F, Wt, origin_voxel

    def bounds_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """当前体积的世界坐标包围盒."""
        keys = np.array(list(self.blocks.keys()), dtype=np.int64)
        lo = keys.min(axis=0) * self.BS
        hi = (keys.max(axis=0) + 1) * self.BS
        return lo * self.cfg.voxel_size, hi * self.cfg.voxel_size


# --------------------------------------------------------------------------- #
# 便捷封装
# --------------------------------------------------------------------------- #
class TSDFFusion:
    """面向 pipeline 的门面类, 同时保存每帧融合统计."""

    def __init__(self, config: Optional[TSDFConfig] = None):
        self.cfg = config or TSDFConfig()
        self.volume = SparseVolume(self.cfg)
        self.log: list = []

    def add_frame(self, depth: np.ndarray, T_c2w: np.ndarray, cam: CameraModel,
                  mask: Optional[np.ndarray] = None, frame_index: int = -1) -> int:
        # 每帧只累加到 max_weight 上限, 防止第一帧把权重吃满
        n = self.volume.integrate(depth, T_c2w, cam, mask)
        self.log.append({"frame": frame_index, "voxels": n})
        return n

    def extract(self, weight_threshold: float = 1.0
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        F, Wt, origin_voxel = self.volume.dense()
        return F, Wt, origin_voxel, np.array([self.cfg.voxel_size] * 3)
