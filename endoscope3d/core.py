"""相机模型 / 位姿 / 深度 / 掩膜的数据容器与核心数学.

设计说明(与文档思路的差异见 DEPLAN.md 的"差异清单"):
  * 所有位姿在内部统一保存成 **Camera-to-World**(T_c2w), 与 OneSLAM 的 TUM 输出一致;
    需要 World-to-Camera 时现算 inv(T_c2w), 不在两份数据之间来回转换, 减少"位姿方向搞反"的概率。
  * 世界到相机只有一个唯一入口: `w2c()` / `to_camera()`, 且提供 `project_points()`
    给出一条从世界点 -> 像素 的"标准投影路径", 用来做可视化 sanity check。
  * 相机模型默认针孔(pinhole)。内镜广角/鱼眼时用 `cx, cy, fx, fy, k1, k2` 的 Brown-Conrady
    径向畸变模型(开源 SLAM 的 PINHOLE + 径向 k1k2 格式), 投影与反投影都走同一模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 相机
# --------------------------------------------------------------------------- #
@dataclass
class CameraModel:
    """针孔 + 可选径向畸变的相机模型。

    参数
    ----
    width, height : 图像尺寸(像素)
    fx, fy, cx, cy: 内参
    k1, k2        : Brown-Conrady 径向畸变系数(畸变在**去畸变前**的图像域上;
                    如果 OneSLAM 已经在去畸变图像上工作, 全部留 0 即可)
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0

    # ---------- 构造 ----------
    @classmethod
    def from_K(cls, K: np.ndarray, width: int, height: int,
               k1: float = 0.0, k2: float = 0.0) -> "CameraModel":
        K = np.asarray(K, dtype=np.float64)
        return cls(width=int(width), height=int(height),
                   fx=float(K[0, 0]), fy=float(K[1, 1]),
                   cx=float(K[0, 2]), cy=float(K[1, 2]), k1=k1, k2=k2)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def has_distortion(self) -> bool:
        return abs(self.k1) > 1e-12 or abs(self.k2) > 1e-12

    # ---------- 投影 ----------
    def distort(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """归一化平面坐标 -> 归一化成像坐标(加入径向畸变)."""
        if not self.has_distortion:
            return x, y
        r2 = x * x + y * y
        radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return x * radial, y * radial

    def project_camera(self, P_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """相机系三维点 -> 像素坐标。

        Returns
        -------
        u, v   : 像素坐标(浮点)
        z      : 相机系深度
        """
        P_cam = np.asarray(P_cam, dtype=np.float64).reshape(-1, 3)
        z = P_cam[:, 2]
        safe_z = np.where(np.abs(z) < 1e-12, np.nan, z)
        x = P_cam[:, 0] / safe_z
        y = P_cam[:, 1] / safe_z
        xd, yd = self.distort(x, y)
        u = self.fx * xd + self.cx
        v = self.fy * yd + self.cy
        return u, v, z

    def project_world(self, P_world: np.ndarray, T_c2w: np.ndarray
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """世界点 -> 像素, 内部先做 world->camera 变换."""
        return self.project_camera(to_camera(P_world, T_c2w))

    def unproject(self, u: np.ndarray, v: np.ndarray, depth: np.ndarray,
                  iterator: int = 8) -> np.ndarray:
        """像素 + 深度 -> 相机系三维点。带畸变时用不动点迭代反解."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        d = np.asarray(depth, dtype=np.float64)
        xd = (u - self.cx) / self.fx
        yd = (v - self.cy) / self.fy
        if self.has_distortion:
            x, y = xd.copy(), yd.copy()
            for _ in range(iterator):
                r2 = x * x + y * y
                radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
                x, y = xd / radial, yd / radial
            xd, yd = x, y
        P = np.stack([xd * d, yd * d, d], axis=-1)
        return P

    def pixel_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """返回网格化像素坐标 (u, v), 形状均为 (H, W)."""
        u = np.arange(self.width, dtype=np.float64)[None, :].repeat(self.height, 0)
        v = np.arange(self.height, dtype=np.float64)[:, None].repeat(self.width, 1)
        return u, v

    def rays_camera(self) -> np.ndarray:
        """每个像素的相机系单位方向向量, (H, W, 3)."""
        u, v = self.pixel_grid()
        P = self.unproject(u, v, np.ones_like(u))
        n = np.linalg.norm(P, axis=-1, keepdims=True)
        return P / np.maximum(n, 1e-12)


# --------------------------------------------------------------------------- #
# 位姿
# --------------------------------------------------------------------------- #
def to_camera(P_world: np.ndarray, T_c2w: np.ndarray) -> np.ndarray:
    """世界点 -> 相机系点,  T_w2c = inv(T_c2w).

    P_cam = R_c2w^T (P_world - t_c2w)
    """
    P_world = np.asarray(P_world, dtype=np.float64).reshape(-1, 3)
    R_c2w = np.asarray(T_c2w, dtype=np.float64)[:3, :3]
    t_c2w = np.asarray(T_c2w, dtype=np.float64)[:3, 3]
    return (P_world - t_c2w) @ R_c2w


def to_world(P_cam: np.ndarray, T_c2w: np.ndarray) -> np.ndarray:
    """相机系点 -> 世界点. P_world = R_c2w P_cam + t_c2w."""
    P_cam = np.asarray(P_cam, dtype=np.float64).reshape(-1, 3)
    R_c2w = np.asarray(T_c2w, dtype=np.float64)[:3, :3]
    t_c2w = np.asarray(T_c2w, dtype=np.float64)[:3, 3]
    return P_cam @ R_c2w.T + t_c2w


def inv_pose(T: np.ndarray) -> np.ndarray:
    """4x4 刚体变换求逆(解析式, 快速且数值稳定)."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


# --------------------------------------------------------------------------- #
# 数据集容器
# --------------------------------------------------------------------------- #
@dataclass
class FrameData:
    """单帧全部输入。depth 的语义由 `depth_kind` 标注, 不再靠猜。"""

    index: int
    image: Optional[np.ndarray] = None          # (H, W, 3) uint8, 可选
    depth_raw: Optional[np.ndarray] = None      # (H, W) float32, DAv2 原始输出
    depth_kind: str = "relative_disparity"      # disparity | inverse_depth | depth
    mask: Optional[np.ndarray] = None           # (H, W) bool, True = 有效视野
    T_c2w: Optional[np.ndarray] = None          # 4x4 Camera-to-World
    # 逐帧对齐结果(由 depth_align 填写)
    a: float = np.nan
    b: float = np.nan
    fit_ok: bool = False
    fit_info: dict = field(default_factory=dict)
    depth_calib: Optional[np.ndarray] = None    # (H, W) float32, SLAM 尺度, NaN = 无效
