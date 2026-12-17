"""TSDF 单元测试: 用一个解析球面验证几何精度。

目的: 把"TSDF + Marching Cubes"这一段从整条链路里独立出来,
用理想深度图(球面, 无噪声, 无 mask 边界问题)验证:
  1. 单帧融合 + MC 提取的网格应精确落在球面上(误差 << 1 体素);
  2. 未观测区域权重为 0, 不产生任何三角形;
  3. mask 外的像素不发射线, 不会在体素里雕出表面。
"""

from __future__ import annotations

import numpy as np

from .core import CameraModel, to_world
from .meshing import marching_cubes
from .tsdf import SparseVolume, TSDFConfig


def make_sphere_depth(cam: CameraModel, T_c2w: np.ndarray, center,
                      radius) -> np.ndarray:
    """精确球面深度(相机朝 +z).

    返回的是**相机系 z 深度**(不是射线长度) —— 这一点很关键:
    `rays_camera()` 给的是单位方向向量, 其 z 分量 < 1, 若直接返回射线参数 t,
    全图会被按 1/cos 放大(视场边缘约 3%~6%), 与 TSDF 里 "depth = z" 的约定冲突,
    表现为整张深度图系统性偏深、网格沿视线后移。所以这里乘回 dirs_w 的 z 分量。
    """
    rays = cam.rays_camera()
    dirs_w = rays @ T_c2w[:3, :3].T
    o = T_c2w[:3, 3]
    oc = o - np.asarray(center, dtype=np.float64)
    b = dirs_w @ oc
    c = oc @ oc - radius ** 2
    disc = b * b - c
    t = -b - np.sqrt(np.maximum(disc, 0))
    ok = (disc > 0) & (t > 0)
    # rays 是单位向量, 相机系下方向即 rays(局部), 其 z 分量用于把射程换成 z 深度
    z_dir = rays[..., 2]
    d = np.where(ok, t * z_dir, np.nan)
    return d.astype(np.float64)


def sphere_tests(voxel_size: float = 0.02, verbose: bool = True) -> bool:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")

    W, H = 240, 180
    cam = CameraModel(width=W, height=H, fx=200.0, fy=200.0, cx=W / 2, cy=H / 2)
    R = 1.0
    center = np.array([0.0, 0.0, 3.0])
    T = np.eye(4)                      # 相机在世界原点, 朝 +z
    depth = make_sphere_depth(cam, T, center, R)

    # 圆形视野 mask(半径 = 0.45 * min(H, W) 的像素圆)
    yy, xx = np.mgrid[0:H, 0:W]
    mask = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) <= (0.45 * min(H, W)) ** 2

    cfg = TSDFConfig(voxel_size=voxel_size, trunc_voxels=4.0, block_size=8)
    vol = SparseVolume(cfg)
    n = vol.integrate(depth, T, cam, mask)
    check("体素被写入", n > 0, f"{n} voxels")

    F, Wt, origin = vol.dense()
    mesh = marching_cubes(F, Wt, voxel_size, origin, weight_threshold=1.0)
    check("网格非空", not mesh.empty, f"{len(mesh.vertices)} 顶点")

    if not mesh.empty:
        d = np.abs(np.linalg.norm(mesh.vertices - center, axis=1) - R)
        med, p90 = float(np.median(d)), float(np.percentile(d, 90))
        check("顶点到球面中位误差 < 0.6 体素", med < 0.6 * voxel_size,
              f"{med/voxel_size:.3f} voxel")
        check("顶点到球面 P90 < 1.2 体素", p90 < 1.2 * voxel_size,
              f"{p90/voxel_size:.3f} voxel")
        # 圆心方向: 顶点法向应指向球心(朝向判定正确)
        nrm = mesh.vertex_normals()
        to_c = (center[None, :] - mesh.vertices)
        to_c /= np.maximum(np.linalg.norm(to_c, axis=1, keepdims=True), 1e-12)
        agree = float((np.sum(nrm * to_c, axis=1) > 0).mean())
        check("法向朝向球心(内外判定正确) > 95%", agree > 0.95, f"{agree*100:.1f}%")

    # ---- 未观测区域/黑边不产生表面 ----
    # mask 外做一个"全零深度"的干扰帧(mask 全 False), 不应改变体积
    vol2 = SparseVolume(cfg)
    before = len(vol2.blocks)
    zeros = np.zeros_like(depth)
    none_mask = np.zeros_like(mask)
    vol2.integrate(zeros, T, cam, none_mask)
    check("mask 全 False 时不写入体素", len(vol2.blocks) == before,
          f"blocks={len(vol2.blocks)}")

    # 把整张深度图的 mask 外部分设为 0(模拟"黑边当 0 深度"的常见错误),
    # 我们的集成里 mask=0 的像素直接跳过, 网格不应扩展到黑边
    depth_bad = depth.copy()
    depth_bad[~mask] = 0.0
    vol3 = SparseVolume(cfg)
    vol3.integrate(depth_bad, T, cam, mask)
    F3, W3, org3 = vol3.dense()
    mesh3 = marching_cubes(F3, W3, voxel_size, org3, weight_threshold=1.0)
    if not mesh3.empty:
        d3 = np.abs(np.linalg.norm(mesh3.vertices - center, axis=1) - R)
        check("黑边填 0 后网格仍贴合球面", float(np.median(d3)) < 0.6 * voxel_size,
              f"{np.median(d3)/voxel_size:.3f} voxel")

    return ok


if __name__ == "__main__":
    print("TSDF 球面单元测试")
    raise SystemExit(0 if sphere_tests() else 1)
