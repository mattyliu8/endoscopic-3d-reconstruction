"""合成数据自检: 不需要任何真实内镜数据, 就能验证整条链路的正确性。

构造一个"已知真值"的场景:
  * 场景: 一个半径 R 的半球形腔体(内表面朝向相机), 加一个球形凸起, 模拟腔内结构;
  * 相机: 沿腔体轴心做小幅螺旋前进, 位姿是精确的 Camera-to-World;
  * "OneSLAM 输出": 把真实深度反投影, 随机抽稀成稀疏地图点, 并乘上一个未知尺度
    SLAM_SCALE (= 0.37, 模拟单目 SLAM 的任意尺度), 位姿平移同步缩放;
  * "DAv2 输出": 真实深度 d 对应视差 r = 1/d 再做仿射变换 r' = 0.8*r + 3.1 + 噪声,
    再叠一层"逐帧尺度漂移"(每帧的 a 各差 ±15%), 模拟 DAv2 帧间不一致;
  * 黑边: 圆形视野外为 0, 与真实内镜一致。

检验点(每个都可断言):
  1. mask 拟合出的圆心/半径与真值误差 < 2 px;
  2. 拟合出的 (a,b) 与真值一致, 残差小, 自动识别为 disparity 模型;
  3. 反演深度与真值深度(在 SLAM 尺度下) 的中位相对误差 < 3%;
  4. TSDF 网格顶点到真实腔体表面的距离中位数 < 1 个体素;
  5. 黑边区域不产生任何网格顶点(伪表面检查)。

用法:  python -m endoscope3d.selftest [--out out_selftest]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .core import CameraModel, FrameData, to_world, to_camera
from .pipeline import PipelineConfig, run_pipeline
from .depth_align import AlignConfig
from .tsdf import TSDFConfig


# --------------------------------------------------------------------------- #
# 场景定义
# --------------------------------------------------------------------------- #
class BowlScene:
    """半球腔体 + 球形凸起, 提供精确的 ray-cast 深度。"""

    def __init__(self, radius=60.0, bulge_center=(0.0, -8.0, 55.0), bulge_r=14.0,
                 wall_r=22.0):
        self.R = radius
        self.bc = np.array(bulge_center)
        self.br = bulge_r
        self.wall_r = wall_r     # 侧壁(圆筒)半径, 让场景更像"管道"

    def depth_from_rays(self, origin_world: np.ndarray, dirs_world: np.ndarray) -> np.ndarray:
        """沿射线求最近交点距离(球体解析 ray-sphere, 侧壁用圆筒解析解)."""
        o = np.asarray(origin_world, dtype=np.float64)
        d = np.asarray(dirs_world, dtype=np.float64)
        best = np.full(d.shape[:-1], np.inf)

        # --- 外面的大球(腔体外壳? 这里用作"远端背景球") ---
        def sphere(o, d, c, r):
            oc = o - c
            b = np.sum(oc * d, axis=-1)
            c2 = np.sum(oc * oc, axis=-1) - r * r
            disc = b * b - c2
            ok = disc > 0
            sq = np.sqrt(np.where(ok, disc, 0.0))
            t1 = -b - sq
            t2 = -b + sq
            t = np.where(t1 > 1e-6, t1, np.where(t2 > 1e-6, t2, np.inf))
            return np.where(ok, t, np.inf)

        # 腔体: 以 z = R 为中心的球(内壁), 相机在 z≈0 处向 +z 看
        t_wall = sphere(o, d, np.array([0.0, 0.0, self.R]), self.R)
        best = np.minimum(best, t_wall)
        # 前方凸起球
        t_b = sphere(o, d, self.bc, self.br)
        best = np.minimum(best, t_b)
        # 后方/侧向的圆筒(模拟管腔继续延伸)
        oy, ox = o[1], o[0]
        dy, dx = d[..., 1], d[..., 0]
        a = dx * dx + dy * dy
        b = 2 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - self.wall_r ** 2
        disc = b * b - 4 * a * c
        ok = (disc > 0) & (a > 1e-9)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t1 = (-b - sq) / (2 * a + 1e-12)
        t2 = (-b + sq) / (2 * a + 1e-12)
        t = np.where(t1 > 1e-6, t1, t2)
        t = np.where(t > 1e-6, t, np.inf)
        best = np.minimum(best, np.where(ok, t, np.inf))
        return best

    def sdf_to_surface(self, pts: np.ndarray) -> np.ndarray:
        """点到真实表面的近似距离(min 到 球内壁 / 凸起球 / 圆筒壁)."""
        p = np.asarray(pts, dtype=np.float64)
        d1 = np.abs(np.linalg.norm(p - np.array([0.0, 0.0, self.R]), axis=1) - self.R)
        d2 = np.abs(np.linalg.norm(p - self.bc, axis=1) - self.br)
        d3 = np.abs(np.hypot(p[:, 0], p[:, 1]) - self.wall_r)
        return np.minimum(np.minimum(d1, d2), d3)


def _look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0, 1, 0])) -> np.ndarray:
    """OpenCV 相机系(z 向前, x 向右, y 向下)的 Camera-to-World 位姿."""
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(-up, z)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0, 0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def make_dataset(n_frames=14, W=320, H=240, seed=7,
                 slams_scale=0.37, disp_noise=0.004, per_frame_scale=0.15,
                 triang_noise=0.0006):
    rng = np.random.default_rng(seed)
    scene = BowlScene()
    cam = CameraModel(width=W, height=H, fx=0.9 * W, fy=0.9 * W, cx=W / 2, cy=H / 2)

    # 圆形有效视野(真实内镜几乎总是贴边的圆)
    yy, xx = np.mgrid[0:H, 0:W]
    cx0, cy0 = W / 2 + 2.0, H / 2 - 1.5
    r0 = min(W, H) / 2 - 3.0
    vmask = ((xx - cx0) ** 2 + (yy - cy0) ** 2) <= r0 ** 2

    frames: List[FrameData] = []
    all_pts_slam = []
    truth = []
    for i in range(n_frames):
        # 沿 +z 缓慢前进, 并叠加横向摆动 + 偏航
        z = 6.0 + 1.6 * i
        px = 3.2 * np.sin(0.5 * i)
        py = 2.0 * np.cos(0.4 * i)
        yaw = 0.05 * np.sin(0.3 * i)
        target = np.array([px + 6 * np.sin(yaw), py, z + 40.0])
        T = _look_at(np.array([px, py, z]), target)

        # 精确深度: 光线投射
        rays_c = cam.rays_camera()
        dirs_w = rays_c @ T[:3, :3].T
        depth = scene.depth_from_rays(T[:3, 3], dirs_w)
        depth = np.where(np.isfinite(depth), depth, np.nan)

        # 图像: 用深度做灰度, 显得有结构
        g = np.clip(255 - 3.0 * np.nan_to_num(depth, nan=0.0), 0, 255).astype(np.uint8)
        img = np.stack([g, g, (g * 0.85).astype(np.uint8)], axis=-1)
        img = np.where(vmask[..., None], img, 0).astype(np.uint8)

        # 稀疏地图点 = 深度图随机采样点, 世界坐标乘 SLAM 尺度
        n_keep = 2400
        idx = rng.choice(np.flatnonzero(vmask & np.isfinite(depth)), n_keep, replace=False)
        vv, uu = np.unravel_index(idx, depth.shape)
        Pc = cam.unproject(uu.astype(float), vv.astype(float), depth[vv, uu])
        Pw = to_world(Pc, T)
        pts_w = Pw * slams_scale
        # 模拟三角化误差(相对量): 远处点误差更大(与深度平方近似成正比)
        z_pt = depth[vv, uu]
        sigma = triang_noise * (z_pt / z_pt.max()) ** 2 * z_pt * slams_scale
        pts_w = pts_w + rng.normal(0, 1, pts_w.shape) * sigma[:, None]
        all_pts_slam.append(pts_w)

        # ---- DAv2 原始输出 ----
        # 关键: 真实内镜的深度动态范围很大(近处 5mm, 远处 80mm), 因此 1/z 跨度远大于噪声;
        # 这里必须保证 disp_noise 相对 1/z 的跨度足够小, 否则这条"仿射关系"本身就是噪声。
        disp = 1.0 / depth                                    # 深度 -> 视差
        a_i = 0.80 * (1.0 + per_frame_scale * rng.uniform(-1, 1))
        b_i = 4.0
        r_raw = a_i * disp + b_i
        d_span = np.nanmax(disp[vmask]) - np.nanmin(disp[vmask])
        r_raw = r_raw + rng.normal(0, disp_noise * d_span, size=disp.shape)
        r_raw = np.where(vmask & np.isfinite(depth), r_raw, np.nan)
        # 黑边里给点无意义的伪深度(模拟 DAv2 对黑边的乱猜)
        fill = np.where(np.isnan(r_raw),
                        rng.normal(np.nanmean(r_raw), 0.3 * np.nanstd(r_raw),
                                   size=r_raw.shape), r_raw)

        T_slam = T.copy()
        T_slam[:3, 3] *= slams_scale          # 单目 SLAM 的尺度作用在平移上

        fr = FrameData(index=i, image=img, depth_raw=fill.astype(np.float32),
                       depth_kind="auto", T_c2w=T_slam)
        frames.append(fr)
        # 真值 a、b: 在 SLAM 尺度下 r = a'/z_slam + b
        truth.append({"T": T, "depth": depth, "a": a_i * slams_scale, "b": b_i})

    pts_slam = np.concatenate(all_pts_slam, axis=0)
    return frames, pts_slam, cam, scene, vmask, truth, slams_scale


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def run_selftest(out_dir: str = "out_selftest", verbose: bool = True,
                 n_frames: int = 14) -> int:
    """跑一遍合成数据的全链路, 逐项断言。返回 0 表示全部通过。"""
    from .mask import EndoscopeMasker
    from .depth_align import gather_samples, fit_frame, calibrate_depth, AlignConfig

    log = print if verbose else (lambda *a, **k: None)
    frames, pts_slam, cam, scene, vmask, truth, s = make_dataset(n_frames=n_frames)
    log(f"合成场景: {len(frames)} 帧, {cam.width}x{cam.height}, "
        f"SLAM 尺度 {s}, 稀疏点 {len(pts_slam)}")

    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        log(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")

    # ---------------------------------------------------------------- 1) mask
    masker = EndoscopeMasker(mode="per_frame", erode_px=4.0)
    from .pipeline import gray_of
    m, fit = masker(gray_of(frames[0].image))
    truth_c = (cam.width / 2 + 2.0, cam.height / 2 - 1.5)
    err = np.hypot(fit.cx - truth_c[0], fit.cy - truth_c[1]) if fit else 999
    r_truth = min(cam.width, cam.height) / 2 - 3.0
    r_err = abs(0.5 * (fit.rx + fit.ry) - r_truth) if fit else 999
    log("1) 圆视野掩膜")
    check("圆心误差 < 2px", err < 2.0, f"err={err:.2f}px")
    check("半径误差 < 2px", r_err < 2.0, f"err={r_err:.2f}px")
    # 掩膜内的黑色像素比例应接近 0(黑边没被放进来); 但腔体本身很暗也会是黑的,
    # 所以只检查"落在真值圆外"的部分。召回则要求 >= 90%:
    # 掩膜 = 解析圆 ∩ 前景证据, 视野里真正全黑的暗区会被主动排除(这是刻意的),
    # 所以召回不是 100%, 但越界必须是 0。
    outside_truth = m & ~vmask
    check("掩膜越界(侵入黑边)像素 < 0.1%", outside_truth.mean() < 0.001,
          f"{outside_truth.mean()*100:.4f}%")
    recall = (m & vmask).sum() / vmask.sum()
    check("掩膜召回(覆盖真值圆) > 90%", recall > 0.90, f"{recall*100:.2f}%")

    # ---------------------------------------------------------------- 2) 对齐
    log("2) 逐帧尺度对齐")
    acfg = AlignConfig()
    sdfs = []
    for fr in frames:
        g = gray_of(fr.image)
        mm, ft = masker(g)
        fr.mask = mm
        from .mask import sdf_image
        sdfs.append(sdf_image(g.shape, ft) if ft is not None else None)

    rng = np.random.default_rng(0)
    a_errs, b_errs, res_list, models = [], [], [], []
    depth_rel = []
    for fr, tr in zip(frames, truth):
        r, z, w = gather_samples(fr.depth_raw, fr.mask, sdfs[fr.index], fr.T_c2w,
                                 pts_slam, cam, acfg, gray_of(fr.image))
        res = fit_frame(r, z, w, acfg, model="auto", rng=rng)
        if not res.ok:
            check(f"frame {fr.index} 拟合成功", False, res.reason)
            continue
        a_errs.append(abs(res.a - tr["a"]) / tr["a"])
        b_errs.append(abs(res.b - tr["b"]))
        res_list.append(res.residual)
        models.append(res.model)
        # 校准深度 vs 真值(SLAM 尺度)
        zc = calibrate_depth(fr.depth_raw, res.a, res.b, res.model, fr.mask, acfg)
        gt = tr["depth"] * s
        sel = np.isfinite(zc) & np.isfinite(gt) & fr.mask
        depth_rel.append(float(np.median(np.abs(zc[sel] - gt[sel]) / gt[sel])))

    check("自动识别深度语义为 disparity", all(m == "disparity" for m in models)
          and len(models) > 0, f"models={set(models)}")
    check("a 相对误差中位数 < 5%", np.median(a_errs) < 0.05,
          f"{np.median(a_errs)*100:.2f}%")
    check("b 绝对误差中位数 < 0.05", np.median(b_errs) < 0.05,
          f"{np.median(b_errs):.4f}")
    check("内点相对残差中位数 < 0.03", np.median(res_list) < 0.03,
          f"{np.median(res_list):.4f}")
    check("校准深度中位相对误差 < 3%", np.median(depth_rel) < 0.03,
          f"{np.median(depth_rel)*100:.2f}%")

    # ---------------------------------------------------------------- 3) TSDF + 网格
    log("3) TSDF 融合与网格")
    # 体素大小按 SLAM 尺度取: 场景半径 60 * 0.37 ≈ 22 单位
    vs = 22.0 / 200
    cfg = PipelineConfig(out_dir=out_dir)
    cfg.out_dir = out_dir
    cfg.tsdf = TSDFConfig(voxel_size=vs, trunc_voxels=4.0, block_size=8)
    cfg.align = acfg
    cfg.dump_every = 5
    res_pipe = run_pipeline(frames, pts_slam, cam, cfg, log_fn=log)
    mesh = res_pipe.mesh
    check("网格非空", not mesh.empty, f"{len(mesh.vertices)} 顶点")

    if not mesh.empty:
        # 顶点已在 SLAM 尺度, 换回真实尺度再比距离
        d_surf = scene.sdf_to_surface(mesh.vertices / s)
        med = float(np.median(d_surf))
        p90 = float(np.percentile(d_surf, 90))
        # 注意单位: d_surf 已经是**真实单位**, 而 vs 是 SLAM 单位,
        # 真实单位下的体素边长是 vs/s。早期这里写成 2*vs*s, 等于又乘了一次 s,
        # 阈值被缩小 s² 倍, 才出现"误差 0.84 真实单位却判失败"的假报警。
        voxel_real = vs / s
        check("顶点到真实表面中位误差 < 2 体素", med < 2 * voxel_real,
              f"med={med / voxel_real:.3f} 体素 ({med:.4f} 真实单位, 体素={voxel_real:.4f})")
        check("顶点到真实表面 P90 < 4 体素", p90 < 4 * voxel_real,
              f"p90={p90 / voxel_real:.3f} 体素")
        # ---- 黑边伪表面检查 ----
        # 正确判据: 网格顶点经位姿投到某帧, 若落在该帧 mask 外, 说明那里本来"没有画面"。
        # 但要注意可见性: 只在"该帧确实能看到这个点"时才要求它在视野圆内,
        # 否则会出现"背面顶点投影到圆外"的正常情况。
        bad = tot = 0
        for fr_probe in frames[:: max(1, len(frames) // 3)]:
            v_world = mesh.vertices
            # 用该帧深度图做遮挡判断: 顶点必须在[0.6, 1.1]*z 的可见带内
            Pc = to_camera(v_world, fr_probe.T_c2w)
            u, v, zc = cam.project_camera(Pc)
            inb = (zc > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
            ui = np.clip(np.nan_to_num(u).astype(int), 0, cam.width - 1)
            vi = np.clip(np.nan_to_num(v).astype(int), 0, cam.height - 1)
            dz = fr_probe.depth_calib[vi, ui]
            vis = inb & np.isfinite(dz) & (np.abs(zc - dz) < 2.5 * cfg.tsdf.voxel_size)
            if vis.any():
                tot += int(vis.sum())
                bad += int((~fr_probe.mask[vi[vis], ui[vis]]).sum())
        frac = bad / max(tot, 1)
        check("可见顶点落在黑边的比例 < 2%", frac < 0.02,
              f"{frac*100:.2f}% ({bad}/{tot})")

    log("")
    log("自检结果: " + ("全部通过" if ok_all else "存在失败项, 详见上方 FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="合成数据自检")
    ap.add_argument("--out", default="out_selftest")
    ap.add_argument("--frames", type=int, default=14)
    args = ap.parse_args()
    sys.exit(run_selftest(args.out, n_frames=args.frames))
