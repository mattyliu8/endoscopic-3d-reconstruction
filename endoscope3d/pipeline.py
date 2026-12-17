"""端到端流水线.

    图像 -> 圆形视野 mask -> 逐帧尺度对齐(DAv2 <-> OneSLAM) -> TSDF 融合 -> Marching Cubes -> 导出

与文档"按顺序 8 步走"相比, 主要换了三处工程结构:

1. **失败帧不再是"跳过", 而是"先借用、后降级、最后才丢"**(见 depth_align.align_sequence)。
   内镜视频常有快速甩镜/过曝/大片反光, 严格丢帧会在表面留下大洞;
   借用邻近帧参数并标记 fit_source, 让下游能区分"自己拟合"和"借来的"。
2. **TSDF 用稀疏块存储**(见 tsdf.py), 只分配观测到的区域。
   于是"体素网格要覆盖 SLAM 世界系里轨迹和表面的范围"这个需要手工调的参数自动消失了;
   同时纯 python 也能在数百万体素量级上跑动。
3. **每一步都产出可检查的中间结果**: mask 图、对齐散点、深度伪彩、点云叠加、逐帧质量报表。
   出错时能立刻判断是 mask、拟合还是融合的问题, 而不是等到最后看网格变形再猜。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import CameraModel, FrameData, to_world
from .depth_align import AlignConfig, align_sequence, gather_samples
from .mask import EndoscopeMasker, fit_visible_circle, sdf_image
from .meshing import Mesh, marching_cubes
from .tsdf import TSDFConfig, TSDFFusion
from .viz import (downsample, save_depth_png, save_mesh, save_rgb_png,
                  scatter_svg, write_viewer_html)


# --------------------------------------------------------------------------- #
# 配置 / 结果
# --------------------------------------------------------------------------- #
@dataclass
class PipelineConfig:
    mask_mode: str = "per_frame"          # per_frame | fixed
    mask_erode_px: float = 4.0
    allow_ellipse: bool = True
    align: AlignConfig = field(default_factory=AlignConfig)
    depth_model: str = "auto"             # auto | disparity | depth | log_depth
    tsdf: TSDFConfig = field(default_factory=TSDFConfig)
    weight_threshold: float = 1.0
    out_dir: str = "out"
    dump_every: int = 0                   # >0 时每 N 帧导出 rgb/mask/depth 图
    max_view_points: int = 60000


@dataclass
class PipelineResult:
    frames: List[FrameData]
    mesh: Mesh
    fusion: TSDFFusion
    summary: Dict[str, float]
    files: Dict[str, str]

    def quality_table(self) -> str:
        return summary_text(self.frames)


def summary_text(frames: Sequence[FrameData]) -> str:
    header = (f"{'idx':>4} {'fit':>3} {'model':<12} {'n_samp':>6} {'n_inl':>5} "
              f"{'a':>12} {'b':>12} {'resid':>6}  note")
    lines = [header, "-" * len(header)]
    for fr in frames:
        info = fr.fit_info or {}
        lines.append(
            f"{fr.index:4d} {'OK' if fr.fit_ok else 'BAD':>3} {str(fr.depth_kind)[:12]:<12} "
            f"{info.get('n_samples', 0):6d} {info.get('n_inliers', 0):5d} "
            f"{fr.a:12.5g} {fr.b:12.5g} {info.get('residual', float('nan')):6.3f}  "
            f"{info.get('source', '') or ''} "
            f"{'' if fr.fit_ok else info.get('reason', '')}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 阶段化执行(便于在 notebook 里逐段调试)
# --------------------------------------------------------------------------- #
def run_pipeline(frames: Sequence[FrameData],
                 points_world: np.ndarray,
                 cam: CameraModel,
                 cfg: Optional[PipelineConfig] = None,
                 log_fn=print) -> PipelineResult:
    """执行完整重建。frames 需已填好 image(可选) / depth_raw / T_c2w。"""
    st = Pipeline(frames=frames, points_world=points_world, cam=cam,
                  cfg=cfg or PipelineConfig(), log_fn=log_fn)
    st.run_mask()
    st.run_align()
    st.run_fusion()
    return st.finish()


class Pipeline:
    def __init__(self, frames: Sequence[FrameData], points_world: np.ndarray,
                 cam: CameraModel, cfg: PipelineConfig, log_fn=print):
        self.cfg = cfg
        self.cam = cam
        self.frames: List[FrameData] = list(frames)
        self.points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        self.log = log_fn
        self.n_ok = 0
        self.n_fused = 0
        self.sdfs: List[Optional[np.ndarray]] = []
        self.fusion: Optional[TSDFFusion] = None

    # ------------------------------------------------------------ 0) 校验
    def _validate(self) -> None:
        cam = self.cam
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        if not self.frames:
            raise ValueError("没有可用帧")
        for fr in self.frames:
            if fr.depth_raw is None:
                raise ValueError(f"frame {fr.index} 缺少深度")
            if fr.T_c2w is None:
                raise ValueError(f"frame {fr.index} 缺少位姿")
            if tuple(fr.depth_raw.shape) != (cam.height, cam.width):
                raise ValueError(f"frame {fr.index} 深度尺寸 {fr.depth_raw.shape} "
                                 f"与内参 ({cam.height},{cam.width}) 不符")
        self.log(f"[1/6] 输入 {len(self.frames)} 帧 · 图像 {cam.width}x{cam.height} · "
                 f"稀疏点 {len(self.points)}")

    # ------------------------------------------------------------ 1) mask
    def run_mask(self) -> None:
        self._validate()
        cfg, cam = self.cfg, self.cam
        masker = EndoscopeMasker(mode=cfg.mask_mode, erode_px=cfg.mask_erode_px,
                                 allow_ellipse=cfg.allow_ellipse)
        if any(fr.image is None for fr in self.frames):
            self.log("      警告: 缺少图像, 跳过圆形掩膜(全部像素视为有效)")
            for fr in self.frames:
                fr.mask = np.ones((cam.height, cam.width), dtype=bool)
                self.sdfs.append(None)
            return

        if cfg.mask_mode == "fixed":
            idx = np.linspace(0, len(self.frames) - 1,
                              min(5, len(self.frames))).astype(int)
            masker.set_reference([gray_of(self.frames[i].image) for i in idx])
            p = masker._cached
            if p is None:
                raise RuntimeError("固定掩膜初始化失败: 抽样帧都没检测到圆形视野")
            self.log(f"      固定掩膜 cx={p.cx:.1f} cy={p.cy:.1f} "
                     f"rx={p.rx:.1f} ry={p.ry:.1f} 椭圆={p.ndim == 3}")

        for fr in self.frames:
            g = gray_of(fr.image)
            m, fit = masker(g)
            fr.mask = m
            self.sdfs.append(sdf_image(g.shape, fit) if fit is not None else None)
            if m.sum() < 0.05 * m.size:
                self.log(f"      frame {fr.index}: mask 面积异常小 ({m.mean():.3f})")
                fr.mask = np.zeros_like(m)          # 让该帧明确退出融合
        areas = [float(f.mask.mean()) for f in self.frames]
        self.log(f"[2/6] 掩膜完成, 有效面积 均值 {np.mean(areas):.3f} "
                 f"最小 {np.min(areas):.3f}")

    # ------------------------------------------------------------ 2) 对齐
    def run_align(self) -> None:
        self.frames = list(align_sequence(
            self.frames, self.points, self.cam, sdfs=self.sdfs,
            cfg=self.cfg.align, model=self.cfg.depth_model, log_fn=self.log))
        self.n_ok = sum(1 for f in self.frames if f.fit_ok)
        self.log(f"[3/6] 尺度对齐: {self.n_ok}/{len(self.frames)} 帧可用")
        if self.n_ok == 0:
            raise RuntimeError("没有帧通过尺度拟合: 检查位姿方向(c2w/w2c)、"
                               "DAv2 输出含义、内参、mask")
        dist: Dict[str, int] = {}
        borrowed = 0
        for f in self.frames:
            if f.fit_ok:
                dist[f.depth_kind] = dist.get(f.depth_kind, 0) + 1
                if str(f.fit_info.get("source", "")).startswith("borrowed"):
                    borrowed += 1
        self.log(f"      模型分布 {dist} · 借用参数 {borrowed} 帧")

    # ------------------------------------------------------------ 3) 融合
    def run_fusion(self) -> None:
        self.fusion = TSDFFusion(self.cfg.tsdf)
        for fr in self.frames:
            if not fr.fit_ok or fr.depth_calib is None:
                continue
            if fr.mask is None or fr.mask.sum() == 0:
                continue
            self.fusion.add_frame(fr.depth_calib, fr.T_c2w, self.cam, fr.mask, fr.index)
            self.n_fused += 1
        self.log(f"[4/6] TSDF: {self.n_fused} 帧融合 · 活跃块 "
                 f"{len(self.fusion.volume.blocks)}")
        if self.n_fused == 0:
            raise RuntimeError("没有帧被融合")

    # ------------------------------------------------------------ 4) 网格 + 导出
    def finish(self) -> PipelineResult:
        cfg = self.cfg
        F, Wt, origin_voxel = self.fusion.volume.dense()
        known_ratio = float((Wt >= cfg.weight_threshold).mean())
        self.log(f"      稠密数组 {F.shape} · 已知体素 {known_ratio * 100:.2f}%")
        mesh = marching_cubes(F, Wt, cfg.tsdf.voxel_size, origin_voxel,
                              weight_threshold=cfg.weight_threshold)
        self.log(f"[5/6] 网格 {len(mesh.vertices)} 顶点 / {len(mesh.faces)} 面")

        files: Dict[str, str] = {}
        self._export_mesh(mesh, files)
        self._export_viewer(mesh, files)
        self._export_scatter(files)
        self._export_report(mesh, files)
        self._export_frames(files)

        summary = {
            "frames": len(self.frames), "usable": self.n_ok, "fused": self.n_fused,
            "vertices": len(mesh.vertices), "faces": len(mesh.faces),
            "voxel_size": cfg.tsdf.voxel_size, "known_ratio": known_ratio,
        }
        self.log(f"[6/6] 完成, 输出目录 {cfg.out_dir}")
        return PipelineResult(self.frames, mesh, self.fusion, summary, files)

    # ---- 导出细节 ----
    def _export_mesh(self, mesh: Mesh, files: Dict[str, str]) -> None:
        if mesh.empty:
            return
        p = os.path.join(self.cfg.out_dir, "reconstruction.ply")
        save_mesh(p, mesh)
        files["mesh_ply"] = p

    def _export_viewer(self, mesh: Mesh, files: Dict[str, str]) -> None:
        cfg = self.cfg
        layers = []
        step = max(1, len(self.frames) // 6)
        for fr in self.frames[::step]:
            if fr.fit_ok and fr.depth_calib is not None and fr.mask is not None:
                pts = backproject(fr, self.cam, stride=6)
                if len(pts):
                    layers.append({"points": pts, "color": "#7fd1ff", "size": 1.5})
        if len(self.points):
            layers.append({"points": self.points, "color": "#ff9f43", "size": 2.2})
        if not mesh.empty:
            layers.append({"points": mesh.vertices, "color": "#cfd8e3", "size": 1.2})
        if not layers:
            return
        traj = np.array([f.T_c2w[:3, 3] for f in self.frames])
        paths = [{"points": traj, "color": "#ffe066"}] if len(traj) > 1 else None
        p = os.path.join(cfg.out_dir, "viewer.html")
        write_viewer_html(
            p,
            [dict(L, points=downsample(L["points"], cfg.max_view_points)) for L in layers],
            title="内镜重建 · 校准点云 / SLAM 稀疏点 / 网格",
            paths=paths,
            stats=(f"帧 {len(self.frames)} · 可用 {self.n_ok} · "
                   f"顶点 {len(mesh.vertices)} · 青色=校准深度 橙色=SLAM点 灰色=网格"))
        files["viewer_html"] = p

    def _export_scatter(self, files: Dict[str, str]) -> None:
        ok = [f for f in self.frames if f.fit_ok and f.depth_calib is not None]
        if not ok:
            return
        pick: Dict[int, FrameData] = {}
        for fr in sorted(ok, key=lambda f: f.fit_info.get("residual", 0))[:1]:
            pick[fr.index] = fr
        for fr in sorted(ok, key=lambda f: -f.fit_info.get("residual", 0))[:1]:
            pick[fr.index] = fr
        chunks = []
        for fr in pick.values():
            r, z = sample_pairs(fr, self.cam, self.points)
            if len(r) < 3:
                continue
            if fr.depth_kind == "disparity":
                x, y, ylabel = r, 1.0 / z, "1/z (SLAM 单位)"
            elif fr.depth_kind == "log_depth":
                x, y, ylabel = r, np.log(z), "log z (SLAM 单位)"
            else:
                x, y, ylabel = r, z, "z (SLAM 单位)"
            A = np.polyfit(x, y, 1)
            res = fr.fit_info.get("residual", 0.0)
            chunks.append(scatter_svg(x, y, A[0], A[1],
                                      f"frame {fr.index} · {fr.depth_kind} · "
                                      f"a={fr.a:.4g} b={fr.b:.4g} res={res:.3f}",
                                      ylabel=ylabel))
        if not chunks:
            return
        p = os.path.join(self.cfg.out_dir, "alignment_scatter.html")
        with open(p, "w", encoding="utf-8") as f:
            f.write("<html><head><meta charset='utf-8'><title>尺度对齐检验</title>"
                    "<style>body{margin:0;padding:10px;background:#f7f9fc;"
                    "font-family:system-ui}div{display:inline-block;margin:6px;"
                    "background:#fff;border:1px solid #dde3ea;border-radius:10px}"
                    "</style></head><body>"
                    + "".join(f"<div>{c}</div>" for c in chunks) + "</body></html>")
        files["alignment_html"] = p

    def _export_report(self, mesh: Mesh, files: Dict[str, str]) -> None:
        p = os.path.join(self.cfg.out_dir, "quality_report.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"frames={len(self.frames)} usable={self.n_ok} "
                    f"fused={self.n_fused}\n")
            f.write(f"voxel_size={self.cfg.tsdf.voxel_size} "
                    f"trunc={self.cfg.tsdf.trunc_voxels}*voxel\n")
            f.write(f"mesh vertices={len(mesh.vertices)} faces={len(mesh.faces)}\n\n")
            f.write(summary_text(self.frames))
            f.write("\n")
        files["report_txt"] = p

    def _export_frames(self, files: Dict[str, str]) -> None:
        if self.cfg.dump_every <= 0:
            return
        d = os.path.join(self.cfg.out_dir, "frames")
        os.makedirs(d, exist_ok=True)
        for fr in self.frames[::self.cfg.dump_every]:
            if fr.image is not None:
                save_rgb_png(os.path.join(d, f"{fr.index:05d}_rgb.png"), fr.image)
                save_rgb_png(os.path.join(d, f"{fr.index:05d}_mask.png"),
                             np.stack([fr.mask.astype(np.uint8) * 255] * 3, -1))
            if fr.depth_calib is not None:
                save_depth_png(os.path.join(d, f"{fr.index:05d}_depth.png"),
                               fr.depth_calib, fr.mask)
        files["frames_dir"] = d


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def gray_of(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32)
    return (0.299 * img[..., 0] + 0.587 * img[..., 1]
            + 0.114 * img[..., 2]).astype(np.float32)


def backproject(fr: FrameData, cam: CameraModel, stride: int = 4) -> np.ndarray:
    """校准深度图 -> 世界点云(只取 mask 内有效像素)."""
    d = fr.depth_calib
    if d is None:
        return np.zeros((0, 3))
    u, v = cam.pixel_grid()
    u, v, d = u[::stride, ::stride], v[::stride, ::stride], d[::stride, ::stride]
    m = fr.mask[::stride, ::stride] if fr.mask is not None else np.ones(d.shape, bool)
    ok = np.isfinite(d) & m
    if not ok.any():
        return np.zeros((0, 3))
    P = cam.unproject(u[ok], v[ok], d[ok])
    return to_world(P, fr.T_c2w)


def sample_pairs(fr: FrameData, cam: CameraModel, points_world: np.ndarray,
                 cfg: Optional[AlignConfig] = None) -> Tuple[np.ndarray, np.ndarray]:
    """按与拟合完全相同的过滤规则重采样 (r, z), 用于画散点验证."""
    cfg = cfg or AlignConfig()
    gray = gray_of(fr.image) if fr.image is not None else None
    sdf = None
    if fr.mask is not None:
        fit = fit_visible_circle(fr.mask)
        sdf = sdf_image(fr.mask.shape, fit) if fit is not None else None
    r, z, _ = gather_samples(fr.depth_raw, fr.mask, sdf, fr.T_c2w,
                             points_world, cam, cfg, gray)
    return r, z
