"""命令行入口: python -m endoscope3d.<...>

用法
----
1. 完整重建(内镜视频 + OneSLAM 位姿 + DepthAnythingV2 深度 -> 网格):

    python -m endoscope3d.cli run \
        --images  data/frames_imgs \
        --depths  data/frames_depths \
        --poses   data/poses.txt \
        --camera  data/camera.yaml \
        --points  data/sparse_points.ply \
        --out     out \
        --voxel   0.002 \
        --baseline 5.0

2. 只跑掩膜(检查圆形视野检测是否稳定):

    python -m endoscope3d.cli mask --images data/frames_imgs --out out_mask

3. 只跑尺度对齐(先看 r ~ f(1/Z) 散点图, 判断 DAv2 到底输出什么):

    python -m endoscope3d.cli align --images ... --depths ... --poses ... \
        --camera ... --points ... --out out_align

4. 自检(合成数据, 无需任何输入文件):

    python -m endoscope3d.cli selftest
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Sequence

import numpy as np

from .core import CameraModel
from .io_utils import build_frames, load_camera, load_points, load_poses
from .mask import EndoscopeMasker
from .depth_align import AlignConfig, align_sequence
from .pipeline import PipelineConfig, run_pipeline
from .tsdf import TSDFConfig
from .viz import save_depth_png, save_rgb_png, scatter_svg


def _log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
def _load_common(args):
    poses = load_poses(args.poses, convention=args.pose_convention) if args.poses else None
    frames = build_frames(args.images, args.depths, poses,
                          max_frames=args.max_frames, stride=args.stride)
    cam = load_camera(args.camera) if args.camera else None
    if cam is None:
        # 没给相机文件时, 用图像尺寸 + 保守内参(视场约 90 度), 并明确警告
        h, w = frames[0].image.shape[:2]
        f = 0.5 * max(w, h)
        cam = CameraModel(width=w, height=h, fx=f, fy=f, cx=w / 2.0, cy=h / 2.0)
        _log(f"[warn] 未提供相机内参, 使用占位值 fx=fy={f:.1f}, cx,cy=({w/2},{h/2})。"
             f"尺度与几何都会不准, 请务必用真实标定参数重跑。")
    pts = load_points(args.points, max_points=args.max_points) if args.points else None
    return frames, cam, pts


def cmd_run(args) -> int:
    frames, cam, pts = _load_common(args)
    if pts is None:
        _log("[error] run 需要 SLAM 稀疏地图点(--points) 才能做逐帧尺度对齐")
        return 2

    cfg = PipelineConfig()
    cfg.mask_mode = args.mask_mode
    cfg.mask_erode_px = args.mask_erode_px
    cfg.allow_ellipse = not args.no_ellipse
    cfg.depth_model = args.depth_model
    cfg.out_dir = args.out
    cfg.dump_every = args.dump_every
    cfg.weight_threshold = args.weight_threshold
    cfg.tsdf = TSDFConfig(
        voxel_size=args.voxel,
        trunc_voxels=args.trunc_voxels,
        block_size=args.block_size,
        euclidean_sdf=not args.projective_sdf,
    )

    acfg = AlignConfig()
    if args.min_samples is not None:
        acfg.min_samples = args.min_samples
    cfg.align = acfg

    res = run_pipeline(frames, pts, cam, cfg, log_fn=_log)
    _log("")
    _log(res.quality_table())
    _log("")
    for name, path in res.files.items():
        _log(f"  {name:<16} {path}")
    return 0 if not res.mesh.empty else 3


def cmd_mask(args) -> int:
    frames = build_frames(args.images, None, None,
                          max_frames=args.max_frames, stride=args.stride)
    os.makedirs(args.out, exist_ok=True)
    masker = EndoscopeMasker(mode=args.mask_mode, erode_px=args.mask_erode_px,
                             allow_ellipse=not args.no_ellipse)
    if args.mask_mode == "fixed":
        from .pipeline import gray_of
        idx = np.linspace(0, len(frames) - 1, min(5, len(frames))).astype(int)
        masker.set_reference([gray_of(frames[i].image) for i in idx])
    ratios = []
    for i, fr in enumerate(frames):
        img = fr.image if fr.image is not None else np.zeros((8, 8, 3), np.uint8)
        from .pipeline import gray_of
        m, fit = masker(gray_of(img))
        ratios.append(float(m.mean()))
        if args.dump_every and i % args.dump_every == 0:
            save_rgb_png(os.path.join(args.out, f"frame_{i:04d}_rgb.png"), img)
            save_rgb_png(os.path.join(args.out, f"frame_{i:04d}_mask.png"),
                         np.repeat(m[..., None], 3, axis=2).astype(np.uint8) * 255)
    fit = masker._cached
    _log(f"掩膜: {len(frames)} 帧, 有效面积 均值 {np.mean(ratios):.3f} "
         f"最小 {np.min(ratios):.3f} 最大 {np.max(ratios):.3f}")
    if ratios and np.min(ratios) < 0.5 * np.mean(ratios):
        _log("[warn] 某些帧的有效面积明显偏小, 可能是暗帧或视野检测失败, "
             "建议检查 --dump-every 输出的 mask 图")
    if fit is not None:
        _log(f"最后一次检测: 圆心 ({fit.cx:.2f}, {fit.cy:.2f})  "
             f"半径 ({fit.rx:.2f}, {fit.ry:.2f})  角度 {np.degrees(fit.theta):.2f} deg")
    return 0


def cmd_align(args) -> int:
    frames, cam, pts = _load_common(args)
    if pts is None:
        _log("[error] align 需要 SLAM 稀疏地图点(--points)")
        return 2
    os.makedirs(args.out, exist_ok=True)
    masker = EndoscopeMasker(mode=args.mask_mode, erode_px=args.mask_erode_px,
                             allow_ellipse=not args.no_ellipse)
    from .pipeline import gray_of
    sdfs = []
    for fr in frames:
        if fr.image is not None:
            m, fit = masker(gray_of(fr.image))
            fr.mask = m
            from .mask import sdf_image
            sdfs.append(sdf_image(m.shape, fit) if fit is not None else None)
        else:
            fr.mask = np.ones((cam.height, cam.width), dtype=bool)
            sdfs.append(None)

    acfg = AlignConfig()
    if args.min_samples is not None:
        acfg.min_samples = args.min_samples
    frames = align_sequence(frames, pts, cam, sdfs=sdfs, cfg=acfg,
                            model=args.depth_model, log_fn=_log)

    ok = 0
    for fr in frames:
        info = fr.fit_info or {}
        flag = "OK " if fr.fit_ok else "BAD"
        _log(f"frame {fr.index:04d} {flag} model={info.get('model', '-'):<10s} "
             f"n={info.get('n_samples', 0):6d} inl={info.get('n_inliers', 0):5d} "
             f"a={fr.a:+.6g} b={fr.b:+.6g} resid={info.get('residual', float('nan')):.5f}"
             f"  {info.get('reason', '')}")
        ok += int(fr.fit_ok)
        # 每 N 帧一张 r ~ 1/Z 散点图, 用来人工判断模型选得对不对
        if args.dump_every and fr.index % args.dump_every == 0 and fr.fit_ok:
            from .pipeline import sample_pairs
            rv, z1 = sample_pairs(fr, cam, pts, stride=1)
            if len(rv) > 10:
                path = os.path.join(args.out, f"scatter_{fr.index:04d}.svg")
                scatter_svg(path, z1, rv, fr.a, fr.b,
                            title=f"frame {fr.index}  r vs 1/Z  (model={info.get('model')})")
    _log(f"对齐成功 {ok}/{len(frames)} 帧")
    return 0 if ok else 3


def cmd_selftest(args) -> int:
    from .selftest import run_selftest
    ok = run_selftest(out_dir=args.out)
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m endoscope3d.cli",
        description="内镜视频 -> 三维重建(OneSLAM 位姿 + DepthAnythingV2 深度 + TSDF + Marching Cubes)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_io(sp, need_points=True, need_depths=False):
        sp.add_argument("--images", help="RGB 帧目录")
        if need_depths:
            sp.add_argument("--depths", help="DAv2 深度(.npy/.npz/.png/.tif)目录")
        sp.add_argument("--poses", help="SLAM 位姿(TUM txt / 每行 4x4 / npy)")
        sp.add_argument("--camera", help="相机内参(yaml/json/txt)")
        if need_points:
            sp.add_argument("--points", help="SLAM 稀疏地图点(.npy/.ply/.txt/.obj)")
        sp.add_argument("--max-points", type=int, default=300000)
        sp.add_argument("--max-frames", type=int, default=None)
        sp.add_argument("--stride", type=int, default=1, help="抽帧步长")
        sp.add_argument("--mask-mode", default="per_frame", choices=["per_frame", "fixed"])
        sp.add_argument("--mask-erode-px", type=float, default=4.0)
        sp.add_argument("--no-ellipse", action="store_true", help="只拟合圆, 不拟合椭圆")
        sp.add_argument("--dump-every", type=int, default=0)
        sp.add_argument("--out", default="out")

    r = sub.add_parser("run", help="完整重建")
    add_io(r, need_points=True, need_depths=True)
    r.add_argument("--pose-convention", default="c2w", choices=["c2w", "w2c"])
    r.add_argument("--depth-model", default="auto",
                   choices=["auto", "disparity", "depth", "log_depth"])
    r.add_argument("--voxel", type=float, default=0.002,
                   help="体素边长(SLAM 尺度单位)。内镜常用 1~4 mm")
    r.add_argument("--trunc-voxels", type=float, default=4.0)
    r.add_argument("--block-size", type=int, default=8)
    r.add_argument("--weight-threshold", type=float, default=1.0)
    r.add_argument("--projective-sdf", action="store_true",
                   help="用投影式 sdf=z-d(更快, 掠射区偏胖), 默认用欧氏切平面距离")
    r.add_argument("--min-samples", type=int, default=None)
    r.set_defaults(func=cmd_run)

    m = sub.add_parser("mask", help="只做圆形视野掩膜")
    m.add_argument("--images", required=True)
    m.add_argument("--mask-mode", default="per_frame", choices=["per_frame", "fixed"])
    m.add_argument("--mask-erode-px", type=float, default=4.0)
    m.add_argument("--no-ellipse", action="store_true")
    m.add_argument("--max-frames", type=int, default=None)
    m.add_argument("--stride", type=int, default=1)
    m.add_argument("--dump-every", type=int, default=10)
    m.add_argument("--out", default="out_mask")
    m.set_defaults(func=cmd_mask)

    a = sub.add_parser("align", help="只做逐帧尺度对齐 + 散点图")
    add_io(a, need_points=True, need_depths=True)
    a.add_argument("--pose-convention", default="c2w", choices=["c2w", "w2c"])
    a.add_argument("--depth-model", default="auto",
                   choices=["auto", "disparity", "depth", "log_depth"])
    a.add_argument("--min-samples", type=int, default=None)
    a.set_defaults(func=cmd_align)

    s = sub.add_parser("selftest", help="合成数据自检")
    s.add_argument("--out", default="out_selftest")
    s.set_defaults(func=cmd_selftest)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
