"""输入适配层: OneSLAM / DepthAnythingV2 的各种落盘格式 -> 统一的 FrameData 列表.

覆盖的常见格式:
  位姿(TUM 风格)
    * 每帧一个 4x4 矩阵 .txt  (OneSLAM / ORB-SLAM3 / DROID-SLAM 常见): camera-to-world 或 world-to-camera
    * 单个 poses.txt, 每行 "frame tx ty tz qx qy qz qw"(时间戳 + 四元数)
    * ORB-SLAM3 的 CameraTrajectory.txt(每行 "ts tx ty tz qx qy qz qw", 是 Tc_w)
    * 单文件 .npy / .npz, 形状 (N,4,4) 或 (N,3,4)
  内参
    * .txt: "fx fy cx cy [k1 k2]" 或 3x3 K
    * .json: {"fx":..,"fy":..,"cx":..,"cy":..,"width":..,"height":..}
    * ORB-SLAM3 的 settings .yaml 里的 Camera.fx / Camera.k1 等
  深度(DAv2)
    * 每帧 .npy / .png(16bit) / .exr(需要 imageio)
    * 单文件 .npz, key 为深度数组或帧名
  图像
    * 目录下的 .png/.jpg, 按名字自然排序

所有 loader 都有一个 `dry_run` 或只读状态属性, 不会改动用户的原始数据。
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import CameraModel, FrameData


# --------------------------------------------------------------------------- #
# 自然排序(帧名 0001/0002/0010 顺序正确)
# --------------------------------------------------------------------------- #
def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _list_files(folder: str, exts: Sequence[str]) -> List[str]:
    out: List[str] = []
    for e in exts:
        out += glob.glob(os.path.join(folder, "*" + e))
        out += glob.glob(os.path.join(folder, "*" + e.upper()))
    # 去掉 DAv2 常见的 *_disp.npy / *_vis.png 之类附属文件
    out = [p for p in out if not re.search(r"(_disp|_vis|_depth_vis|_gray)$",
                                          os.path.splitext(p)[0])]
    return sorted(set(out), key=natural_key)


# --------------------------------------------------------------------------- #
# 位姿
# --------------------------------------------------------------------------- #
def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def load_poses(path: str, convention: str = "c2w") -> List[np.ndarray]:
    """读取位姿列表, 返回 T_c2w 列表(内部统一 camera-to-world)。

    convention:
        "c2w"  : 文件里已经是 Camera-to-World
        "w2c"  : 文件里是 World-to-Camera(如 ORB-SLAM3 的 Tc_w), 自动求逆
    """
    path = os.path.expanduser(path)
    poses: List[np.ndarray] = []

    if os.path.isdir(path):
        files = _list_files(path, [".txt", ".npy"])
        for p in files:
            poses.append(_single_pose_from_file(p))
    elif path.endswith(".npy"):
        arr = np.load(path)
        poses = _poses_from_array(arr)
    elif path.endswith(".npz"):
        z = np.load(path)
        key = "poses" if "poses" in z else list(z.keys())[0]
        poses = _poses_from_array(z[key])
    elif path.endswith(".txt") or path.endswith(".csv"):
        poses = _poses_from_tum_file(path)
    else:
        raise ValueError(f"无法识别的位姿文件: {path}")

    if convention == "w2c":
        from .core import inv_pose
        poses = [inv_pose(T) for T in poses]
    elif convention not in ("c2w", "w2c"):
        raise ValueError("convention 只能是 'c2w' 或 'w2c'")
    return poses


def _single_pose_from_file(p: str) -> np.ndarray:
    if p.endswith(".npy"):
        arr = np.load(p)
        return _as_4x4(arr)
    txt = np.loadtxt(p, comments="#")
    return _as_4x4(txt)


def _as_4x4(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape == (4, 4):
        return a
    if a.shape == (3, 4):
        T = np.eye(4)
        T[:3, :] = a
        return T
    flat = a.reshape(-1)
    if flat.size == 16:
        return flat.reshape(4, 4)
    if flat.size == 12:
        T = np.eye(4)
        T[:3, :] = flat.reshape(3, 4)
        return T
    raise ValueError(f"位姿矩阵形状不支持: {a.shape}")


def _poses_from_array(arr: np.ndarray) -> List[np.ndarray]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2 and a.shape[0] in (4, 3) and a.shape[1] == 4:
        return [_as_4x4(a)]
    if a.ndim == 2 and a.shape[1] == 16:
        return [r.reshape(4, 4) for r in a]
    if a.ndim == 2 and a.shape[1] == 12:
        return [_as_4x4(r.reshape(3, 4)) for r in a]
    if a.ndim == 3 and a.shape[1:] in ((4, 4), (3, 4)):
        return [_as_4x4(r) for r in a]
    if a.ndim == 2 and a.shape[1] == 8:
        return [_as_4x4(_tum_row_to_T(r)) for r in a]
    if a.ndim == 2 and a.shape[1] == 7:
        return [_as_4x4(_tum_row_to_T(np.concatenate([r[:0], r]))) for r in a]
    raise ValueError(f"位姿数组形状不支持: {a.shape}")


def _tum_row_to_T(row: np.ndarray) -> np.ndarray:
    # 支持 "ts tx ty tz qx qy qz qw"(8 列) 或 "tx ty tz qx qy qz qw"(7 列)
    r = np.asarray(row, dtype=np.float64).reshape(-1)
    if r.size == 8:
        r = r[1:]
    tx, ty, tz, qx, qy, qz, qw = r[:7]
    T = np.eye(4)
    T[:3, :3] = quat_to_R(qx, qy, qz, qw)
    T[:3, 3] = [tx, ty, tz]
    return T


def _poses_from_tum_file(path: str) -> List[np.ndarray]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(x) for x in line.replace(",", " ").split()])
    if not rows:
        raise ValueError(f"{path} 里没有位姿数据")
    return [_as_4x4(_tum_row_to_T(np.array(r))) for r in rows]


# --------------------------------------------------------------------------- #
# 内参
# --------------------------------------------------------------------------- #
def load_camera(path: str, width: Optional[int] = None,
                height: Optional[int] = None) -> CameraModel:
    path = os.path.expanduser(path)
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        d = d.get("camera", d)
        return CameraModel(width=int(width or d.get("width", d.get("W"))),
                           height=int(height or d.get("height", d.get("H"))),
                           fx=float(d["fx"]), fy=float(d["fy"]),
                           cx=float(d["cx"]), cy=float(d["cy"]),
                           k1=float(d.get("k1", 0.0)), k2=float(d.get("k2", 0.0)))
    if path.endswith((".yaml", ".yml")):
        return _load_camera_yaml(path, width, height)
    vals = np.loadtxt(path, comments="#", dtype=np.float64)
    if vals.size == 9:
        K = vals.reshape(3, 3)
        return CameraModel.from_K(K, int(width), int(height))
    flat = vals.reshape(-1)
    if flat.size >= 4:
        fx, fy, cx, cy = flat[:4]
        k1 = flat[4] if flat.size > 4 else 0.0
        k2 = flat[5] if flat.size > 5 else 0.0
        return CameraModel(width=int(width), height=int(height),
                           fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
                           k1=float(k1), k2=float(k2))
    raise ValueError(f"内参文件格式不支持: {path}")


def _load_camera_yaml(path: str, width, height) -> CameraModel:
    """极简 YAML 解析(只认 Camera 段里的 key: value 行), 避免引入 pyyaml."""

    def grab(keys: Sequence[str], default=None):
        pat = re.compile(r"^\s*(?:" + "|".join(keys) + r")\s*:\s*([-\d.eE+]+)")
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = pat.match(line)
                if m:
                    try:
                        return float(m.group(1))
                    except ValueError:
                        pass
        return default

    fx = grab(["Camera.fx", "fx"])
    fy = grab(["Camera.fy", "fy"], fx)
    cx = grab(["Camera.cx", "cx"])
    cy = grab(["Camera.cy", "cy"])
    k1 = grab(["Camera.k1", "k1"], 0.0)
    k2 = grab(["Camera.k2", "k2"], 0.0)
    w = grab(["Camera.width", "width"], width)
    h = grab(["Camera.height", "height"], height)
    if None in (fx, cx, cy) or w is None or h is None:
        raise ValueError(f"{path} 中缺少必要内参(fx/cx/cy/width/height)")
    return CameraModel(width=int(w), height=int(h), fx=fx, fy=fy if fy else fx,
                       cx=cx, cy=cy, k1=k1 or 0.0, k2=k2 or 0.0)


# --------------------------------------------------------------------------- #
# 图像 / 深度
# --------------------------------------------------------------------------- #
def _read_image(path: str) -> np.ndarray:
    """读 RGB 图像, 优先 imageio -> PIL -> cv2."""
    try:
        import imageio.v2 as iio
        a = iio.imread(path)
    except Exception:
        try:
            from PIL import Image
            a = np.array(Image.open(path))
        except Exception:
            import cv2
            a = cv2.imread(path, cv2.IMREAD_COLOR)[:, :, ::-1]
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.shape[2] == 4:
        a = a[:, :, :3]
    return a.astype(np.uint8)


def _read_depth(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path).astype(np.float32)
    if ext == ".npz":
        z = np.load(path)
        key = "depth" if "depth" in z else list(z.keys())[0]
        return z[key].astype(np.float32)
    if ext == ".exr":
        import imageio.v2 as iio
        return iio.imread(path).astype(np.float32)
    if ext in (".png", ".tif", ".tiff"):
        try:
            import imageio.v2 as iio
            a = iio.imread(path)
        except Exception:
            from PIL import Image
            a = np.array(Image.open(path))
        a = np.asarray(a)
        if a.ndim == 3:
            a = a[..., 0]
        # 16bit PNG 常以 0~65535 保存深度
        if a.dtype == np.uint16:
            return (a.astype(np.float32) / 65535.0)
        if a.dtype == np.uint8:
            return a.astype(np.float32) / 255.0
        return a.astype(np.float32)
    raise ValueError(f"不支持的深度格式: {path}")


# --------------------------------------------------------------------------- #
# 组装
# --------------------------------------------------------------------------- #
def build_frames(image_dir: Optional[str] = None,
                 depth_dir: Optional[str] = None,
                 poses: Optional[Sequence[np.ndarray]] = None,
                 max_frames: Optional[int] = None,
                 stride: int = 1) -> List[FrameData]:
    """按索引(或按文件名自然排序)对齐 图像 / 深度 / 位姿。"""
    imgs: List[str] = _list_files(image_dir, [".png", ".jpg", ".jpeg"]) if image_dir else []
    deps: List[str] = _list_files(depth_dir, [".npy", ".npz", ".png", ".tif", ".tiff", ".exr"]) \
        if depth_dir else []
    n = max(len(imgs), len(deps), 0 if poses is None else len(poses))
    if n == 0:
        raise ValueError("图像 / 深度 / 位姿 至少提供一种")
    if imgs and len(imgs) != n:
        raise ValueError(f"图像数量({len(imgs)})与其他输入不一致({n})")
    if deps and len(deps) != n:
        raise ValueError(f"深度数量({len(deps)})与其他输入不一致({n})")
    if poses is not None and len(poses) != n:
        raise ValueError(f"位姿数量({len(poses)})与其他输入不一致({n})")

    idx = list(range(0, n, max(1, stride)))
    if max_frames is not None:
        idx = idx[:max_frames]
    frames: List[FrameData] = []
    for i in idx:
        fr = FrameData(index=i)
        if imgs:
            fr.image = _read_image(imgs[i])
        if deps:
            fr.depth_raw = _read_depth(deps[i])
        if poses is not None:
            fr.T_c2w = np.asarray(poses[i], dtype=np.float64)
        frames.append(fr)
    return frames


def load_points(path: str, max_points: int = 300000) -> np.ndarray:
    """读取 SLAM 稀疏地图点(世界坐标)。

    支持 .npy (N,3) / .ply(仅 xyz)/ .txt(每行 x y z [r g b]) / .obj(取 v 行)。
    """
    path = os.path.expanduser(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        p = np.load(path).astype(np.float64).reshape(-1, 3)
    elif ext == ".npz":
        z = np.load(path)
        key = "points" if "points" in z else list(z.keys())[0]
        p = z[key].astype(np.float64).reshape(-1, 3)
    elif ext == ".ply":
        p = _read_ply_xyz(path)
    elif ext == ".obj":
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.split()
                    rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
        p = np.array(rows, dtype=np.float64) if rows else np.zeros((0, 3))
    else:
        p = np.loadtxt(path, comments="#", dtype=np.float64)
        p = p.reshape(-1, 3) if p.ndim != 2 else p[:, :3]
    if len(p) > max_points:
        rng = np.random.default_rng(0)
        p = p[rng.choice(len(p), max_points, replace=False)]
    return p


def _read_ply_xyz(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        n_vertex, props, header_end, binary = 0, [], 0, False
        while True:
            line = f.readline()
            if not line:
                break
            header_end = f.tell()
            s = line.decode("ascii", errors="ignore").strip()
            if s.startswith("format binary"):
                binary = True
            if s.startswith("element vertex"):
                n_vertex = int(s.split()[-1])
            if s.startswith("property") and n_vertex and not props:
                props.append(s.split()[-1])
            if s == "end_header":
                break
        if binary:
            # 属性可能是混合类型(x,y,z float + rgb uchar), 不能全按 float32 算大小
            _PLY_TYPES = {
                "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
                "uchar": "<u1", "uint8": "<u1", "char": "<i1", "int8": "<i1",
                "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
                "uint": "<u4", "int32": "<i4", "int": "<i4",
            }
            all_props = []          # (name, np_dtype)
            f.seek(0)
            in_vertex = False
            while True:
                s = f.readline().decode("ascii", errors="ignore").strip()
                if s.startswith("element vertex"):
                    in_vertex = True
                elif s.startswith("element"):
                    in_vertex = False
                elif s.startswith("property") and in_vertex:
                    parts = s.split()
                    # "property <type> <name>" 或 "property list <c> <t> <name>"
                    if parts[1] == "list":
                        continue    # 列表属性不支持, 跳过
                    all_props.append((parts[2], _PLY_TYPES.get(parts[1], "<f4")))
                elif s == "end_header":
                    break
            dt = np.dtype([(f"p{i}", t) for i, (_, t) in enumerate(all_props)])
            data = np.frombuffer(f.read(dt.itemsize * n_vertex), dtype=dt)
            names = [n for n, _ in all_props]
            arr = np.stack([data[f"p{names.index(n)}"] for n in ("x", "y", "z")], axis=1)
        else:
            f.seek(header_end)
            arr = np.loadtxt(f, max_rows=n_vertex)[:, :3]
    return np.asarray(arr, dtype=np.float64).reshape(-1, 3)
