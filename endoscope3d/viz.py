"""可视化与导出: 散点图(单文件 HTML)、网格(PLY + HTML)、深度图(PNG)。

刻意不依赖 matplotlib, 用内嵌 SVG / 极简 PLY 写出:
  * 在自己机器上跑内镜数据时, 少一个重量级依赖就少一类环境问题;
  * 交互式 HTML(鼠标拖拽旋转)比静态 PNG 更适合检查"点云是否重合"。
"""

from __future__ import annotations

import base64
import io
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .meshing import Mesh


# --------------------------------------------------------------------------- #
# SVG 散点图: 验证 (r, 1/z) 是否线性
# --------------------------------------------------------------------------- #
def scatter_svg(x: np.ndarray, y: np.ndarray, slope: float, intercept: float,
                title: str, xlabel: str = "r (DAv2 raw)",
                ylabel: str = "1/z (SLAM)", width: int = 560,
                height: int = 360) -> str:
    """把散点和拟合直线画成 SVG 字符串(纯字符串拼接, 无依赖)."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    pad_l, pad_r, pad_t, pad_b = 60, 18, 40, 46
    if x.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"/>'
    x0, x1 = float(np.min(x)), float(np.max(x))
    y0, y1 = float(np.min(y)), float(np.max(y))
    if x1 - x0 < 1e-12:
        x0, x1 = x0 - 1, x1 + 1
    if y1 - y0 < 1e-12:
        y0, y1 = y0 - 1, y1 + 1
    m = 0.06
    x0, x1 = x0 - m * (x1 - x0), x1 + m * (x1 - x0)
    y0, y1 = y0 - m * (y1 - y0), y1 + m * (y1 - y0)

    def sx(v):
        return pad_l + (v - x0) / (x1 - x0) * (width - pad_l - pad_r)

    def sy(v):
        return height - pad_b - (v - y0) / (y1 - y0) * (height - pad_t - pad_b)

    parts = [f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>']
    parts.append(f'<text x="{width/2}" y="24" text-anchor="middle" font-family="sans-serif" '
                 f'font-size="14" fill="#222">{title}</text>')
    # 轴
    parts.append(f'<line x1="{pad_l}" y1="{height-pad_b}" x2="{width-pad_r}" '
                 f'y2="{height-pad_b}" stroke="#999"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" '
                 f'y2="{height-pad_b}" stroke="#999"/>')
    # 散点
    for xi, yi in zip(x, y):
        parts.append(f'<circle cx="{sx(xi):.2f}" cy="{sy(yi):.2f}" r="2.2" '
                     f'fill="#2f6fd0" fill-opacity="0.55"/>')
    # 拟合线(取 r 的 1%~99% 区间)
    xa, xb = np.percentile(x, [1, 99])
    ya, yb = slope * xa + intercept, slope * xb + intercept
    parts.append(f'<line x1="{sx(xa):.2f}" y1="{sy(ya):.2f}" x2="{sx(xb):.2f}" '
                 f'y2="{sy(yb):.2f}" stroke="#e0483c" stroke-width="2"/>')
    parts.append(f'<text x="{width/2}" y="{height-10}" text-anchor="middle" '
                 f'font-family="sans-serif" font-size="12" fill="#555">{xlabel}</text>')
    parts.append(f'<text x="14" y="{height/2}" text-anchor="middle" font-family="sans-serif" '
                 f'font-size="12" fill="#555" transform="rotate(-90 14 {height/2})">{ylabel}</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">' \
           + "".join(parts) + "</svg>"


# --------------------------------------------------------------------------- #
# 深度图 -> PNG(无 PIL 依赖, 用 zlib 手写 PNG)
# --------------------------------------------------------------------------- #
def _png_bytes(rgb: np.ndarray) -> bytes:
    """(H, W, 3) uint8 -> PNG 字节."""
    import struct
    import zlib

    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def colormap_depth(depth: np.ndarray, mask: Optional[np.ndarray] = None,
                   invalid_gray: int = 30) -> np.ndarray:
    """深度图 -> 伪彩色图像(近=红, 远=蓝; NaN 显示为深灰)."""
    d = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(d)
    if mask is not None:
        valid &= mask
    out = np.full(d.shape + (3,), invalid_gray, dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(d[valid], [2, 98])
        if hi - lo < 1e-12:
            hi = lo + 1e-12
        t = np.clip((d - lo) / (hi - lo), 0, 1)
        # 简易 turbo 近似(t=0 蓝 -> t=1 红)
        r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
        rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
        out[valid] = rgb[valid]
    return out


def save_depth_png(path: str, depth: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
    rgb = colormap_depth(depth, mask)
    with open(path, "wb") as f:
        f.write(_png_bytes(rgb))


def save_rgb_png(path: str, img: np.ndarray) -> None:
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    with open(path, "wb") as f:
        f.write(_png_bytes(img.astype(np.uint8)))


# --------------------------------------------------------------------------- #
# PLY 导出(二进制, 可被 MeshLab / CloudCompare 打开)
# --------------------------------------------------------------------------- #
def write_ply(path: str, vertices: np.ndarray, faces: Optional[np.ndarray] = None,
              colors: Optional[np.ndarray] = None, normals: Optional[np.ndarray] = None,
              binary: bool = False) -> None:
    """写 PLY。默认 ascii(便于肉眼查看与 diff); binary=True 时点数据走二进制。

    注意: 二进制模式下颜色以 uint8 单独写入, 不会被误当成 float。
    """
    v = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    n_v = len(v)
    nrm = None if normals is None else np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    col = None if colors is None else np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    has_f = faces is not None and len(faces) > 0
    f = None if not has_f else np.asarray(faces, dtype=np.int32).reshape(-1, 3)

    lines = ["ply", "format binary_little_endian 1.0" if binary else "format ascii 1.0",
             f"element vertex {n_v}", "property float x", "property float y",
             "property float z"]
    if nrm is not None:
        lines += ["property float nx", "property float ny", "property float nz"]
    if col is not None:
        lines += ["property uchar red", "property uchar green", "property uchar blue"]
    if has_f:
        lines += [f"element face {len(f)}", "property list uchar int vertex_indices"]
    lines.append("end_header")
    header = ("\n".join(lines) + "\n").encode("ascii")

    if binary:
        # 顶点: (N, 3) float32 [+ (N,3) float32 法向] [+ (N,3) uint8 颜色]
        # 用结构化数组保证按行交错时步长与属性类型都正确
        names = ["x", "y", "z"] + (["nx", "ny", "nz"] if nrm is not None else []) \
            + (["red", "green", "blue"] if col is not None else [])
        formats = ["<f4"] * (3 + (3 if nrm is not None else 0)) + ["<u1"] * (3 if col is not None else 0)
        rec = np.zeros(n_v, dtype={"names": names, "formats": formats})
        rec["x"], rec["y"], rec["z"] = v[:, 0], v[:, 1], v[:, 2]
        if nrm is not None:
            rec["nx"], rec["ny"], rec["nz"] = nrm[:, 0], nrm[:, 1], nrm[:, 2]
        if col is not None:
            rec["red"], rec["green"], rec["blue"] = col[:, 0], col[:, 1], col[:, 2]
        with open(path, "wb") as fh:
            fh.write(header)
            fh.write(rec.tobytes())
            if has_f:
                fb = np.hstack([np.full((len(f), 1), 3, dtype=np.int32), f])
                fh.write(fb.astype(np.int32).tobytes())
        return

    with open(path, "w", encoding="ascii") as fh:
        fh.write(header.decode("ascii"))
        for i in range(n_v):
            row = [f"{v[i, 0]:.6f}", f"{v[i, 1]:.6f}", f"{v[i, 2]:.6f}"]
            if nrm is not None:
                row += [f"{nrm[i, 0]:.5f}", f"{nrm[i, 1]:.5f}", f"{nrm[i, 2]:.5f}"]
            if col is not None:
                row += [str(int(col[i, 0])), str(int(col[i, 1])), str(int(col[i, 2]))]
            fh.write(" ".join(row) + "\n")
        if has_f:
            for a, b, c in f:
                fh.write(f"3 {a} {b} {c}\n")


def save_mesh(path: str, mesh: Mesh, color: Tuple[int, int, int] = (200, 200, 210)) -> None:
    if mesh.empty:
        raise ValueError("网格为空, 拒绝写出")
    n = mesh.vertex_normals()
    cols = np.tile(np.array(color, dtype=np.uint8), (len(mesh.vertices), 1))
    write_ply(path, mesh.vertices, mesh.faces, cols, n, binary=False)


# --------------------------------------------------------------------------- #
# 交互式 HTML: 点云 / 网格
# --------------------------------------------------------------------------- #
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  html,body{margin:0;height:100%;background:#11151c;color:#e8eef7;font-family:system-ui,sans-serif;overflow:hidden}
  #hud{position:fixed;left:14px;top:12px;font-size:13px;line-height:1.7;
       background:rgba(20,26,36,.78);padding:10px 14px;border-radius:10px;border:1px solid #2b3646}
  #hud b{color:#8fd3ff}
  .k{color:#9aa7b8}
  canvas{display:block}
</style>
</head>
<body>
<div id="hud">
  <div><b>__TITLE__</b></div>
  <div class="k">左键拖拽旋转 · 滚轮缩放 · 右键平移</div>
  <div id="stat" class="k"></div>
  <div id="legend" class="k"></div>
</div>
<canvas id="cv"></canvas>
<script>
const DATA = __DATA__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let W, H;
function resize(){ W = cv.width = innerWidth; H = cv.height = innerHeight; }
addEventListener('resize', ()=>{ resize(); draw(); });
resize();

// 合并所有图层的包围盒, 计算中心与尺度
let lo=[1e30,1e30,1e30], hi=[-1e30,-1e30,-1e30];
for(const L of DATA.layers){ for(const p of L.points||[]){ for(let i=0;i<3;i++){ if(p[i]<lo[i])lo[i]=p[i]; if(p[i]>hi[i])hi[i]=p[i]; } } }
const ctr = [0,1,2].map(i=>(lo[i]+hi[i])/2);
const diag = Math.hypot(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]) || 1;

let yaw = 0.6, pitch = -0.45, dist = 2.6, panx = 0, pany = 0;
let drag = null;

function rot(p){
  const x = p[0]-ctr[0], y = p[1]-ctr[1], z = p[2]-ctr[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  let X = cy*x + sy*z, Z = -sy*x + cy*z;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  let Y = cp*y - sp*Z; Z = sp*y + cp*Z;
  const f = (H*0.85) / (dist*diag);
  return [W/2 + X*f + panx, H/2 + Y*f + pany, Z];
}

function draw(){
  ctx.fillStyle = '#11151c'; ctx.fillRect(0,0,W,H);
  const layers = DATA.layers.map(L=>({...L, pts:(L.points||[]).map(rot)}));
  const all = layers.flatMap(L=>L.pts);
  // 深度排序(远 -> 近)
  const order = all.map((p,i)=>[p[2],i]).sort((a,b)=>a[0]-b[0]).map(a=>a[1]);
  const flatColor = layers.flatMap(L=>L.pts.map((_,i)=>L.color));
  const flatSize = layers.flatMap(L=>L.pts.map((_,i)=>L.size||1.6));
  for(const i of order){
    const p = all[i]; const s = flatSize[i];
    ctx.fillStyle = flatColor[i];
    ctx.fillRect(p[0]-s/2, p[1]-s/2, s, s);
  }
  if(DATA.paths){
    for(const P of DATA.paths){
      ctx.beginPath();
      P.points.forEach((q,i)=>{ const r=rot(q); i?ctx.lineTo(r[0],r[1]):ctx.moveTo(r[0],r[1]); });
      ctx.strokeStyle = P.color; ctx.lineWidth = 2; ctx.stroke();
    }
  }
  document.getElementById('stat').textContent = DATA.stats || '';
}

cv.addEventListener('contextmenu', e=>e.preventDefault());
cv.addEventListener('mousedown', e=>{ drag = {b:e.button, x:e.clientX, y:e.clientY}; });
addEventListener('mouseup', ()=>drag=null);
addEventListener('mousemove', e=>{
  if(!drag) return;
  const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if(drag.b===0){ yaw += dx*0.008; pitch += dy*0.008; pitch = Math.max(-1.55, Math.min(1.55,pitch)); }
  else { panx += dx; pany += dy; }
  draw();
});
addEventListener('wheel', e=>{ dist *= Math.exp(e.deltaY*0.0012); dist=Math.max(0.2,Math.min(20,dist)); draw(); }, {passive:true});
draw();
</script>
</body>
</html>
"""


def write_viewer_html(path: str, layers: Sequence[Dict], title: str = "重建结果",
                      paths: Optional[Sequence[Dict]] = None,
                      stats: str = "") -> None:
    """写出一个可拖拽旋转的 3D 查看器。

    layers: [{"name":..., "points": Nx3 list, "color": "#rrggbb", "size": 2}, ...]
    为控制文件体积, 调用方应先行下采样(建议每层 < 6 万点)。
    """
    data = {
        "layers": [{"name": L.get("name", ""),
                    "points": np.asarray(L["points"], dtype=np.float64).round(5).tolist(),
                    "color": L.get("color", "#8fd3ff"),
                    "size": float(L.get("size", 1.6))} for L in layers],
        "paths": [{"points": np.asarray(P["points"], dtype=np.float64).round(5).tolist(),
                   "color": P.get("color", "#ffcc00")} for P in (paths or [])],
        "stats": stats,
    }
    html = (_HTML_TEMPLATE.replace("__TITLE__", title)
            .replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def downsample(points: np.ndarray, max_points: int = 60000,
               seed: int = 0) -> np.ndarray:
    p = np.asarray(points).reshape(-1, 3)
    if len(p) <= max_points:
        return p
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(p), max_points, replace=False)
    return p[np.sort(idx)]
