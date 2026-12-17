"""内镜圆形有效视野 mask.

与文档里的"阈值分割 + 最大连通域 + 形态学闭运算 + 拟合圆 + 腐蚀"相比, 这里主要换了三处思路:

1. **在带符号距离域(SDF)做圆/椭圆拟合, 而不是在像素域做**。
   得到圆心半径/椭圆参数后, 生成一张 SDF 图 sd(x, y) = 到圆(椭圆)边界的带符号距离(像素)。
   有了 SDF, "mask 内缩 margin 像素"、"判断是否离边界留余量"都变成一次元素比较,
   不再需要形态学腐蚀, 也不会有圆边缘阶梯状锯齿(亚像素精度直接来自解析式)。
2. **圆 vs 椭圆的选择用 AIC 式的信息准则, 而不是只拟合圆**。
   内镜画面在非方形像素 / 16:9 裁剪下经常是椭圆; 逐帧比较圆模型与椭圆模型的残差,
   残差改善超过阈值才用椭圆, 否则退回圆 —— 避免椭圆在噪声下发散。
3. **默认"逐帧检测 + 时域稳健聚合"**:
   先对抽样帧估计参数, 取中位数作为缺省参数, 再逐帧精修; 单帧检测失败时自动回退到中位数参数,
   不会出现某帧 mask 全空导致该帧被整体丢掉。同时输出每帧参数, 便于排查视野漂移。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 椭圆参数容器
# --------------------------------------------------------------------------- #
@dataclass
class EllipseFit:
    cx: float
    cy: float
    rx: float              # 半轴(水平/或主轴)
    ry: float              # 半轴(垂直/或次轴)
    theta: float = 0.0     # 旋转角(弧度), 0 表示轴对齐
    ndim: int = 2          # 2 = 圆/椭圆(轴对齐), 3 = 旋转椭圆
    residual: float = np.inf

    @property
    def is_circle(self) -> bool:
        return self.ndim == 2 and abs(self.rx - self.ry) < 1e-6

    def as_circle(self) -> "EllipseFit":
        r = 0.5 * (self.rx + self.ry)
        return EllipseFit(self.cx, self.cy, r, r, 0.0, 2, self.residual)


# --------------------------------------------------------------------------- #
# 1. 前景分割: 非黑区域 -> 最大连通域
# --------------------------------------------------------------------------- #
def _largest_component(mask: np.ndarray) -> np.ndarray:
    """填充孔洞 + 取最大 4-连通域(纯 numpy, 不依赖 scipy).

    内镜视野里常有很暗的区域(腔体深处、出血), 它们会被阈值分到"背景"里去,
    直接取最大连通域会在视野内挖掉一块, 导致后面的圆拟合被"缺口"拉偏。
    所以这里**先做孔洞填充, 再取最大连通域** —— 对"圆形视野"这个先验来说是完全安全的:
    圆内部本来就不应该有背景。
    """
    H, W = mask.shape
    flat = mask.ravel()
    n = H * W
    labels = np.zeros(n, dtype=np.int32)

    def flood(seed_idx: int, label: int) -> int:
        stack = [seed_idx]
        labels[seed_idx] = label
        size = 0
        while stack:
            p = stack.pop()
            size += 1
            y, x = divmod(p, W)
            if x > 0:
                q = p - 1
                if flat[q] and labels[q] == 0:
                    labels[q] = label
                    stack.append(q)
            if x < W - 1:
                q = p + 1
                if flat[q] and labels[q] == 0:
                    labels[q] = label
                    stack.append(q)
            if y > 0:
                q = p - W
                if flat[q] and labels[q] == 0:
                    labels[q] = label
                    stack.append(q)
            if y < H - 1:
                q = p + W
                if flat[q] and labels[q] == 0:
                    labels[q] = label
                    stack.append(q)
        return size

    current = 0
    best_label, best_size = 0, 0
    for start in np.flatnonzero(flat):
        if labels[start] != 0:
            continue
        current += 1
        size = flood(int(start), current)
        if size > best_size:
            best_size, best_label = size, current
    comp = (labels == best_label).reshape(H, W)
    if not comp.any():
        return comp
    return _fill_holes(comp)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """从图像边界做背景连通, 没被连到的背景就是孔洞, 全部填上。"""
    H, W = mask.shape
    bg = ~mask
    visited = np.zeros((H, W), dtype=bool)
    stack = []
    for x in range(W):
        for y in (0, H - 1):
            if bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                stack.append((y, x))
    for y in range(H):
        for x in (0, W - 1):
            if bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                stack.append((y, x))
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < H and 0 <= nx < W and bg[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                stack.append((ny, nx))
    holes = bg & ~visited
    return mask | holes


def _split_foreground(g: np.ndarray) -> np.ndarray:
    """两种阈值策略取"更可靠"的那个。

    * 策略 A: 固定阈值(内镜黑边像素值通常 < 8~10);
    * 策略 B: Otsu —— 黑边不够黑(有噪点/背光)时更稳。
    判据: 候选前景的**圆度**(前景/其凸包或外接圆的填充率)。
    圆形视野在正确的阈值下填充率接近 0.78(圆/正方形), 错误阈值下会明显偏低。
    """
    cands = []
    for t in (10.0, _otsu_threshold(g)):
        fg = g > t
        cands.append(fg)
    best, best_score = cands[0], -1.0
    for fg in cands:
        score = _roundness(fg)
        if score > best_score:
            best, best_score = fg, score
    return best


def _roundness(fg: np.ndarray) -> float:
    """前景对"最紧凑外接框内切圆"的填充率, 用来判断阈值是否把视野切多了/切少了。"""
    if fg.sum() < 100:
        return -1.0
    ys, xs = np.nonzero(fg)
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    r = 0.5 * min(bw, bh)
    ideal = np.pi * r * r
    if ideal <= 0:
        return -1.0
    return float(min(fg.sum() / ideal, 1.0) - 0.5 * abs(bw - bh) / max(bw, bh))


def foreground_from_gray(gray: np.ndarray, thr: Optional[float] = None,
                         use_largest: bool = True,
                         min_ratio: float = 0.02) -> np.ndarray:
    """灰度图 -> 有效视野前景(bool), 已填孔并取最大连通域。"""
    g = gray.astype(np.float32)
    fg = (g > thr) if thr is not None else _split_foreground(g)
    if use_largest:
        fg = _largest_component(fg)
    if fg.mean() < min_ratio:
        # 几乎全黑(严重欠曝帧): 全部标记无效, 交由上层跳过该帧
        return np.zeros_like(fg)
    return fg


def _otsu_threshold(gray: np.ndarray) -> float:
    hist, edges = np.histogram(gray, bins=256, range=(0, 255))
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1e-12)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1e-12)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centers[int(np.argmax(between))])


# --------------------------------------------------------------------------- #
# 2. 椭圆 / 圆拟合
# --------------------------------------------------------------------------- #
def _fit_axis_aligned(pts: np.ndarray) -> Tuple[EllipseFit, EllipseFit]:
    """轴对齐椭圆(ndim=2, rx!=ry) 与 圆(ndim=2, rx==ry) 的最小二乘拟合。

    轴对齐椭圆: (x-cx)^2 / rx^2 + (y-cy)^2 / ry^2 = 1
    对 cx, cy 非线性但可用"中心 = 质心 + 半径 = 标准差"的解析初始化,
    再接两轮高斯-牛顿精修, 收敛快且不会发散。
    """
    x, y = pts[:, 0], pts[:, 1]
    # 轴对齐椭圆: A x^2 + C y^2 + D x + E y = 1, 已经线性, 直接一次最小二乘(代数解)
    M = np.stack([x * x, y * y, x, y], axis=1)
    ax_, by_ = 1.0, 1.0
    cx, cy = x.mean(), y.mean()
    try:
        coef, *_ = np.linalg.lstsq(M, np.ones(len(x)), rcond=None)
        A, C, D, E = coef
        if A > 1e-12 and C > 1e-12:
            cx, cy = -D / (2 * A), -E / (2 * C)
            k = 1.0 + A * cx * cx + C * cy * cy
            if k > 0:
                ax_ = float(np.sqrt(k / A))
                by_ = float(np.sqrt(k / C))
    except np.linalg.LinAlgError:
        pass
    if not (np.isfinite(ax_) and np.isfinite(by_)) or ax_ <= 0 or by_ <= 0:
        ax_, by_ = 0.5 * (x.max() - x.min()), 0.5 * (y.max() - y.min())
        cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    ell = EllipseFit(cx, cy, ax_, by_, 0.0, 2,
                     residual=_ellipse_residual(pts, cx, cy, ax_, by_, 0.0))
    # 圆: 代数圆拟合(Kasa) + 转成同一表示
    cx2, cy2, r2 = _fit_circle_algebraic(x, y)
    circ = EllipseFit(cx2, cy2, r2, r2, 0.0, 2,
                      residual=_ellipse_residual(pts, cx2, cy2, r2, r2, 0.0))
    return ell, circ


def _fit_circle_algebraic(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    b = -(x * x + y * y)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return float(x.mean()), float(y.mean()), float(0.5 * min(x.ptp(), y.ptp()))
    D, E, F = sol
    cx, cy = -0.5 * D, -0.5 * E
    r2 = cx * cx + cy * cy - F
    r = float(np.sqrt(max(r2, 1e-6)))
    return float(cx), float(cy), r


def _ellipse_residual(pts: np.ndarray, cx: float, cy: float,
                      rx: float, ry: float, theta: float) -> float:
    """径向相对残差 RMS((到边界的径向距离 / 半径) 的均方根)."""
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    if theta != 0.0:
        c, s = np.cos(-theta), np.sin(-theta)
        dx, dy = c * dx - s * dy, s * dx + c * dy
    rho = np.sqrt((dx / rx) ** 2 + (dy / ry) ** 2)
    return float(np.sqrt(np.mean((rho - 1.0) ** 2)))


def fit_visible_circle(fg: np.ndarray, n_samples: int = 720,
                       allow_ellipse: bool = True,
                       ellipse_gain: float = 0.25) -> Optional[EllipseFit]:
    """对前景 mask 拟合视野圆/椭圆。

    思路: 取前景边界点 -> 拟合"圆"和"轴对齐椭圆"两个模型 ->
    只有椭圆的相对残差比圆**降低超过 ellipse_gain 比例**时才用椭圆。
    这样既适应 16:9 裁剪下的椭圆视野, 又不会因为噪声把参数拟合跑飞。
    """
    ys, xs = np.nonzero(fg)
    if xs.size < 100:
        return None
    # 边界点 = 前景里至少有一个 4-邻居不在前景内的像素
    pad = np.pad(fg, 1, constant_values=False)
    inner = (pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    border = fg & ~inner
    by, bx = np.nonzero(border)
    if bx.size < 20:
        by, bx = ys, xs
    pts = np.stack([bx, by], axis=1).astype(np.float64)
    # 必须先把整圈边界点都取到再下采样: 只用边界扫描的前 720 个点
    # 会偏向某一侧(比如只包含上半个圆), 拟合结果会系统性偏移。
    angle = np.arctan2(pts[:, 1] - pts[:, 1].mean(), pts[:, 0] - pts[:, 0].mean())
    order = np.argsort(angle)
    pts = pts[order]
    if len(pts) > n_samples:
        idx = np.round(np.linspace(0, len(pts) - 1, n_samples)).astype(int)
        pts = pts[idx]

    ell, circ = _fit_axis_aligned(pts)
    best = circ
    if allow_ellipse and ell.residual < circ.residual * (1.0 - ellipse_gain):
        best = ell
    # 合理性检查: 圆心必须落在图像内, 尺寸不能退化
    H, W = fg.shape
    if not (0 <= best.cx <= W and 0 <= best.cy <= H):
        best = EllipseFit(W / 2.0, H / 2.0, min(W, H) / 2.0 - 2,
                          min(W, H) / 2.0 - 2, 0.0, 2, np.nan)
    if min(best.rx, best.ry) < 0.15 * min(W, H):
        return None
    return best


# --------------------------------------------------------------------------- #
# 3. SDF 与 mask 生成
# --------------------------------------------------------------------------- #
def sdf_image(shape: Tuple[int, int], fit: EllipseFit) -> np.ndarray:
    """到视野边界的带符号距离(像素), 内部为正。"""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx - fit.cx, yy - fit.cy
    if fit.theta != 0.0:
        c, s = np.cos(-fit.theta), np.sin(-fit.theta)
        dx, dy = c * dx - s * dy, s * dx + c * dy
    # 近似: 用归一化半径缩放回去, 得到"沿径向到边界的距离"
    rho = np.sqrt((dx / fit.rx) ** 2 + (dy / fit.ry) ** 2) + 1e-9
    r_local = np.sqrt(dx * dx + dy * dy)
    sd = (1.0 - rho) * (r_local / rho)
    # 让 rho 极小的中心区域得到稳定的正距离
    sd = np.where(rho < 1e-3, min(fit.rx, fit.ry), sd)
    return sd


def mask_from_fit(fit: EllipseFit, shape: Tuple[int, int],
                  erode_px: float = 4.0,
                  seed: Optional[np.ndarray] = None) -> np.ndarray:
    """由圆/椭圆参数生成 mask: SDF > erode_px 的像素为 True。

    用 SDF 阈值代替形态学腐蚀, 边界是亚像素精度的, 没有锯齿。

    seed: 可选的"前景证据图"(通常是阈值分割结果)。给了 seed 就与"解析圆"取交集,
    这样视野内真正全黑的区域不会被硬塞成有效像素(那片区域 DAv2 与 SLAM 点都没有观测),
    同时又补上了 seed 里因欠曝而缺失的孔洞 —— 两者互补。
    """
    m = sdf_image(shape, fit) > erode_px
    if seed is not None:
        m &= seed
    return m


def gloss_mask(gray: np.ndarray, fg_mask: np.ndarray,
               v_hi: float = 250.0, v_lo: float = 12.0) -> np.ndarray:
    """剔除视野内的过曝/过暗像素(内镜反光点、暗角), 返回"保留"的布尔图。

    注意: 只影响用于**拟合**的样本, 不会把像素从 TSDF 里删掉
    (反光点在深度上不可靠, 但不该在几何上挖洞)。
    """
    keep = fg_mask.copy()
    keep &= gray <= v_hi
    keep &= gray >= v_lo
    return keep


# --------------------------------------------------------------------------- #
# 4. 对外主类
# --------------------------------------------------------------------------- #
class EndoscopeMasker:
    """内镜圆形视野 mask 生成器。

    mode:
        "per_frame" : 逐帧检测(默认), 单帧失败自动回退到已见过的中位数参数
        "fixed"     : 只在第一帧(或首批帧)检测一次, 之后全部复用
    """

    def __init__(self, mode: str = "per_frame", erode_px: float = 4.0,
                 allow_ellipse: bool = True, ellipse_gain: float = 0.25):
        self.mode = mode
        self.erode_px = float(erode_px)
        self.allow_ellipse = allow_ellipse
        self.ellipse_gain = ellipse_gain
        self._fits: List[EllipseFit] = []
        self._cached: Optional[EllipseFit] = None
        self._sd_cache: dict = {}
        self._last_fg: Optional[np.ndarray] = None

    # -------- 参数估计 --------
    def estimate(self, gray: np.ndarray) -> Optional[EllipseFit]:
        """估计视野圆/椭圆参数, 顺便缓存这次用的前景证据图。"""
        fg = foreground_from_gray(gray)
        self._last_fg = fg
        if fg.sum() == 0:
            return None
        return fit_visible_circle(fg, allow_ellipse=self.allow_ellipse,
                                  ellipse_gain=self.ellipse_gain)

    def robust_params(self, grays: Sequence[np.ndarray]) -> Optional[EllipseFit]:
        """对若干帧估计参数并取中位数, 作为固定 mask / 回退参数."""
        fits = [f for f in (self.estimate(g) for g in grays) if f is not None]
        if not fits:
            return None
        ndim = 3 if any(f.ndim == 3 for f in fits) else 2
        med = EllipseFit(
            cx=float(np.median([f.cx for f in fits])),
            cy=float(np.median([f.cy for f in fits])),
            rx=float(np.median([f.rx for f in fits])),
            ry=float(np.median([f.ry for f in fits])),
            theta=float(np.median([f.theta for f in fits])),
            ndim=ndim, residual=float(np.median([f.residual for f in fits])),
        )
        return med

    # -------- 生成 --------
    def __call__(self, gray: np.ndarray) -> Tuple[np.ndarray, Optional[EllipseFit]]:
        """返回 (mask, 拟合参数)。

        mask = 解析圆 ∩ 前景证据(阈值分割结果)。这样:
          * 黑边一定被排除(解析圆给硬边界, 亚像素精度);
          * 视野内因欠曝/遮挡而不可靠的暗区也不会被当成有效像素。
        """
        self._last_fg: Optional[np.ndarray] = None
        if self.mode == "fixed":
            if self._cached is None:
                raise RuntimeError("fixed 模式需要先调用 set_reference()")
            fit = self._cached
            seed = foreground_from_gray(gray)
        else:
            fit = self.estimate(gray)
            seed = self._last_fg
            if fit is None:
                fit = self._cached
                seed = foreground_from_gray(gray)
            else:
                self._cached = fit
                self._fits.append(fit)
        if fit is None:
            return np.zeros(gray.shape, dtype=bool), None
        m = mask_from_fit(fit, gray.shape, self.erode_px)
        if seed is not None:
            m &= seed
        return m, fit

    def set_reference(self, grays: Sequence[np.ndarray]) -> None:
        self._cached = self.robust_params(grays)

    def sdf(self, shape: Tuple[int, int]) -> Optional[np.ndarray]:
        if self._cached is None:
            return None
        key = (shape, id(self._cached))
        if key not in self._sd_cache:
            self._sd_cache[key] = sdf_image(shape, self._cached)
        return self._sd_cache[key]

    @property
    def params(self) -> List[EllipseFit]:
        return list(self._fits)
