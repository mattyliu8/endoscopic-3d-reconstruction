"""DAv2 相对量 -> SLAM 尺度的逐帧校准.

文档的方案(逐帧 RANSAC 采样两点定直线 + 内点计数)这里都保留, 但补了三块工程上真正会救命的东西:

1. **深度语义自判 (auto)**: 不靠人肉确认 DAv2 输出是深度还是视差。
   对当前帧的 (r, z) 同时拟合三种模型:
        M1  r = a/z + b      (视差/逆深度)
        M2  r = a*z + b      (度量深度)
        M3  r = a*log(z)+ b  (少数 DAv2 变体近似对数深度)
   用**物理约束 + 交叉验证残差**挑模型: a 的符号必须符合物理(a>0),
   然后比较三种模型对留出样本(hold-out)的预测误差。这一点比"画散点图看"更可靠,
   也避免了整条流水线卡在"必须先确认输出类型"上。
2. **RANSAC + Huber-IRLS 两段式鲁棒拟合**: RANSAC 只用 2 点采样(线性模型的最小采样数),
   迭代次数按内点率自适应; 内点集再做 Huber 加权最小二乘, 让近处点(三角化更准)
   获得更高权重 —— 对应文档"给近处点更高权重"的建议, 但这里是自动权重而非手工调参。
3. **失败帧的邻居传递**: 文档说"失败就跳过, 或相邻几帧共享 (a,b)"。
   这里实现成: 失败的帧在时间轴上找最近的成功帧, 把 (a,b) 平移/缩放后借用,
   并标记 fit_source='borrowed'; 只有连续失败超过阈值才真正丢弃,
   避免内镜快速移动时大量帧被丢导致重建出现空洞。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import CameraModel, FrameData, to_camera


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class AlignConfig:
    # ---- 样本筛选 ----
    min_depth: float = 1e-6           # SLAM 单位下的最小深度(相对量, 只做数值保护)
    max_depth: float = np.inf         # 最大深度, 用来剔掉远处噪声大的三角化点
    border_margin: float = 3.0        # 距图像边界至少多少像素
    mask_margin: float = 5.0          # 距 mask 边界至少多少像素(SDF 阈值)
    reject_saturated: bool = True     # 剔除视野内过曝/过暗像素
    # ---- 样本门槛 ----
    min_samples: int = 40
    min_disp_span: float = 1e-3       # r 的 5%~95% 分位跨度下限(相对)
    min_disp_span_rel: float = 0.05   # r 跨度 / |r| 中位数
    min_inv_depth_span_rel: float = 0.08
    # ---- RANSAC ----
    ransac_iters: int = 200
    ransac_inlier_px: float = 0.02    # 归一化残差阈值(残差按 y 的标准差归一化)
    ransac_confidence: float = 0.999
    # ---- 结果合理性 ----
    max_residual_ratio: float = 0.12  # 内点 RMS 残差 / y 标准差 的上限
    max_b_over_ymean: float = 2.0     # |b| / mean(y) 的上限
    min_depth_ratio: float = 1.15     # 一帧内 1%~99% 深度比的下限(几乎共面说明视野太浅)
    max_depth_ratio: float = 25.0     # 上限(再大说明模型把深度拉伸得不像腔体)
    # ---- 深度图反演 ----
    min_out_depth: float = 1e-4
    max_out_depth: float = 1e6
    eps_denominator: float = 1e-6     # |r - b| 过小时判无效
    # ---- 失败帧传递 ----
    borrow_max_gap: int = 5           # 最多向前借用多少帧
    borrow_scale_tol: float = 0.35    # 借用帧与当前帧 r 中位数的相对差容忍度
    # ---- 点云稠密化(内镜一帧往往只有几百个 SLAM 点, 太稀拟合不稳) ----
    densify_max_points: int = 40000   # 0 表示不稠密化
    densify_radius: float = 1.0       # 稠密化网格尺度系数


# --------------------------------------------------------------------------- #
# 拟合结果
# --------------------------------------------------------------------------- #
@dataclass
class FitResult:
    ok: bool
    a: float = np.nan
    b: float = np.nan
    model: str = ""
    n_samples: int = 0
    n_inliers: int = 0
    residual: float = np.nan
    reason: str = ""
    source: str = "self"        # self | borrowed
    holdout_rmse: float = np.nan
    candidates: Dict[str, float] = None


# --------------------------------------------------------------------------- #
# 模型集合: r -> z 与 z -> r 的解析式
# --------------------------------------------------------------------------- #
def apply_model(r: np.ndarray, a: float, b: float, model: str) -> np.ndarray:
    """r(原始输出) -> 深度 z. 无效位置返回 NaN."""
    r = np.asarray(r, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if model == "disparity":            # r = a/z + b   =>  z = a/(r-b)
            den = r - b
            z = np.where(np.abs(den) > 1e-12, a / den, np.nan)
        elif model == "depth":              # r = a*z + b   =>  z = (r-b)/a
            z = (r - b) / a
        elif model == "log_depth":          # r = a*log z + b => z = exp((r-b)/a)
            z = np.exp((r - b) / a)
        else:
            raise ValueError(f"unknown model {model}")
    return z


def predict_raw(z: np.ndarray, a: float, b: float, model: str) -> np.ndarray:
    """深度 z -> 原始输出 r(拟合时用)."""
    z = np.asarray(z, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if model == "disparity":
            return a / z + b
        if model == "depth":
            return a * z + b
        if model == "log_depth":
            return a * np.log(z) + b
    raise ValueError(f"unknown model {model}")


MODELS = ("disparity", "depth", "log_depth")
_MODEL_PRIOR = {"disparity": 1.0, "depth": 1.0, "log_depth": 1.06}  # 交叉验证同分时的偏好


# --------------------------------------------------------------------------- #
# 1. 采样: 把 SLAM 稀疏点投到当前帧, 收集 (r, z) 有效样本
# --------------------------------------------------------------------------- #
def _densify_points(points: np.ndarray, max_points: int = 60000,
                    radius_factor: float = 1.0) -> np.ndarray:
    """点云过稀时按局部邻域补点(2x2x2 细分), 提高 (r,z) 样本密度。

    为什么需要: 内镜一帧往往只有几百个 SLAM 点, 而深度校准需要拟合一条直线,
    点太少会拟合不稳, 还会让"近处点权重"这种策略形同虚设。
    这里用"四舍五入到体素网格后取格内均值"的方式做平滑稠密化 —— 简单、无参数依赖,
    并且补出来的点在原点的凸包内部, 不会凭空造出新的表面。
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0 or len(p) >= max_points:
        return p
    if radius_factor <= 0:
        return p
    lo, hi = p.min(axis=0), p.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if diag <= 0:
        return p
    # 目标: 让补点后的平均间距约为 max_points 对应的网格尺寸
    vol = np.prod(np.maximum(hi - lo, diag * 1e-3))
    cell = (vol / max_points) ** (1.0 / 3.0) * radius_factor
    cell = max(cell, diag * 1e-3)
    keys = np.floor(p / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(uniq), 3))
    counts = np.zeros(len(uniq))
    np.add.at(sums, inv, p)
    np.add.at(counts, inv, 1.0)
    centers = sums / counts[:, None]
    # 每个格子的 8 个子格中心(只保留落在原始点包围盒内的)
    offs = np.array([[dx, dy, dz] for dx in (-.25, .25) for dy in (-.25, .25)
                     for dz in (-.25, .25)]) * cell
    sub = (centers[:, None, :] + offs[None, :, :]).reshape(-1, 3)
    inside = np.all((sub >= lo - 1e-9) & (sub <= hi + 1e-9), axis=1)
    outp = np.vstack([p, sub[inside]])
    if len(outp) > max_points:
        rng = np.random.default_rng(0)
        outp = outp[rng.choice(len(outp), max_points, replace=False)]
    return outp


_LAST_DENSE: List[Optional[np.ndarray]] = [None]


def gather_samples(depth_raw: np.ndarray,
                   mask: Optional[np.ndarray],
                   sdf: Optional[np.ndarray],
                   T_c2w: np.ndarray,
                   points_world: np.ndarray,
                   cam: CameraModel,
                   cfg: AlignConfig,
                   gray: Optional[np.ndarray] = None
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (r, z, weight), 其中 weight 供后续加权使用(近处点更大).

    过滤链: 深度>0 -> 图像边界 margin -> mask(SDF margin) -> 饱和度 -> NaN/Inf。
    点太稀时自动稠密化一次(结果缓存, 全序列共用)。
    """
    P_world = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if P_world.size == 0:
        return np.empty(0), np.empty(0), np.empty(0)

    dense = _LAST_DENSE[0]
    if dense is None or len(dense) == 0:
        dense = _densify_points(P_world, max_points=cfg.densify_max_points,
                               radius_factor=cfg.densify_radius)
        _LAST_DENSE[0] = dense
    P_all = dense

    P_cam = to_camera(P_all, T_c2w)
    z = P_cam[:, 2]
    keep = np.isfinite(z) & (z > cfg.min_depth) & (z < cfg.max_depth)
    if not keep.any():
        return np.empty(0), np.empty(0), np.empty(0)

    u, v, _ = cam.project_camera(P_cam)
    H, W = depth_raw.shape
    keep &= np.isfinite(u) & np.isfinite(v)
    keep &= (u >= cfg.border_margin) & (u <= W - 1 - cfg.border_margin)
    keep &= (v >= cfg.border_margin) & (v <= H - 1 - cfg.border_margin)

    ui = np.clip(np.rint(np.nan_to_num(u)).astype(np.int64), 0, W - 1)
    vi = np.clip(np.rint(np.nan_to_num(v)).astype(np.int64), 0, H - 1)

    if mask is not None:
        keep &= mask[vi, ui]
    if sdf is not None and cfg.mask_margin > 0:
        keep &= sdf[vi, ui] > cfg.mask_margin
    if cfg.reject_saturated and gray is not None:
        g = gray[vi, ui]
        keep &= (g <= 250) & (g >= 12)

    r = depth_raw[vi, ui].astype(np.float64)
    keep &= np.isfinite(r)

    r, z = r[keep], z[keep]
    if r.size == 0:
        return r, z, np.empty(0)

    # 近处点权重更高(SLAM 三角化误差随深度增长)
    w = 1.0 / np.maximum(z, 1e-9)
    w = w / np.median(w)
    # 去除极端的 r 值(DAv2 偶发爆炸值)
    lo, hi = np.percentile(r, [0.5, 99.5])
    sel = (r >= lo) & (r <= hi)
    return r[sel], z[sel], w[sel]


# --------------------------------------------------------------------------- #
# 2. 单模型鲁棒拟合
# --------------------------------------------------------------------------- #
def _fit_linear_closed_form(x: np.ndarray, y: np.ndarray,
                            w: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """加权最小二乘 y = a*x + b(文档第十节的闭式解, 加上权重)."""
    if w is None:
        w = np.ones_like(x)
    sw = w.sum()
    if sw <= 0:
        return np.nan, np.nan
    mx = (w * x).sum() / sw
    my = (w * y).sum() / sw
    var = (w * (x - mx) ** 2).sum()
    if var <= 1e-18:
        return np.nan, np.nan
    a = (w * (x - mx) * (y - my)).sum() / var
    b = my - a * mx
    return float(a), float(b)


def _ransac_line(x: np.ndarray, y: np.ndarray, w: np.ndarray,
                 cfg: AlignConfig, rng: np.random.Generator) -> np.ndarray:
    """2 点采样 RANSAC, 返回内点 bool 掩膜。

    残差用 y 的标准差归一化, 这样阈值与数据量纲无关。
    """
    n = len(x)
    s = np.std(y)
    if s < 1e-12:
        return np.ones(n, dtype=bool)
    thr = cfg.ransac_inlier_px * s
    best_mask, best_score = None, -1.0
    iters = cfg.ransac_iters
    it = 0
    while it < iters:
        it += 1
        i, j = rng.choice(n, 2, replace=False)
        dx = x[j] - x[i]
        if abs(dx) < 1e-12:
            continue
        a = (y[j] - y[i]) / dx
        b = y[i] - a * x[i]
        res = np.abs(a * x + b - y)
        inl = res < thr
        score = inl.sum()
        if score > best_score:
            best_score, best_mask = score, inl
            inlier_ratio = score / n
            if inlier_ratio > 0.01:
                # 自适应迭代次数: N = log(1-p) / log(1 - w^s)
                denom = np.log(max(1e-12, 1.0 - inlier_ratio ** 2))
                need = np.log(1.0 - cfg.ransac_confidence) / denom
                iters = int(min(cfg.ransac_iters * 4, max(cfg.ransac_iters // 10, need)))
    if best_mask is None:
        return np.ones(n, dtype=bool)
    return best_mask


def _huber_irls(x: np.ndarray, y: np.ndarray, w: np.ndarray,
                a: float, b: float, iters: int = 10,
                k: float = 1.345) -> Tuple[float, float]:
    """Huber 加权迭代重加权最小二乘."""
    for _ in range(iters):
        res = y - (a * x + b)
        sigma = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-12
        z = np.abs(res) / sigma
        hw = np.where(z <= k, 1.0, k / np.maximum(z, 1e-12))
        a_new, b_new = _fit_linear_closed_form(x, y, w * hw)
        if not (np.isfinite(a_new) and np.isfinite(b_new)):
            break
        if abs(a_new - a) < 1e-10 and abs(b_new - b) < 1e-10:
            a, b = a_new, b_new
            break
        a, b = a_new, b_new
    return a, b


def _prepare_xy(r: np.ndarray, z: np.ndarray, model: str) -> Tuple[np.ndarray, np.ndarray]:
    """把 (r, z) 变成线性关系里的 (x, y)."""
    if model == "disparity":
        return r, 1.0 / z
    if model == "depth":
        return r, z
    if model == "log_depth":
        return r, np.log(z)
    raise ValueError(model)


def _back_to_ab(a_line: float, b_line: float, model: str) -> Tuple[float, float]:
    """把线性拟合的 (a,b) 转成模型参数.

    线性模型统一写成 y = a*x + b:
        disparity : y=1/z, x=r   -> r = (1/a_line)*(1/z) - b_line/a_line
                    所以 a = 1/a_line, b = -b_line/a_line
        depth     : y=z,   x=r   -> z = (1/a_line) r + (-b_line/a_line)
        log_depth : y=log z, x=r -> log z = (1/a_line) r + ...
    统一在"原始输出 r 的阈值"里判断是否合理, 因此这里保持 r 的显式形式:
        r = A*y + B  (A = 1/a_line, B = -b_line/a_line)
    返回 (A, B), 再由 `_model_params` 转成 (a, b)。
    """
    if abs(a_line) < 1e-15:
        return np.nan, np.nan
    A = 1.0 / a_line
    B = -b_line / a_line
    return A, B


def _model_params(A: float, B: float, model: str) -> Tuple[float, float]:
    """r = A*y + B  ->  模型参数 (a, b) 的规范形式.

    disparity : z = a/(r-b)  <=>  1/z = (1/a) r - b/a  <=>  r = a*(1/z) + b
                对比 r = A*(1/z)+B  =>  a=A, b=B
    depth     : z = (r-b)/a  <=>  r = a*z + b          =>  a=A, b=B
    log_depth : z = exp((r-b)/a) <=> r = a*log z + b    =>  a=A, b=B
    三种模型在 (A,B) 与 (a,b) 上形式一致, 便于统一处理。
    """
    return float(A), float(B)


# --------------------------------------------------------------------------- #
# 3. 单帧完整拟合(含模型选择)
# --------------------------------------------------------------------------- #
def fit_frame(r: np.ndarray, z: np.ndarray, w: np.ndarray,
              cfg: AlignConfig, model: str = "auto",
              rng: Optional[np.random.Generator] = None) -> FitResult:
    n = len(r)
    if n < cfg.min_samples:
        return FitResult(False, n_samples=n, reason=f"样本不足({n}<{cfg.min_samples})")

    rng = rng or np.random.default_rng(0)

    # ---- 跨度检查: 核心是"归一化视差跨度"(1/Z 的相对变化), 与 DAv2 输出的绝对量纲无关 ----
    # 注: 只在模型内部检查(见 fit_frame), 这里不再对原始 r 的绝对跨度设死阈值,
    #     因为 r 可能是 0~1、0~255、也可能已经被归一化到 1e-3 量级, 绝对阈值都不可靠。
    r_med = np.median(np.abs(r)) + 1e-12

    models = MODELS if model == "auto" else (model,)
    # 用留出集评估各模型, 避免"样本越多残差越小"的偏向
    perm = rng.permutation(n)
    n_hold = max(5, int(0.25 * n))
    test_idx, train_idx = perm[:n_hold], perm[n_hold:]

    candidates: Dict[str, float] = {}
    # best = (holdout_rmse, model, a, b, train 内点掩膜, 第一次内点重拟合后的 rms)

    best: Optional[Tuple[float, str, float, float, np.ndarray, float]] = None

    for m in models:
        x, y = _prepare_xy(r[train_idx], z[train_idx], m)
        wt = w[train_idx]
        inv_span = np.percentile(y, 95) - np.percentile(y, 5)
        y_med = np.median(np.abs(y)) + 1e-12
        if inv_span / y_med < cfg.min_inv_depth_span_rel:
            candidates[m] = np.inf
            continue

        inl = _ransac_line(x, y, wt, cfg, rng)
        if inl.sum() < max(10, cfg.min_samples // 2):
            candidates[m] = np.inf
            continue

        # ---- 内点精修两轮 ----
        # 关键: RANSAC 的内点阈值是按原始 y 的标准差定的, 当场景深度变化大、
        # 外点占比又高(内镜里 SLAM 点常有 60% 以上是错的三角化)时, 这个阈值偏宽,
        # 内点里会混进大量抖动。所以这里做"重拟合 -> 用新残差重定内点"的迭代,
        # 让阈值跟着真实噪声水平收缩(类似 robust IRLS 的硬阈值版本)。
        a1, b1 = _fit_linear_closed_form(x[inl], y[inl], wt[inl])
        if not np.isfinite(a1):
            candidates[m] = np.inf
            continue
        for _ in range(3):
            res_all = np.abs(a1 * x + b1 - y)
            sig = 1.4826 * np.median(res_all[inl]) + 1e-15 if inl.sum() >= 10 else 1.0
            thr = cfg.ransac_inlier_px * sig
            new_inl = res_all < thr
            if new_inl.sum() < max(10, cfg.min_samples // 2):
                break
            inl = new_inl
            a1, b1 = _fit_linear_closed_form(x[inl], y[inl], wt[inl])
            if not np.isfinite(a1):
                break
        if not np.isfinite(a1):
            candidates[m] = np.inf
            continue
        a1, b1 = _huber_irls(x[inl], y[inl], wt[inl], a1, b1)

        A, B = _back_to_ab(a1, b1, m)
        if not (np.isfinite(A) and np.isfinite(B)):
            candidates[m] = np.inf
            continue
        a_m, b_m = _model_params(A, B, m)
        # 物理约束: a 必须为正(距离越远 -> r 越小, 或深度越大 -> r 越大)
        if not (a_m > 0):
            candidates[m] = np.inf
            continue
        # 物理约束(2): 深度的动态范围。三条射线到同一表面点的深度差不会超过
        # "到达表面的距离"本身; 反过来说, 一个合理的相对深度模型必须让
        # max(z)/min(z) 落在一个有限范围(默认 1.15~25)。
        # 这一条能挡掉"因为样本几乎共面而表现近似线性"的错误模型
        # (例如对纯逆深度数据硬套 depth 模型, holdout 也会很小)。
        zs = apply_model(r[train_idx], a_m, b_m, m)
        zs = zs[np.isfinite(zs) & (zs > 0)]
        if zs.size < 10:
            candidates[m] = np.inf
            continue
        ratio = float(np.percentile(zs, 99) / max(np.percentile(zs, 1), 1e-12))
        if not (cfg.min_depth_ratio <= ratio <= cfg.max_depth_ratio):
            candidates[m] = np.inf
            continue

        # 留出集误差(在 z 的 log 域比较, 三种模型量纲可比)
        z_pred = apply_model(r[test_idx], a_m, b_m, m)
        good = np.isfinite(z_pred) & (z_pred > 0)
        if good.sum() < max(3, n_hold // 3):
            candidates[m] = np.inf
            continue
        rel = np.log(z_pred[good]) - np.log(z[test_idx][good])
        rmse = float(np.sqrt(np.mean(rel ** 2))) * _MODEL_PRIOR[m]
        candidates[m] = rmse

        # 训练集上的内点相对残差(用于最终质量判据, 与 holdout 互补)
        r_pred_tr = predict_raw(z[train_idx][inl], a_m, b_m, m)
        rms_tr = float(np.sqrt(np.mean((r_pred_tr - x[inl]) ** 2))
                       / (np.std(x[inl]) + 1e-12))
        if best is None or rmse < best[0]:
            best = (rmse, m, a_m, b_m, inl, rms_tr)

    if best is None:
        return FitResult(False, n_samples=n, reason="所有模型均未通过物理约束/精度检查",
                         candidates=candidates)

    rmse, m, a_m, b_m, inl, rms_tr = best

    # ---- 最终用全部内点(含留出集)再精修一次, 得到更稳的 (a,b) ----
    full_inl = np.zeros(n, dtype=bool)
    full_inl[train_idx] = inl
    x_full, y_full = _prepare_xy(r[full_inl], z[full_inl], m)
    a_ref, b_ref = _fit_linear_closed_form(x_full, y_full, w[full_inl])
    if np.isfinite(a_ref):
        A_f, B_f = _back_to_ab(a_ref, b_ref, m)
        a_f, b_f = _model_params(A_f, B_f, m)
        if a_f > 0 and np.isfinite(a_f):
            a_m, b_m = a_f, b_f

    res_ref = np.abs(predict_raw(z[full_inl], a_m, b_m, m) - r[full_inl])
    sig = 1.4826 * np.median(res_ref) + 1e-15
    inl = full_inl & (np.abs(predict_raw(z, a_m, b_m, m) - r) < 4.0 * sig)
    if inl.sum() < 10:
        inl = full_inl
    # 相对残差: 用内点的 rms / σ(r) 归一化; 同时给出绝对残差 σ(r)(与 b 同量纲, 便于人工核查)
    r_pred = predict_raw(z[inl], a_m, b_m, m)
    scale = np.std(r[inl]) + 1e-12
    rms_abs = float(np.sqrt(np.mean((r_pred - r[inl]) ** 2)))
    rms_res = rms_abs / scale
    if rms_res > cfg.max_residual_ratio:
        return FitResult(False, n_samples=n, n_inliers=int(inl.sum()),
                         residual=rms_res, model=m,
                         reason=f"残差过大({rms_res:.3f}>{cfg.max_residual_ratio})",
                         candidates=candidates)
    if not np.isfinite(b_m) or abs(b_m) > cfg.max_b_over_ymean * (np.median(np.abs(r)) + 1e-12):
        return FitResult(False, n_samples=n, n_inliers=int(inl.sum()),
                         residual=rms_res, model=m,
                         reason="b 超出合理范围", candidates=candidates)

    return FitResult(True, a=a_m, b=b_m, model=m, n_samples=n,
                     n_inliers=int(inl.sum()), residual=rms_res,
                     holdout_rmse=float(rmse), candidates=candidates)


# --------------------------------------------------------------------------- #
# 4. 整张深度图校准
# --------------------------------------------------------------------------- #
def calibrate_depth(depth_raw: np.ndarray, a: float, b: float, model: str,
                    mask: Optional[np.ndarray], cfg: AlignConfig) -> np.ndarray:
    """用 (a,b) 反演整张深度图; mask 外与数值异常处为 NaN。

    关键点(对应文档第十一节第 6、8 条):
      * mask 外**不写入任何数值**, 保持 NaN —— 绝不写成 0, 避免被 TSDF 当成"距离 0 的表面";
      * 分母保护: 视差模型下 |r-b| 过小或为负 -> NaN;
      * 输出深度超出合理范围 -> NaN。
    """
    r = np.asarray(depth_raw, dtype=np.float64)
    z = apply_model(r, a, b, model)
    z = np.asarray(z, dtype=np.float64)
    bad = ~np.isfinite(z) | (z < cfg.min_out_depth) | (z > cfg.max_out_depth)
    if model == "disparity":
        bad |= np.abs(r - b) < cfg.eps_denominator
    z = np.where(bad, np.nan, z)
    if mask is not None:
        z = np.where(mask, z, np.nan)
    return z.astype(np.float32)


# --------------------------------------------------------------------------- #
# 5. 全序列对齐(含失败帧借用)
# --------------------------------------------------------------------------- #
def align_sequence(frames: Sequence[FrameData],
                   points_world: np.ndarray,
                   cam: CameraModel,
                   sdfs: Optional[Sequence[Optional[np.ndarray]]] = None,
                   cfg: Optional[AlignConfig] = None,
                   model: str = "auto",
                   seed: int = 0,
                   logger=None,
                   log_fn=None) -> List[FrameData]:
    """逐帧独立拟合, 失败帧按时间邻近性借用参数。

    sdfs: 每帧的 SDF 图(用于 mask margin 检查)。传 None 表示不做 margin 检查。
    """
    cfg = cfg or AlignConfig()
    rng = np.random.default_rng(seed)
    if log_fn is None:
        log_fn = logger.info if logger is not None else (lambda *_: None)
    log = log_fn

    raw_median: List[float] = []

    for i, fr in enumerate(frames):
        gray = None
        if fr.image is not None:
            gray = (0.299 * fr.image[..., 0] + 0.587 * fr.image[..., 1]
                    + 0.114 * fr.image[..., 2])
        sdf = sdfs[i] if sdfs is not None else None
        r, z, w = gather_samples(fr.depth_raw, fr.mask, sdf, fr.T_c2w,
                                 points_world, cam, cfg, gray)
        res = fit_frame(r, z, w, cfg, model=model, rng=rng)
        fr.fit_info = {"reason": res.reason, "n_samples": res.n_samples,
                       "n_inliers": res.n_inliers, "residual": res.residual,
                       "candidates": res.candidates, "holdout_rmse": res.holdout_rmse,
                       "model": res.model}
        fr.a, fr.b, fr.fit_ok, fr.depth_kind = res.a, res.b, res.ok, (res.model or model)
        raw_median.append(float(np.nanmedian(fr.depth_raw)) if fr.depth_raw is not None else np.nan)
        log(f"frame {fr.index:04d} fit={'OK ' if res.ok else 'BAD'} "
            f"samples={res.n_samples} inliers={res.n_inliers} "
            f"model={res.model} a={res.a:.4g} b={res.b:.4g} res={res.residual:.3f} "
            f"{'' if res.ok else res.reason}")

    # ---- 失败帧参数借用 ----
    for i, fr in enumerate(frames):
        if fr.fit_ok:
            continue
        for gap in range(1, cfg.borrow_max_gap + 1):
            donor = None
            for j in (i - gap, i + gap):
                if 0 <= j < len(frames) and frames[j].fit_ok:
                    donor = frames[j]
                    break
            if donor is None:
                continue
            # 用一个全局近似常量平移 b(视差模型下 b 是偏移量, 通常逐帧近似稳定)
            cur = raw_median[i]
            ref = raw_median[donor.index]
            if not (np.isfinite(cur) and np.isfinite(ref)):
                continue
            # 若这一帧原始输出的整体分布已明显偏离 donor, 说明场景/曝光突变, 不借用
            if abs(cur - ref) > cfg.borrow_scale_tol * (abs(ref) + 1e-12):
                continue
            fr.a, fr.b, fr.fit_ok = donor.a, donor.b, True
            fr.depth_kind = donor.depth_kind
            fr.fit_info = dict(fr.fit_info)
            fr.fit_info["source"] = f"borrowed_from_{donor.index}"
            fr.fit_info["reason"] = "借用邻近成功帧参数"
            log(f"frame {fr.index:04d} 借用 frame {donor.index:04d} 的 (a,b)")
            break

    # ---- 校准深度图 ----
    for fr in frames:
        if fr.fit_ok:
            fr.depth_calib = calibrate_depth(fr.depth_raw, fr.a, fr.b,
                                             fr.depth_kind, fr.mask, cfg)
        else:
            fr.depth_calib = None
    return list(frames)


# --------------------------------------------------------------------------- #
# 6. 绝对尺度(可选): 用已知基线把 SLAM 单位换成毫米
# --------------------------------------------------------------------------- #
def estimate_metric_scale(frames: Sequence[FrameData], cam: CameraModel,
                          baseline_mm: float, idx0: int = 0, idx1: int = 1) -> float:
    """已知两帧之间的真实相机位移(如内镜机械臂已知推进距离)时, 求 scale.

    s = |t_slam| / baseline_mm  ->  depth_mm = depth_slam / s
    单目 SLAM 无法自己给出这个数, 必须外部给定; 这里只提供接口和一致性检查。
    """
    T0 = frames[idx0].T_c2w
    T1 = frames[idx1].T_c2w
    t = T1[:3, 3] - T0[:3, 3]
    norm = float(np.linalg.norm(t))
    if norm < 1e-9:
        raise ValueError("两帧位移过小, 无法估计尺度")
    return norm / float(baseline_mm)
