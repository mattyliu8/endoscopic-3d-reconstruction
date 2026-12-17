"""诊断: DAv2 每帧的"刻度"(归一化常数)在时序上到底是独立跳变还是慢变漂移。
只读统计量, 不改任何重建代码。"""
from cli_paths import parse_paths
P = parse_paths('check scale drift')

import os
import numpy as np

DEP = str(P.depth_dir)
N = 220

rows = []
for i in range(1, N + 1):
    p = os.path.join(DEP, f"{i:08d}_depth.npy")
    if not os.path.exists(p):
        print(f"缺帧 {i}")
        continue
    r = np.load(p)
    v = np.isfinite(r) & (r > 0)
    rv = r[v]
    if rv.size < 1000:
        print(f"帧 {i} 有效像素过少 {rv.size}")
        continue
    rows.append((
        i,
        float(v.mean()),                                   # 有效区占比
        float(np.median(rv)),                              # 刻度 offset 代理
        float(np.percentile(rv, 5)),
        float(np.percentile(rv, 95)),
        float(np.percentile(rv, 75) - np.percentile(rv, 25)),  # 刻度 scale 代理(IQR)
        float(rv.std()),
    ))

a = np.array(rows)
fr = a[:, 0].astype(int)
cover, med, p5, p95, iqr, std = (a[:, k] for k in range(1, 7))
m = len(med)
print(f"参与帧数 = {m}, 帧号 {fr.min()}~{fr.max()}")
print(f"有效区占比: 中位 {np.median(cover):.3f}, 范围 {cover.min():.3f}~{cover.max():.3f}")
print("")
print("=== 每帧 r 中位数(刻度 offset 代理) ===")
print(f"  min={med.min():.2f}  max={med.max():.2f}  mean={med.mean():.2f}  std={med.std():.2f}")
print("  前12帧:", np.round(med[:12], 1).tolist())
print("  帧 45~56:", np.round(med[44:56], 1).tolist())
print("  帧 95~100:", np.round(med[94:100], 1).tolist())
print("")
print("=== 每帧 IQR(刻度 scale 代理) ===")
print(f"  min={iqr.min():.2f}  max={iqr.max():.2f}  mean={iqr.mean():.2f}  std={iqr.std():.2f}")
print("")

# --- 1) 帧间是否"有关联": lag-1 自相关 ---
def acf(x, lag):
    x0 = x[:-lag] - x.mean()
    x1 = x[lag:] - x.mean()
    d = np.sqrt((x0 * x0).sum() * (x1 * x1).sum())
    return float((x0 * x1).sum() / d) if d > 0 else float("nan")

print("=== lag 自相关(越高=帧间越连续) ===")
for lag in (1, 2, 3, 5, 10, 20):
    print(f"  lag={lag:2d}  med={acf(med, lag):+.3f}  iqr={acf(iqr, lag):+.3f}  std={acf(std, lag):+.3f}")
print("")

# --- 2) |Δ| 随帧间隔 k 的增长: 慢变漂移 vs 各帧独立 ---
print("=== |中位数差| 随帧间隔 k 的变化 ===")
print("  (若随 k 明显增大 -> 随机游走/慢变, 该用窗口; 若立刻饱和 -> 各帧独立)")
rng = np.random.default_rng(0)
for k in (1, 2, 4, 8, 16, 32, 64, 128):
    if k >= m:
        continue
    d = np.abs(med[k:] - med[:-k])
    # 随机帧对基线
    ia = rng.integers(0, m, 20000)
    ib = rng.integers(0, m, 20000)
    rand = np.abs(med[ia] - med[ib])
    print(f"  k={k:3d}: 中位 {np.median(d):6.2f}  均值 {d.mean():6.2f}  P90 {np.percentile(d,90):6.2f}   |  随机帧对中位 {np.median(rand):6.2f}")
print("")

# --- 3) 有没有整体趋势(内镜推进/转向 -> 逐帧归零会抹掉的真实信号) ---
slope = np.polyfit(fr, med, 1)[0]
# Spearman
def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return acf(rx * 0 + ry, 0) if False else float(np.corrcoef(rx, ry)[0, 1])
rho = spearman(fr, med)
print("=== 整体趋势 ===")
print(f"  median 对帧号的线性斜率 = {slope:+.4f} /帧  (100帧累计 {slope*100:+.1f})")
print(f"  Spearman(帧号, median) = {rho:+.3f}")
print("  分段中位数均值:")
for s, e in ((1, 55), (56, 110), (111, 165), (166, 220)):
    sel = (fr >= s) & (fr <= e)
    if sel.any():
        print(f"    帧 {s:3d}~{e:3d}: {med[sel].mean():7.2f}")
print("")

# --- 4) 相邻帧跳变 vs 整体漂移: 判断"逐帧归零"是不是误伤 ---
d1 = np.abs(np.diff(med))
print("=== 相邻帧变化 vs 全程变化 ===")
print(f"  |Δmedian| 相邻帧: 中位 {np.median(d1):.2f}, 均值 {d1.mean():.2f}, 最大 {d1.max():.2f}")
print(f"  全程极差: {med.max()-med.min():.2f}")
print(f"  全程极差 / 相邻帧中位变化 = {(med.max()-med.min())/max(np.median(d1),1e-9):.1f} 倍")
print(f"  (远大于 1 说明存在真实慢变趋势, 每帧减中位数会把它一起消掉)")
print("")

# --- 5) 局部窗口内 vs 窗口间: 直接回答"窗口该多大" ---
print("=== 窗口内一致性 vs 窗口间差异(前100帧) ===")
mm = med[:100]
for w in (1, 3, 5, 10, 20, 50):
    intra, inter = [], []
    for s in range(0, 100 - w, w):
        seg = mm[s:s + w]
        if len(seg) > 1:
            intra.append(np.std(seg))
    for s in range(0, 100 - 2 * w, 2 * w):
        inter.append(abs(mm[s:s + w].mean() - mm[s + w:s + 2 * w].mean()))
    print(f"  窗口 w={w:2d}: 窗内中位 std={np.median(intra) if intra else float('nan'):.2f}  "
          f"相邻窗均值差中位={np.median(inter) if inter else float('nan'):.2f}")
