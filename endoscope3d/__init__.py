"""endoscope3d —— 内镜视频 + 单目 SLAM 位姿 + DepthAnythingV2 + TSDF 的三维重建工具包.

模块划分(与常见"一个大脚本"的写法不同, 这里按职责拆分, 每个模块都可单独 import 测试):
    io_utils       : 文件 IO、ONE SLAM / DepthAnythingV2 输出格式适配
    mask           : 内镜圆形有效视野 mask(固定 / 逐帧 / 带符号距离域)
    depth_align    : DAv2 深度类型判定 + 逐帧尺度对齐 + 失败帧补洞
    tsdf           : 纯 numpy 向量化 TSDF 融合(带 mask / 无效深度处理)
    meshing        : 稀疏体素转稠密 + Marching Cubes(带权重阈值)
    viz            : 散点图 / 点云叠加 / 网格导出(ply + html)
    pipeline       : 把上面串起来的端到端流程
"""

__version__ = "1.0.0"
