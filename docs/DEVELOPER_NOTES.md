# HomographyNet 开发者自记笔记

这份文档是为了快速回忆代码结构与关键超参，方便后续继续开发或调试。

## 目录
- [整体架构](#整体架构)
- [数据管线](#数据管线)
- [模型实现](#模型实现)
- [损失与监督](#损失与监督)
- [训练脚本要点](#训练脚本要点)
- [推理与预处理](#推理与预处理)

## 整体架构
- 入口模块：`train.py` 负责训练、日志与检查点；`inference.py` 用于加载权重做预测。
- 核心模型：`model/homography_net.py` 的 `HomographyNet`（单阶段）和 `IterativeHomographyNet`（多阶段细化）。
- 特征抽取：`model/backbone.py` 实现 XFeat 兼容的轻量级骨干，支持加载 `xfeat.pt` 预训练权重。
- 数据：`dataset.py` 生成合成/真实图像对，并直接在归一化坐标 [-1,1] 中采样单应矩阵，避免缩放/裁剪后的坐标错位。

## 数据管线
- `HomographyDataset`：
  - 读取单张灰度图，直接 resize 到目标大小；不再额外留边。
  - 单应变换直接在归一化坐标生成（`generate_normalized_homography` 或 `generate_4point_normalized_homography`）。
  - `__getitem__` 返回 `img1`（原图）、`img2`（Warp 后）、`H`、`delta_h`。
  - 可选课程学习：`generate_curriculum_homography` 根据 epoch 线性提升 difficulty。
  - 光度增强集中在 `img2` 上，包含亮度/对比度、模糊、噪声、运动模糊。
- `SyntheticPairDataset`：无需真实图像，在线生成随机纹理+形状的灰度图，再用同样的归一化单应矩阵 warp 生成配对。
- `create_dataloader`：根据 `synthetic`/`img_dir` 选择数据集，支持 4point/随机/混合三种变换策略，并开启 `persistent_workers`。

## 模型实现
- `HomographyNet`：
  - **Backbone**：`XFeatBackbone` 输出 (B, 64, H/8, W/8) 特征，支持 `load_xfeat_weights` 部分加载预训练权重。
  - **Head**：
    - `HomographyHead`（simple）：拼接特征，三次 stride=2 下采样后全局池化，MLP 回归 8 个 `delta_h` 参数。
    - `AttentionHomographyHead`（attention）：先做 cross-attention，特征差分后下采样+MLP 回归 8 参数。
  - 参数化：`delta_to_homography` 将 8 维偏移映射到 `H = I + delta`，方便训练稳定。
- `IterativeHomographyNet`：
  - 先用主头得到初始 `H`，再多次迭代：warp `feat2`、用 refinement head 预测残差、矩阵连乘细化。
  - 可返回中间层的 `(H_list, delta_h_list)` 供多尺度监督。

## 损失与监督
- 位置/几何：
  - `corner_loss` / `robust_corner_loss`：以四个角点像素误差为主监督，robust 版本使用 Huber。
  - `grid_flow_loss`：在稀疏网格比较光流，训练更稳定。
  - `parameter_loss`：直接回归 8 参数的 L1/L2/SmoothL1。
- 像素/特征：
  - `photometric_loss`：将 `img2` warp 回 `img1`，按有效区域计算差异。
  - `feature_consistency_loss`：warp 后的特征余弦相似度，鼓励特征稳健。
- XFeat 监督：`XFeatSupervisor` 用 XFeat + MAGSAC 计算教师单应矩阵，随机采样部分 batch 参与监督以节约算力。
- 组合：`HomographyLoss` 根据权重组合 corner/param/flow/photo/feat；`MultiScaleLoss` 为迭代模型在各尺度累加（后期权重更高）。

## 训练脚本要点
- 解析参数：可选 `--synthetic`、`--homography_type [random|4point|mixed]`、`--use_curriculum`、`--iterative` 等。
- 优化：
  - `HomographyNet.get_param_groups` 支持骨干与头不同学习率（默认 lr_backbone=1e-5, lr_head=1e-4）。
  - 支持 AMP（`--use_amp`）和梯度裁剪。
- 日志与检查点：
  - 目录形如 `checkpoints/%Y%m%d_%H%M%S/`，保存 `best.pth`（最低 MACE）、`last.pth` 和周期性 `epoch_xxx.pth`。
  - `MetricsLogger` 记录 CSV；TensorBoard 写在 `logs/` 子目录。
- 评估：
  - 使用 `mace_loss`（Mean Average Corner Error）评估；
  - `--val_dir` 提供验证集时按 `val_freq` 运行验证并更新最佳模型。

## 推理与预处理
- 预处理工具在 `utils.py`：`preprocess_image_for_network` 将 PIL/numpy/tensor 统一转为 (1,1,H,W) 的灰度张量并 resize；`rgb_to_grayscale` 提供单独转换。
- 推理（参考 `inference.py`）：
  - 加载 `HomographyNet` 并设定 head/backbone 配置、权重路径。
  - 对两张输入图像预处理后前向推理得到 `H`/`delta_h`，如需迭代模型可取最终 `H_list[-1]`。
  - 若需要将归一化坐标的 `H` 转回像素空间，记得使用与训练一致的图像尺寸和尺度矩阵。
