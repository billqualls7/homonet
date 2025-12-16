# 最终使用的损失函数

## 默认损失函数组合

根据代码实现，**最终使用的损失函数**为以下四个损失项的加权组合：

$$
\mathcal{L}_{total} = 1.0 \cdot \mathcal{L}_{robust\_corner} + 0.5 \cdot \mathcal{L}_{flow} + 0.1 \cdot \mathcal{L}_{param} + 0.1 \cdot \mathcal{L}_{feat}
$$

### 1. 鲁棒角点损失 (Robust Corner Loss) - 权重: 1.0

**默认启用**，使用 Huber Loss 形式：

$$
\mathcal{L}_{robust\_corner} = \frac{1}{B} \sum_{b=1}^{B} \frac{1}{4} \sum_{i=1}^{4} \ell_{huber}(e^{(b,i)}, \delta)
$$

其中：
- $e^{(b,i)} = \| \mathbf{p}_{pred}^{(b,i)} - \mathbf{p}_{gt}^{(b,i)} \|_2$ (像素误差)
- $\delta = 5.0$ 像素（Huber阈值）
- Huber Loss：
  $$
  \ell_{huber}(e, \delta) = \begin{cases}
  \frac{1}{2} e^2 & \text{if } e < 5.0 \\
  5.0 \cdot (e - 2.5) & \text{otherwise}
  \end{cases}
  $$

**作用**：主要监督信号，在4个图像角点处计算误差，对异常值鲁棒。

### 2. 网格流损失 (Grid Flow Loss) - 权重: 0.5

**默认启用**，在密集网格上计算流场误差：

$$
\mathcal{L}_{flow} = \frac{1}{B} \sum_{b=1}^{B} \frac{1}{N} \sum_{j=1}^{N} \| \mathbf{f}_{pred}^{(b,j)} - \mathbf{f}_{gt}^{(b,j)} \|_2
$$

其中：
- $N = 16 \times 16 = 256$ 个网格点
- 在归一化坐标 $[-1, 1]$ 上均匀采样

**作用**：提供更密集的监督信号，比仅使用4个角点更稳定，有助于训练收敛。

### 3. 参数损失 (Parameter Loss) - 权重: 0.1

**默认启用**，直接对8个单应性参数进行回归：

$$
\mathcal{L}_{param} = \frac{1}{B} \sum_{b=1}^{B} \ell_{smooth\_l1}(\delta h_{pred}^{(b)}, \delta h_{gt}^{(b)})
$$

使用 Smooth L1 Loss：
$$
\ell_{smooth\_l1}(\mathbf{x}, \mathbf{y}) = \frac{1}{8} \sum_{i=1}^{8} \begin{cases}
\frac{1}{2} (x_i - y_i)^2 & \text{if } |x_i - y_i| < 1 \\
|x_i - y_i| - \frac{1}{2} & \text{otherwise}
\end{cases}
$$

**作用**：辅助损失，直接约束参数空间，有助于稳定训练。

### 4. 特征一致性损失 (Feature Consistency Loss) - 权重: 0.1

**默认启用**，确保变换后的特征与原始特征匹配：

$$
\mathcal{L}_{feat} = \frac{1}{B} \sum_{b=1}^{B} \frac{1}{|\Omega_{valid}^{(b)}|} \sum_{(x,y) \in \Omega_{valid}^{(b)}} (1 - \cos(\mathbf{f}_1^{(b)}(x,y), \mathbf{f}_2^{(b)}(H_{pred}^{(b)-1}(x,y))))
$$

其中：
- $\mathbf{f}_1^{(b)}, \mathbf{f}_2^{(b)}$ 是归一化的特征图
- 余弦相似度：$\cos(\mathbf{a}, \mathbf{b}) = \mathbf{a}_{norm} \cdot \mathbf{b}_{norm}$
- $\Omega_{valid}^{(b)}$ 是有效像素区域

**作用**：鼓励网络学习几何不变的特征，提高特征匹配质量。

## 可选损失函数

以下损失函数默认**关闭**（权重为0），但可以通过参数启用：

### 5. XFeat 监督损失 (XFeat Supervision Loss) - 权重: 0.0 (可选)

**默认关闭**，可通过 `--xfeat_weight` 启用（推荐值：0.2-0.3）：

$$
\mathcal{L}_{xfeat} = \frac{1}{|\mathcal{S}|} \sum_{b \in \mathcal{S}} \mathcal{L}_{robust\_corner}(H_{pred}^{(b)}, H_{xfeat}^{(b)})
$$

其中：
- $\mathcal{S}$ 是随机采样的样本子集（概率 $p_{xfeat} = 0.1$，默认只对10%样本计算）
- $H_{xfeat}^{(b)}$ 通过 XFeat 特征匹配 + MAGSAC 估计获得

**启用方式**：
```bash
python train.py --xfeat_weight 0.3 --xfeat_prob 0.1
```

**作用**：使用传统CV方法（XFeat + MAGSAC）作为教师信号，提供更强的监督，但计算开销较大。

### 6. 光度损失 (Photometric Loss) - 权重: 0.0 (可选)

**默认关闭**，可通过 `--photo_weight` 启用：

$$
\mathcal{L}_{photo} = \frac{1}{B} \sum_{b=1}^{B} \frac{1}{|\Omega_{valid}^{(b)}|} \sum_{(x,y) \in \Omega_{valid}^{(b)}} |I_1^{(b)}(x,y) - I_2^{(b)}(H_{pred}^{(b)-1}(x,y))|
$$

**作用**：图像重建误差，但可能对光照变化敏感。

## 完整损失函数公式

### 默认配置（推荐）

$$
\mathcal{L}_{total} = 1.0 \cdot \mathcal{L}_{robust\_corner} + 0.5 \cdot \mathcal{L}_{flow} + 0.1 \cdot \mathcal{L}_{param} + 0.1 \cdot \mathcal{L}_{feat}
$$

### 带 XFeat 监督（更高精度）

$$
\mathcal{L}_{total} = 1.0 \cdot \mathcal{L}_{robust\_corner} + 0.5 \cdot \mathcal{L}_{flow} + 0.1 \cdot \mathcal{L}_{param} + 0.1 \cdot \mathcal{L}_{feat} + 0.2 \cdot \mathcal{L}_{xfeat}
$$

## 代码中的实现

```python
# 默认损失函数配置
criterion = HomographyLoss(
    corner_weight=1.0,        # 鲁棒角点损失
    param_weight=0.1,          # 参数损失
    flow_weight=0.5,           # 网格流损失
    feat_weight=0.1,          # 特征一致性损失（默认启用）
    photo_weight=0.0,          # 光度损失（默认关闭）
    use_robust_corner=True,     # 使用Huber Loss
    robust_delta=5.0           # Huber阈值（像素）
)

# 可选：添加XFeat监督
if xfeat_weight > 0:
    loss = loss + xfeat_weight * xfeat_loss
```

## 损失函数权重总结表

| 损失项 | 默认权重 | 是否启用 | 作用 |
|--------|---------|---------|------|
| **鲁棒角点损失** | 1.0 | ✅ 是 | 主要监督信号 |
| **网格流损失** | 0.5 | ✅ 是 | 密集网格监督 |
| **参数损失** | 0.1 | ✅ 是 | 参数空间约束 |
| **特征一致性损失** | 0.1 | ✅ 是 | 特征匹配约束 |
| XFeat监督损失 | 0.0 | ❌ 否（可选） | 传统CV教师信号 |
| 光度损失 | 0.0 | ❌ 否（可选） | 图像重建误差 |

## 训练命令示例

### 基础训练（默认配置）
```bash
python train.py --data_dir /path/to/images \
    --epochs 100 \
    --batch_size 32
```

### 带XFeat监督的训练
```bash
python train.py --data_dir /path/to/images \
    --epochs 100 \
    --xfeat_weight 0.3 \
    --xfeat_prob 0.1
```

### 自定义权重
```bash
python train.py --data_dir /path/to/images \
    --corner_weight 1.0 \
    --flow_weight 0.5 \
    --param_weight 0.1 \
    --use_robust_corner \
    --robust_delta 5.0
```

## 评估指标

训练过程中使用 **MACE (Mean Average Corner Error)** 作为评估指标：

$$
\text{MACE}^{(b)} = \frac{1}{4} \sum_{i=1}^{4} \| \mathbf{p}_{pred}^{(b,i)} - \mathbf{p}_{gt}^{(b,i)} \|_2
$$

单位为像素，用于选择最佳模型。

