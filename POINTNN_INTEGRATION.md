# Point-NN 集成说明

本文档说明如何在 PatchGrasp 项目中使用 Point-NN（非参数化点云特征提取）和 Point-PN（参数化点云特征提取）两种特征提取方案。

## 概述

本项目集成了 CVPR 2023 论文 [Parameter is Not All You Need](https://github.com/ZrrSkywalker/Point-NN) 中的 Point-NN 和 Point-PN 网络：

- **Point-PN (`pointpn` 模式)**: 参数化网络，类似于 PointNet++，但使用更高效的几何编码
- **Point-NN (`pointnn` 模式)**: 完全非参数化网络，无需训练即可提取特征

此外，我们还实现了 **PointNNMultiGraspNet**，它基于 Point-NN 的特征提取，并结合了**原型软回归（Prototype-based Soft Regression）**来进行 offset 和 width 的预测。

## 文件结构

```
models/
├── pointnn.py                    # Point-NN 和 Point-PN 实现
├── pointpn.py                    # Point-PN（已存在的实现）
├── localgraspnet.py              # 更新：添加 pointnn/pointpn 模式支持
└── localgraspnet_nn.py           # 新增：PointNNMultiGraspNet + 原型软回归

train_graspnet_local_nn.py        # 新增：Point-NN 训练脚本（带记忆库）
train_graspnet_local_nn.sh        # 新增：训练启动脚本
test_pointnn_grasp.py             # 新增：功能测试脚本
```

## 使用方式

### 1. Point-PN 模式（参数化）

Point-PN 使用与原有训练流程相同的训练脚本：

```bash
python train_graspnet_local.py \
  --mode pointpn \
  --embed-dim 256 \
  --group-num 512 \
  ...
```

在 `localgraspnet.py` 中，Point-PN 的配置：
- `embed_dim` 会被乘以 3（与原始 Point-PN 一致）
- 4 个阶段，每个阶段的维度扩展为 [2, 2, 2, 1]
- 最终特征维度：`embed_dim * 3 * 8`

### 2. Point-NN 模式（非参数化 - 基础版）

Point-NN 可以在 `PointMultiGraspNet` 中作为特征提取器使用：

```python
from models.localgraspnet import PointMultiGraspNet

net = PointMultiGraspNet(
    k_cls=49,
    mode='pointnn',      # 使用 Point-NN
    embed_dim=72,        # 需要能被 6 整除
    points=512,
    ...
)
```

注意：
- `embed_dim` 应该能被 6 整除（用于位置编码）
- 特征维度会经过 4 个阶段翻倍：`embed_dim * 16`
- k_neighbors 会根据点数自动调整

### 3. PointNNMultiGraspNet（带原型软回归）

这是为 Point-NN 专门设计的模型，支持**基于原型的软回归**：

```python
from models.localgraspnet_nn import PointNNMultiGraspNet

net = PointNNMultiGraspNet(
    k_cls=49,
    embed_dim=72,
    points=512,
    memory_bank_size=50000,      # 记忆库大小
    top_k_prototypes=50,         # Top-K 原型数
    temperature=0.1,             # 软回归温度系数
)
```

#### 原型软回归原理

对于 offset 和 width 的回归，我们不使用传统的 MLP，而是：

1. **训练阶段**：
   - 使用 Point-NN 提取非参数化特征
   - 保存 (feature, target) 对到记忆库
   - 同时使用参数化头进行训练

2. **推理阶段（use_prototype=True）**：
   - 提取查询特征
   - 计算与记忆库中所有原型的余弦相似度
   - 使用 softmax 归一化的相似度作为权重
   - 对存储的目标值进行加权平均（软回归）

```python
# 推理时使用原型软回归
features, pred, offset, theta_cls, theta_offset, width_reg = net(
    points, use_prototype=True
)
```

### 4. 训练 PointNNMultiGraspNet

使用专门的训练脚本：

```bash
bash train_graspnet_local_nn.sh
```

或手动运行：

```bash
python train_graspnet_local_nn.py \
  --mode pointnn \
  --embed-dim 72 \
  --memory-bank-size 50000 \
  --top-k-prototypes 50 \
  --prototype-temp 0.1 \
  --use-prototype \  # 验证时使用原型软回归
  ...
```

特殊参数：
- `--memory-bank-size`: 特征记忆库最大容量
- `--top-k-prototypes`: 软回归时使用的最近原型数
- `--prototype-temp`: softmax 温度系数
- `--use-prototype`: 验证/测试时启用原型软回归

## 技术细节

### Point-NN 架构修复

原始 Point-NN 代码存在一些问题，我们进行了修复：

1. **输入维度处理**：Point_NN.forward 接收 [B, N, 3]，内部转换为 [B, 3, N]
2. **FPS_kNN 坐标格式**：正确处理 [B, N, 3] 和 [B, 3, N] 之间的转换
3. **EncNP 迭代更新**：确保每次迭代后 xyz 格式正确

### 原型软回归公式

给定查询特征 $q$ 和记忆库中的原型 $\{p_i, t_i\}$（特征，目标）：

1. 计算相似度：$s_i = \frac{q \cdot p_i}{||q|| \cdot ||p_i||}$
2. 温度缩放：$s_i' = s_i / \tau$
3. Softmax 权重：$w_i = \frac{\exp(s_i')}{\sum_j \exp(s_j')}$
4. 软回归预测：$\hat{t} = \sum_i w_i \cdot t_i$

## 性能考虑

1. **内存使用**：
   - Point-NN 不需要梯度，节省显存
   - 记忆库大小影响内存使用（默认 50K 约需 100MB）

2. **推理速度**：
   - Point-NN 前向传播较快（无参数计算）
   - 原型软回归需要计算与所有原型的相似度，可使用 Top-K 加速

3. **训练稳定性**：
   - Point-NN 特征稳定，不易过拟合
   - 记忆库需要预热（前几轮训练填充）

## 参考资料

1. Point-NN Paper: [Parameter is Not All You Need](https://arxiv.org/abs/2303.08134)
2. Point-NN Code: https://github.com/ZrrSkywalker/Point-NN
3. Prototype-based Soft Regression 思想来源于 SegNN 和记忆库相关方法

## 常见问题

**Q: Point-NN 模式是否支持训练？**
A: 基础版 `pointnn` 模式（在 PointMultiGraspNet 中）不支持训练，因为特征提取器没有梯度。使用 PointNNMultiGraspNet 可以训练参数化的头，同时利用 Point-NN 特征。

**Q: 记忆库是否需要定期清空？**
A: 不需要。记忆库使用 FIFO 策略，当超过最大容量时会自动移除最早的样本。

**Q: 原型软回归是否总是比参数化回归好？**
A: 不一定。原型软回归在训练数据覆盖充分的区域表现更好，但在分布外数据上可能不如参数化方法。建议根据实际任务选择或结合两种方法。
