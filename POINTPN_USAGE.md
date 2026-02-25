# Point-PN 使用指南

本文档介绍如何在 PatchGrasp 中使用 Point-PN 作为点云特征提取 backbone。

## 概述

Point-PN 是 CVPR 2023 论文 "Parameter is Not All You Need" 中提出的参数化点云网络。相比传统的 PointMLP，Point-PN 具有以下特点：

- **更少的参数量**：比 PointMLP 少约 3-4 倍参数（~31K vs ~107K）
- **高效的几何编码**：使用 PosE_Geo 进行局部几何特征提取
- **渐进式特征扩展**：4 个阶段逐步扩展特征维度

## 使用方式

### 作为 Backbone 选项

Point-PN 已集成到 `PointMultiGraspNet` 中，通过 `mode` 参数选择：

```python
from models.localgraspnet import PointMultiGraspNet

net = PointMultiGraspNet(
    k_cls=49,
    in_dim=6,
    points=512,
    theta_k_cls=6,
    embed_dim=48,          # 基础嵌入维度
    anchor_w=100.0,
    dropout_p=0.2,
    mode='pointpn',        # 选择 Point-PN backbone
    use_info=True
)
```

### 使用原有训练脚本

Point-PN 使用与其他 backbone 相同的训练脚本：

```bash
python train_graspnet_local.py \
  --mode pointpn \       # 选择 Point-PN
  --embed-dim 48 \       # 嵌入维度
  --group-num 512 \
  --center-num 128 \
  --anchor-num 7 \
  --anchor-k 6 \
  --anchor-w 60 \
  --batch-size 8 \
  --lr 1e-3 \
  --epochs 20 \
  --patch-only \
  --norm-space \
  --adaptive-patch \
  --use-info \
  --anchor-shift \
  --dataset-path '/path/to/dataset' \
  --scene-path '/path/to/graspnet' \
  --local-data-path '/path/to/local_data' \
  --hggd-checkpoint '/path/to/hggd_checkpoint.pt' \
  --description 'pointpn_exp'
```

## 嵌入维度说明

Point-PN 的 `embed_dim` 处理流程：

1. **初始缩放**：先除以 16（与其他模式对齐）
   ```python
   embed_dim //= 16
   ```

2. **Point-PN 缩放**：再乘以 3
   ```python
   embed_dim = embed_dim * 3
   ```

3. **阶段扩展**：4 个阶段，扩展系数 [2, 2, 2, 1]
   ```
   final_dim = embed_dim * 2 * 2 * 2 * 1 = embed_dim * 8
   ```

### 推荐配置

| 用户设置 | 实际嵌入维度 | 最终特征维度 |
|---------|------------|-------------|
| 48      | 9 (48/16*3) | 72          |
| 96      | 18          | 144         |
| 192     | 36          | 288         |
| 384     | 72          | 576         |

**建议**：使用 48 或 96 作为起始值。

## 三种 Backbone 对比

```python
# 1. PointMLP (默认)
net = PointMultiGraspNet(mode='pointmlp', embed_dim=256, ...)
# 参数量: ~107K, 特征维度: 256

# 2. Point-PN (轻量级)
net = PointMultiGraspNet(mode='pointpn', embed_dim=48, ...)
# 参数量: ~31K, 特征维度: 72

# 3. Point-NN (非参数化)
net = PointMultiGraspNet(mode='pointnn', embed_dim=72, ...)
# 参数量: ~4K, 特征维度: 1152, 需要原型软回归训练
```

| Backbone | 参数量 | 特征维度 | 训练方式 | 适用场景 |
|---------|-------|---------|---------|---------|
| PointMLP | ~107K | 256 | 端到端 | 通用 |
| **Point-PN** | **~31K** | **72** | **端到端** | **资源受限** |
| Point-NN | ~4K | 1152 | 头训练+记忆库 | 原型学习 |

## 性能测试

```bash
# 运行 Point-PN 测试
python test_pointpn_grasp.py
```

预期输出：
- 基础前向传播测试 ✓
- 训练模式（梯度计算）✓
- 不同嵌入维度测试 ✓
- 推理速度测试 ✓
- 与 PointMLP 对比 ✓
- 保存/加载测试 ✓

## 完整训练示例

```bash
#!/bin/bash
# Point-PN 训练示例

CUDA_VISIBLE_DEVICES=0 python train_graspnet_local.py \
  --world-size 1 \
  --rank 0 \
  --epochs 20 \
  --batch-size 8 \
  --lr 1e-3 \
  --center-num 128 \
  --group-num 512 \
  --embed-dim 48 \        # Point-PN 使用较小的 embed_dim
  --anchor-num 7 \
  --anchor-k 6 \
  --anchor-z 20 \
  --anchor-w 60 \
  --mode pointpn \        # 关键：选择 pointpn 模式
  --patch-only \
  --norm-space \
  --adaptive-patch \
  --use-info \
  --anchor-shift \
  --aug-theta \
  --aug-scale \
  --dataset-path '/data/6dto2drefine_realsense_dense' \
  --scene-path '/data/graspnet' \
  --local-data-path '/data/local_data' \
  --hggd-checkpoint './logs/hggd_realsense/model.pt' \
  --description 'pointpn_baseline'
```

## 与 Point-NN 的区别

| 特性 | Point-PN | Point-NN |
|-----|----------|----------|
| 训练流程 | 使用 `train_graspnet_local.py` | 使用 `train_graspnet_local_nn.py` |
| 参数更新 | 端到端训练所有参数 | 仅训练头部，特征提取器冻结 |
| 记忆库 | 不需要 | 需要 |
| 原型回归 | 不支持 | 支持 |

## 常见问题

**Q: Point-PN 和 PointMLP 哪个更好？**
A: Point-PN 参数量更少（3.5x），适合资源受限场景。PointMLP 特征维度更高，可能在大数据集上表现更好。

**Q: 如何从 PointMLP 切换到 Point-PN？**
A: 只需修改 `--mode pointpn` 和 `--embed-dim 48`（原来是 256）。

**Q: Point-PN 支持多 GPU 训练吗？**
A: 完全支持，与其他模式相同。

**Q: 可以加载预训练的 Point-PN 吗？**
A: 当前版本从零开始训练。如需预训练权重，可以在 ModelNet40 上预训练后加载。
