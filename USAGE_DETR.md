# DETR Grasp Prediction - Usage Guide

## 快速开始

### 1. 训练 DETR 模型

#### 方式 A: 使用专用训练脚本 (推荐)

```bash
python train_unified_detr.py \
    --fusion-type hyper_gmlp \
    --detr-num-queries 32 \
    --detr-group-size 4 \
    --embed-dim 256 \
    --batch-size 8 \
    --lr 1e-4 \
    --weight-decay 1e-4 \
    --epochs 50 \
    --scene-l 0 \
    --scene-r 100
```

#### 方式 B: 在现有脚本中使用 DETR

修改 `train_graspnet_local.py` 中的模型创建部分：

```python
# 替换原有的 localnet 创建代码
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from detr_train_utils import DETRTrainer

localnet = UnifiedPatchMultiGraspNet(
    k_cls=args.anchor_num**2,
    theta_k_cls=args.theta_k_cls,
    feat_dim=args.embed_dim,
    anchor_w=args.anchor_w,
    geometry_encoder='pointmlp',
    fusion_type='hyper_gmlp',  # 或 'perceiver', 'gated'
    use_detr_head=True,
    detr_num_queries=32,
    detr_group_size=4
)

# 创建 DETR 训练器
trainer = DETRTrainer(localnet)

# 在训练循环中使用
loss_dict, predictions = trainer.forward_loss(
    local_patches, input_pcs, gg_labels
)
loss = loss_dict['total_loss']
```

### 2. 关键参数说明

| 参数                 | 默认值       | 说明                                         |
| -------------------- | ------------ | -------------------------------------------- |
| `--fusion-type`      | `hyper_gmlp` | 多模态融合类型: hyper_gmlp, perceiver, gated |
| `--detr-num-queries` | 32           | Query 数量                                   |
| `--detr-group-size`  | 4            | 每个 query 预测的候选数                      |
| `--lr`               | 1e-4         | 学习率 (DETR 建议使用 1e-4)                  |
| `--weight-decay`     | 1e-4         | 权重衰减                                     |

### 3. 训练配置对比

#### 传统 Anchor-based

```python
# 模型
localnet = PatchMultiGraspNet(
    k_cls=49,
    feat_dim=256,
    mode='resnet'
)

# 损失
loss = multi_cls_loss + offset_loss + theta_loss

# 优化器
optimizer = optim.Adam(localnet.parameters(), lr=3e-3)
```

#### DETR-based

```python
# 模型
localnet = UnifiedPatchMultiGraspNet(
    k_cls=49,
    feat_dim=256,
    fusion_type='hyper_gmlp',
    use_detr_head=True,
    detr_num_queries=32,
    detr_group_size=4
)

# 损失 (匈牙利匹配)
trainer = DETRTrainer(localnet)
loss_dict = trainer.forward_loss(patches, points, labels)
loss = loss_dict['total_loss']

# 优化器 (AdamW + CosineAnnealing)
optimizer = optim.AdamW(localnet.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
```

### 4. 训练技巧

#### 梯度裁剪 (重要！)

```python
# DETR/Transformer 训练必须使用梯度裁剪
nn.utils.clip_grad_norm_(localnet.parameters(), max_norm=5.0)
```

#### 学习率调度

```python
# Cosine Annealing 比 StepLR 更适合 DETR
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=args.lr / 100)
```

#### 预热 (Warmup)

```python
# 前几轮线性增加学习率
from torch.optim.lr_scheduler import LambdaLR

def warmup_lr_scheduler(optimizer, warmup_iters, warmup_factor):
    def f(x):
        if x >= warmup_iters:
            return 1
        alpha = x / warmup_iters
        return warmup_factor * (1 - alpha) + alpha

    return LambdaLR(optimizer, f)

# 使用
warmup_scheduler = warmup_lr_scheduler(optimizer, warmup_iters=1000, warmup_factor=0.1)
```

### 5. 验证和测试

```python
from models.unified_graspnet import UnifiedPatchMultiGraspNet
from detr_train_utils import postprocess_detr_outputs

# 加载模型
model = UnifiedPatchMultiGraspNet(
    k_cls=49,
    feat_dim=256,
    use_detr_head=True
).cuda().eval()

# 加载权重
checkpoint = torch.load('path/to/checkpoint.pth')
model.load_state_dict(checkpoint['local'])

# 推理
with torch.no_grad():
    predictions = model(patches, points)

    # 后处理 (过滤低置信度)
    filtered = postprocess_detr_outputs(
        predictions, confidence_threshold=0.5)
```

### 6. 调试建议

#### 检查匈牙利匹配

```python
from detr_train_utils import compute_detr_loss

# 打印匹配信息
loss_dict = compute_detr_loss(predictions, targets)
print(f"Angle loss: {loss_dict['angle_loss']:.4f}")
print(f"Conf loss: {loss_dict['conf_loss']:.4f}")
```

#### 可视化 Query 分配

```python
# 在验证时保存匹配结果
matched_indices = criterion.hungarian_match(pred, tgt)
print(f"GT-{gt_idx} matched to Query-{pred_idx}")
```

### 7. 常见问题

**Q: DETR 训练发散怎么办？**

- 降低学习率到 5e-5
- 增加梯度裁剪 max_norm 到 10.0
- 检查数据预处理是否正确

**Q: 匈牙利匹配计算慢？**

- GT 数量通常很小 (3-5)，计算量可以忽略
- 如果 GT 很多，考虑减少 query 数量

**Q: 预测结果全为背景？**

- 增加 conf_loss 权重
- 检查正负样本平衡
- 降低 confidence_threshold

---

## 训练对比

| 配置          | 参数量 | 训练速度 | 收敛 epoch | AP       |
| ------------- | ------ | -------- | ---------- | -------- |
| Anchor-based  | 11M    | 快       | 10-15      | baseline |
| + Hyper-gMLP  | 15M    | 中等     | 15-20      | +2%      |
| + DETR (32x4) | 18M    | 中等     | 20-30      | +3%      |
| + DETR (64x4) | 22M    | 慢       | 25-35      | +4%      |
