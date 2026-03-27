# PatchGrasp 使用指南

本文档介绍如何使用 PatchGrasp 进行训练，包括 Shell 脚本训练、分布式训练、不同 Backbone 和 DETR 的使用。

## 快速开始

### 单卡训练

```bash
# 默认训练：PatchGraspNet（2D 网络，使用 patch 输入）
bash train.sh

# PointCloud 版本（使用点云输入）
bash train_pc.sh

# 或者直接在命令行指定参数
python train.py \
    --mode pointmlp \
    --embed-dim 256 \
    --batch-size 8 \
    --lr 1e-3 \
    --epochs 20 \
    --dataset-path '/path/to/dataset'
```

### 多卡分布式训练（推荐）

```bash
# 使用 torchrun 启动，自动处理多进程
# 使用 4 张 GPU
bash train_pc_torchrun.sh 4

# 使用 2 张 GPU
bash train_pc_torchrun.sh 2

# 指定特定 GPU
CUDA_VISIBLE_DEVICES=4,5 bash train_pc_torchrun.sh 2
```

### 可用的训练脚本

| 脚本                                           | 说明                                                |
| ---------------------------------------------- | --------------------------------------------------- |
| `train.sh` / `train_torchrun.sh`               | **默认**：PatchGraspNet（2D 网络，使用 patch 输入） |
| `train_pc.sh` / `train_pc_torchrun.sh`         | PointCloud 版本（使用点云输入）                     |
| `train_nn.sh` / `train_nn_torchrun.sh`         | Point-NN 非参数化训练                               |
| `train_hybrid.sh` / `train_hybrid_torchrun.sh` | HybridPointNN（2D CNN + 3D Point-NN）训练           |
| `train_distill.sh`                             | 知识蒸馏训练                                        |

### 训练脚本自动保存

Shell 脚本会自动保存到 log 文件夹，方便复现实验：

```
logs/240101_120000_graspnet_xxx/
├── commandline_args.json    # 保存的参数
├── train_pc.sh              # 保存的训练脚本 ✓
├── epoch_0_acc_...
└── events.out.tfevents...
```

## 分布式训练

### Torchrun 特点

- **单命令行启动**: 无需手动启动多个进程
- **自动环境变量**: `torchrun` 自动设置 `WORLD_SIZE`, `RANK`, `LOCAL_RANK` 等
- **自动 GPU 选择**: 可自动检测可用 GPU 或手动指定
- **更好的错误处理**: 一个进程失败时整个训练会停止

### 与旧方式对比

**旧方式（手动多进程）:**

```bash
# 需要手动启动多个进程
CUDA_VISIBLE_DEVICES=0 python train.py --world-size 2 --rank 0 ... &
CUDA_VISIBLE_DEVICES=1 python train.py --world-size 2 --rank 1 ... &
```

**新方式（torchrun）:**

```bash
# 单命令行自动处理
bash train_pc_torchrun.sh 2
```

### 环境变量

`torchrun` 自动设置：

- `WORLD_SIZE`: 总进程数
- `RANK`: 全局进程 rank
- `LOCAL_RANK`: 本地进程 rank（当前节点内）
- `MASTER_ADDR`: 主节点地址
- `MASTER_PORT`: 主节点端口

### 端口分配

脚本使用随机端口（`MASTER_PORT=$((10000 + RANDOM % 50000))`）避免冲突。

如需指定特定端口：

```bash
export MASTER_PORT=29500
bash train_torchrun.sh 2
```

## Backbone 选择

### PointMLP（默认）

```python
from models.localgraspnet import PointMultiGraspNet

net = PointMultiGraspNet(
    k_cls=49,
    mode='pointmlp',      # 默认
    embed_dim=256,        # 推荐 256
    points=512
)
```

**训练:**

```bash
python train.py --mode pointmlp --embed-dim 256 ...
```

### Point-PN（轻量级）

参数量比 PointMLP 少 3.5 倍（~31K vs ~107K）。

```python
net = PointMultiGraspNet(
    k_cls=49,
    mode='pointpn',       # 选择 Point-PN
    embed_dim=48,         # 推荐 48（实际特征维度 72）
    points=512
)
```

**训练:**

```bash
python train.py --mode pointpn --embed-dim 48 ...
```

**嵌入维度说明:**

| 设置值 | 实际嵌入维度 | 最终特征维度 |
| ------ | ------------ | ------------ |
| 48     | 9            | 72           |
| 96     | 18           | 144          |
| 192    | 36           | 288          |

**建议**: 使用 48 或 96 作为起始值。

### Point-NN（非参数化）

参数量最少（~4K），支持原型软回归。

```python
# 基础版本
net = PointMultiGraspNet(
    k_cls=49,
    mode='pointnn',
    embed_dim=72,
    points=512
)

# 完整版本（含原型软回归）
from models.localgraspnet_nn import PointNNMultiGraspNet

net = PointNNMultiGraspNet(
    k_cls=49,
    embed_dim=72,
    points=512,
    memory_bank_size=50000,
    top_k_prototypes=50,
    temperature=0.1
)
```

**训练:**

```bash
# 基础版本
python train.py --mode pointnn --embed-dim 72 ...

# 完整版本（含记忆库）
python train_nn.py --mode pointnn ...
```

### Backbone 对比

| Backbone | 参数量 | 特征维度 | 训练脚本      | 适用场景 |
| -------- | ------ | -------- | ------------- | -------- |
| PointMLP | ~107K  | 256      | `train.py`    | 通用     |
| Point-PN | ~31K   | 72       | `train.py`    | 资源受限 |
| Point-NN | ~4K    | 1152     | `train_nn.py` | 原型学习 |

### Point-PN vs Point-NN 区别

| 特性     | Point-PN           | Point-NN                   |
| -------- | ------------------ | -------------------------- |
| 训练流程 | 使用 `train.py`    | 使用 `train_nn.py`         |
| 参数更新 | 端到端训练所有参数 | 仅训练头部，特征提取器冻结 |
| 记忆库   | 不需要             | 需要                       |
| 原型回归 | 不支持             | 支持                       |

## DETR 训练

### 命令行方式

```bash
python train_unified.py \
    --fusion-type hyper_gmlp \
    --detr-num-queries 32 \
    --detr-group-size 4 \
    --lr 1e-4 \
    --weight-decay 1e-4
```

### 在现有脚本中使用 DETR

修改模型创建部分：

```python
from models.unified_graspnet import UnifiedPatchMultiGraspNet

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
```

### DETR 关键参数

| 参数           | 默认值     | 说明                         |
| -------------- | ---------- | ---------------------------- |
| `num_queries`  | 32         | Query 数量                   |
| `group_size`   | 4          | 每个 query 预测的候选数      |
| `fusion_type`  | hyper_gmlp | hyper_gmlp, perceiver, gated |
| `lr`           | 1e-4       | 学习率（DETR 建议使用 1e-4） |
| `weight_decay` | 1e-4       | 权重衰减                     |

### DETR 训练技巧

**必须使用梯度裁剪：**

```python
nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
```

**推荐学习率调度：**

```python
# Cosine Annealing
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=args.lr/100)
```

**预热（Warmup）：**

```python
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

### DETR 验证和测试

```python
from models.unified_graspnet import UnifiedPatchMultiGraspNet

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
```

### DETR 训练对比

| 配置          | 参数量 | 训练速度 | 收敛 epoch | AP       |
| ------------- | ------ | -------- | ---------- | -------- |
| Anchor-based  | 11M    | 快       | 10-15      | baseline |
| + Hyper-gMLP  | 15M    | 中等     | 15-20      | +2%      |
| + DETR (32x4) | 18M    | 中等     | 20-30      | +3%      |
| + DETR (64x4) | 22M    | 慢       | 25-35      | +4%      |

## 完整示例

### Point-PN + 分布式训练

```bash
#!/bin/bash
# 4 卡训练 Point-PN

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
    --nproc_per_node=4 \
    --rdzv_endpoint=localhost:29500 \
    train.py \
    --mode pointpn \
    --embed-dim 48 \
    --batch-size 2 \
    --epochs 20
```

或使用现有脚本：

```bash
bash train_pc_torchrun.sh 4
```

### DETR 训练

```bash
#!/bin/bash
# 单卡 DETR 训练

python train_unified.py \
    --fusion-type hyper_gmlp \
    --detr-num-queries 32 \
    --detr-group-size 4 \
    --epochs 50 \
    --batch-size 8 \
    --lr 1e-4 \
    --weight-decay 1e-4
```

## 故障排除

### 端口冲突

如果看到端口已被占用的错误：

```bash
# 修改脚本中的 rdzv_endpoint 端口号
# 或设置环境变量
export MASTER_PORT=29503
```

### GPU 内存不足

多卡训练时每个 GPU 的 batch size 不变：

```
总 batch size = per_gpu_batch_size × num_gpus
```

### DETR 训练发散

- 降低学习率到 5e-5
- 增加梯度裁剪 max_norm 到 10.0
- 检查数据预处理是否正确

### 匈牙利匹配计算慢

- GT 数量通常很小 (3-5)，计算量可以忽略
- 如果 GT 很多，考虑减少 query 数量

### 预测结果全为背景

- 增加 conf_loss 权重
- 检查正负样本平衡
- 降低 confidence_threshold
