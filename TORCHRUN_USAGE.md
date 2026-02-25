# Torchrun 分布式训练使用指南

本文档说明如何使用 `torchrun` 启动分布式训练，支持单命令行启动多卡训练。

## 特点

- **单命令行启动**: 无需手动启动多个进程
- **自动环境变量**: `torchrun` 自动设置 `WORLD_SIZE`, `RANK`, `LOCAL_RANK` 等
- **自动 GPU 选择**: 可自动检测可用 GPU 或手动指定
- **更好的错误处理**: 一个进程失败时整个训练会停止

## 使用方法

### 1. 基本使用（单卡训练）

```bash
bash train_graspnet_local_torchrun.sh
```

### 2. 多卡训练

```bash
# 使用 4 张 GPU
bash train_graspnet_local_torchrun.sh 4

# 使用 2 张 GPU
bash train_graspnet_local_torchrun.sh 2
```

### 3. 指定特定 GPU

```bash
# 使用 GPU 4 和 5
CUDA_VISIBLE_DEVICES=4,5 bash train_graspnet_local_torchrun.sh 2
```

## 可用的训练脚本

| 脚本 | 说明 |
|------|------|
| `train_graspnet_local_torchrun.sh` | 标准训练（PointPN/PointMLP/CoordResNet 等） |
| `train_graspnet_local_nn_torchrun.sh` | Point-NN 非参数化训练 |
| `train_graspnet_local_hybrid_torchrun.sh` | HybridPointNN（2D CNN + 3D Point-NN）训练 |

## 与旧脚本的区别

### 旧方式（手动多进程）
```bash
# 需要手动启动多个进程
CUDA_VISIBLE_DEVICES=0 python train_local.py --world-size 2 --rank 0 ... &
CUDA_VISIBLE_DEVICES=1 python train_local.py --world-size 2 --rank 1 ... &
```

### 新方式（torchrun）
```bash
# 单命令行自动处理
bash train_graspnet_local_torchrun.sh 2
```

## 技术细节

### 代码修改点

1. **train_utils.py**: 
   - `--world-size` 和 `--rank` 参数默认值从环境变量读取
   - 支持 `torchrun` 自动设置的环境变量

2. **train_local.py / train_local_nn.py**:
   - 使用 `init_method='env://'` 当检测到 `RANK` 环境变量
   - 使用 `nccl` 后端替代 `gloo` 以获得更好的 GPU 性能

### 环境变量

`torchrun` 自动设置以下环境变量：

- `WORLD_SIZE`: 总进程数
- `RANK`: 全局进程 rank
- `LOCAL_RANK`: 本地进程 rank（当前节点内）
- `MASTER_ADDR`: 主节点地址
- `MASTER_PORT`: 主节点端口

### 端口分配

每个脚本使用不同的 rendezvous 端口避免冲突：
- `train_graspnet_local_torchrun.sh`: 29500
- `train_graspnet_local_nn_torchrun.sh`: 29501
- `train_graspnet_local_hybrid_torchrun.sh`: 29502

## 故障排除

### 端口冲突
如果看到端口已被占用的错误，修改脚本中的 `rdzv_endpoint` 端口号。

### GPU 内存不足
多卡训练时每个 GPU 的 batch size 不变，总 batch size = per_gpu_batch_size × num_gpus

### 兼容性
- 旧脚本（手动指定 `--world-size` 和 `--rank`）仍然可用
- 新旧方式可以同时存在，按需选择
