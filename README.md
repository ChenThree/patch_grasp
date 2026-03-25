# PatchGrasp

Robotic grasp detection with unified training infrastructure supporting DETR and Anchor-based architectures.

## Quick Start (YAML Config)

### Training with Config File

```bash
# Single GPU training
python train_yaml.py --config configs/detr_pointmlp.yaml

# Override parameters
python train_yaml.py --config configs/detr.yaml --training.epochs 100 --optimizer.lr 0.0005

# Multi-GPU training
torchrun --nproc_per_node=2 train_yaml.py --config configs/detr.yaml

# Resume from checkpoint
python train_yaml.py --config configs/detr.yaml --training.resume checkpoints/best_model.pth
```

### Available Configs

| Config | Description |
|--------|-------------|
| `configs/detr_pointmlp.yaml` | DETR + PointMLP |
| `configs/anchor_baseline.yaml` | Anchor-based baseline |

---

## Legacy Training (Command-line)

### Point-NN & Point-PN Integration

This repository contains the implementation of robotic grasp detection with Point-NN and Point-PN feature extraction.

## Recent Updates

### Point-PN Integration (Parametric Backbone)

Point-PN is now available as a lightweight backbone option in `PointMultiGraspNet`, with 3.5x fewer parameters than PointMLP.

**Usage:**

```bash
python train.py --mode pointpn --embed-dim 48 ...
```

### Point-NN Integration (Non-parametric)

Point-NN is supported as a non-parametric backbone with optional prototype-based soft regression.

**Usage:**

```bash
# Basic Point-NN
python train.py --mode pointnn --embed-dim 72 ...

# With prototype soft regression
python train_nn.py --mode pointnn ...
```

## Quick Start

### Test All Backbones

```bash
# Test PointMLP (default)
python -c "from models.localgraspnet import PointMultiGraspNet; net = PointMultiGraspNet(k_cls=49, mode='pointmlp', embed_dim=256)"

# Test Point-PN
python test_pointpn_grasp.py

# Test Point-NN
python test_pointnn_grasp.py
```

### Train with Different Backbones

```bash
# 1. PointMLP (default)
python train.py --mode pointmlp --embed-dim 256 ...

# 2. Point-PN (lightweight)
python train.py --mode pointpn --embed-dim 48 ...

# 3. Point-NN (non-parametric)
python train.py --mode pointnn --embed-dim 72 ...
```

## Backbone Comparison

| Backbone     | Mode          | Parameters | Feature Dim | Training Script                                           |
| ------------ | ------------- | ---------- | ----------- | --------------------------------------------------------- |
| PointMLP     | `pointmlp`    | ~107K      | 256         | `train.py`                                 |
| **Point-PN** | **`pointpn`** | **~31K**   | **72**      | **`train.py`**                             |
| Point-NN     | `pointnn`     | ~4K        | 1152        | `train.py` or `train_nn.py` |

## Usage Examples

### Point-PN (in PointMultiGraspNet)

```python
from models.localgraspnet import PointMultiGraspNet

net = PointMultiGraspNet(
    k_cls=49,
    mode='pointpn',      # Select Point-PN backbone
    embed_dim=48,        # Results in 72-dim features
    points=512,
    ...
)
```

### Point-NN (in PointMultiGraspNet)

```python
from models.localgraspnet import PointMultiGraspNet

net = PointMultiGraspNet(
    k_cls=49,
    mode='pointnn',      # Select Point-NN backbone
    embed_dim=72,        # Must be divisible by 6
    points=512,
    ...
)
```

### PointNNMultiGraspNet (with Prototype Soft Regression)

```python
from models.localgraspnet_nn import PointNNMultiGraspNet

net = PointNNMultiGraspNet(
    k_cls=49,
    embed_dim=72,
    points=512,
    memory_bank_size=50000,
    top_k_prototypes=50,
    temperature=0.1
)

# Training: update memory bank
output = net.forward_train(points, update_memory=True)

# Inference: use prototype soft regression
features, pred, offset, theta_cls, theta_offset, width_reg = net(
    points, use_prototype=True
)
```

## File Structure

```
models/
├── pointnn.py                    # Point-NN implementation
├── pointpn.py                    # Point-PN implementation
├── localgraspnet.py              # PointMultiGraspNet (supports pointmlp/pointpn/pointnn)
├── localgraspnet_nn.py           # PointNNMultiGraspNet with prototype soft regression
├── unified_graspnet.py           # Unified architecture with DETR support
├── detr_head.py                  # DETR grasp prediction head
└── fusion_modules.py             # Multi-modal fusion (Hyper-gMLP, Perceiver, Gated)

trainers/                           # Unified training infrastructure
├── __init__.py
├── base_trainer.py               # Abstract base class with DDP support
├── anchor_trainer.py             # Anchor-based training
├── detr_trainer.py               # DETR-style training
└── unified_trainer.py            # Auto-detection trainer

utils/
└── config.py                     # YAML configuration management

configs/                            # Training configurations
├── detr_pointmlp.yaml            # DETR + PointMLP config
└── anchor_baseline.yaml          # Anchor-based config

Training:
├── train_yaml.py                 # Unified YAML-based training (recommended)
├── train.py                      # Legacy: Universal training script
├── train_nn.py                   # Legacy: Training with memory bank
└── train_nn.sh                   # Legacy: Launcher for Point-NN

Tests:
├── test_pointpn_grasp.py         # Point-PN test suite
└── test_pointnn_grasp.py         # Point-NN test suite

Docs:
├── POINTPN_USAGE.md              # Point-PN detailed guide
├── POINTNN_INTEGRATION.md        # Point-NN detailed guide
└── README.md                     # This file
```

## Key Differences

### Point-PN vs Point-NN

| Feature              | Point-PN                  | Point-NN                                                  |
| -------------------- | ------------------------- | --------------------------------------------------------- |
| Training Script      | `train.py` | `train.py` or `train_nn.py` |
| Feature Extractor    | Parametric (trainable)    | Non-parametric (frozen)                                   |
| Memory Bank          | No                        | Optional (for soft regression)                            |
| Prototype Regression | No                        | Optional                                                  |

### When to Use Which?

- **PointMLP**: Default choice, good balance of performance and accuracy
- **Point-PN**: Resource-constrained environments, 3.5x fewer parameters
- **Point-NN**: Few-shot learning, prototype-based approaches

## Citation

If you use Point-NN or Point-PN in your research, please cite:

```bibtex
@article{zhang2023parameter,
  title={Parameter is not all you need: Starting from non-parametric networks for 3d point cloud analysis},
  author={Zhang, Renrui and Wang, Liuhui and Wang, Yali and Gao, Peng and Li, Hongsheng and Shi, Jianbo},
  journal={arXiv preprint arXiv:2303.08134},
  year={2023}
}
```
