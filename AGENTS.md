# PatchGrasp Project Documentation

## Project Overview

PatchGrasp is a deep learning research project for 6-DoF robotic grasp detection using RGB-D images and point cloud data. The project implements a two-stage grasp detection pipeline:

1. **AnchorNet**: A 2D CNN-based network that predicts grasp center heatmaps and anchor-based grasp proposals from RGB-D images
2. **LocalGraspNet**: A point cloud-based network that refines grasp poses from local patches around detected centers

The project is built on top of the GraspNet-1Billion dataset and supports both RealSense and Kinect camera formats.

## Technology Stack

- **Language**: Python 3
- **Deep Learning Framework**: PyTorch with CUDA support
- **3D Processing**: Open3D, MinkowskiEngine, PyTorch3D, Cupoch
- **Computer Vision**: OpenCV, scikit-image, Pillow
- **Scientific Computing**: NumPy (1.23), SciPy
- **Other Key Libraries**:
  - `trimesh==3.6.20` - Mesh processing
  - `open3d==0.17.0` - 3D data processing
  - `e2cnn` - Equivariant CNNs
  - `einops` - Tensor operations
  - `timm` - PyTorch image models
  - `thop` - FLOPs calculation
  - `tensorboardX` - Logging and visualization
  - `numba` - JIT compilation for performance

## Project Structure

```
├── models/                    # Neural network architectures (26 files)
│   ├── anchornet.py          # 2D anchor-based grasp detection network
│   ├── localgraspnet.py      # Local point cloud grasp network
│   ├── graspnet.py           # Baseline GraspNet model
│   ├── resnet.py             # ResNet backbone variants
│   ├── losses.py             # Loss function definitions
│   └── utils.py              # Model utilities
├── dataset/                   # Dataset handling (10 files)
│   ├── graspnet_dataset.py   # GraspNet dataset loader
│   ├── grasp.py              # Grasp data structures
│   ├── evaluation.py         # Evaluation metrics
│   ├── config.py             # Camera configurations
│   └── collision_detector.py # Collision detection
├── customgraspnetAPI/         # Custom GraspNet API (4 files)
│   ├── grasp.py              # Grasp and GraspGroup classes
│   ├── graspnet.py           # GraspNet dataset interface
│   └── graspnet_eval.py      # Evaluation interface
├── pointnet2_ops_lib/         # CUDA extensions for PointNet++
│   └── setup.py              # Build script for CUDA ops
├── Training Scripts
│   ├── train.py      # Main training script
│   ├── train_distill.py    # Knowledge distillation training
│   └── train_utils.py               # Training utilities
├── Testing Scripts
│   ├── test_2d_heuristic_search.py      # Heuristic search testing
│   ├── test_2d_heuristic_search_plus2.py # Enhanced heuristic search
│   ├── test_heatmap.py                  # Heatmap-based testing
│   ├── test_fps.py                      # FPS-based testing
│   ├── test_graspness.py                # Graspness-based testing
│   └── test_oriented.py                 # Orientation-aware testing
├── Demo Scripts
│   ├── demo.py                      # Standard demo
│   ├── demo_heuristic_search.py     # Heuristic search demo
│   └── execute_grasp.py             # Real robot execution
├── Preprocess Scripts
│   ├── util.py                      # General utilities
│   ├── save_fullpc.py               # Full point cloud processing
│   ├── save_local_data_with_patch.py # Local patch data generation
│   ├── generate_target.py           # Target/label generation
│   └── convert_grasps.py            # Grasp format conversion
├── Utility Scripts
│   ├── heuristic_search.py          # Heuristic search algorithms
│   └── dynamic_generate.py          # Dynamic data generation
└── Shell Scripts
    ├── train_local.sh      # Training launcher
    ├── test_*.sh           # Testing launchers
    ├── demo.sh                      # Demo launcher
    └── execute_grasp.sh             # Robot execution launcher
```

## Build and Installation

### Dependencies Installation

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install PointNet++ CUDA operations
cd pointnet2_ops_lib
python setup.py install
```

### Key Requirements

- CUDA-capable GPU required
- PyTorch with CUDA support
- MinkowskiEngine (sparse convolution library)
- PyTorch3D (for point cloud operations)

## Code Style Guidelines

- **Formatter**: YAPF (Yet Another Python Formatter)
- **Column Limit**: 80 characters (see `.style.yapf`)
- **Pre-commit Hooks**: Configured in `.pre-commit-config.yaml`
  - YAPF formatting
  - Trailing whitespace removal
  - YAML validation
  - End-of-file fixing
  - Requirements.txt sorting
  - Prettier for general formatting
  - Docformatter for docstrings

### Running Code Quality Checks

```bash
# Install pre-commit hooks
pre-commit install

# Run on all files
pre-commit run --all-files
```

## Training Commands

### Main Training (train.py)

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --world-size 1 \
  --rank 0 \
  --epochs 10 \
  --batch-size 2 \
  --center-num 256 \
  --lr 1e-2 \
  --camera 'realsense' \
  --adaptive-patch \
  --norm-space \
  --patch-only \
  --mode coordresnet \
  --model-type small \
  --use-fullpc \
  --embed-dim 256 \
  --patch-size 64 \
  --group-num 512 \
  --anchor-num 7 \
  --anchor-k 6 \
  --anchor-z 20 \
  --anchor-w 60 \
  --input-w 640 \
  --input-h 360 \
  --dataset-path '/path/to/dataset' \
  --scene-path '/path/to/graspnet' \
  --fullpc-path '/path/to/fullpc' \
  --local-data-path '/path/to/local_data' \
  --description 'experiment_name'
```

### Key Training Arguments

- `--camera`: Camera type (`realsense` or `kinect`)
- `--mode`: Backbone mode (`coordresnet`, `resnet`, `pointmlp`, etc.)
- `--model-type`: Model size (`small`, `medium`, `large`)
- `--patch-only`: Use only local patches for training
- `--adaptive-patch`: Use adaptive patch grid sizes
- `--norm-space`: Use normalized space for grasp width
- `--center-num`: Number of grasp centers to sample
- `--group-num`: Number of point groups
- `--anchor-num`: Number of anchor boxes
- `--anchor-k`: Number of rotation anchors

## Testing Commands

### Heuristic Search Testing

```bash
CUDA_VISIBLE_DEVICES=0 python test_2d_heuristic_search_plus2.py \
  --center-num 100 \
  --anchor-w 60 \
  --norm-space \
  --adaptive-patch \
  --patch-only \
  --scene-l 160 \
  --scene-r 190 \
  --embed-dim 256 \
  --mode coordresnet \
  --model-type small \
  --checkpoint-path 'path/to/checkpoint' \
  --dump-dir 'pred/test' \
  --dataset-path '/path/to/dataset' \
  --scene-path '/path/to/graspnet'
```

### Standard Testing

```bash
CUDA_VISIBLE_DEVICES=0 python test_graspness.py \
  --center-num 192 \
  --anchor-num 7 \
  --anchor-w 80 \
  --scene-l 100 \
  --scene-r 130 \
  --checkpoint-path 'path/to/checkpoint' \
  --dump-dir 'pred/test'
```

## Demo Commands

### Standard Demo

```bash
bash demo.sh
# Or directly:
CUDA_VISIBLE_DEVICES=0 python demo.py \
  --center-num 48 \
  --adaptive-patch \
  --embed-dim 256 \
  --checkpoint 'path/to/checkpoint' \
  --rgb-path './images/demo_rgb1.png' \
  --depth-path './images/demo_depth1.png'
```

### Heuristic Search Demo

```bash
bash demo_heuristic_search.sh
```

## Dataset Configuration

The project uses GraspNet-1Billion dataset with the following structure:

- **Camera Types**: RealSense (default) or Kinect
- **RealSense Intrinsics**: `[[927.17, 0, 651.32], [0, 927.37, 349.62], [0, 0, 1]]`
- **Kinect Intrinsics**: `[[631.55, 0, 638.43], [0, 631.21, 366.50], [0, 0, 1]]`
- **Input Resolution**: 640x360 (resized from 1280x720)

### Required Data Paths

Configure these paths in shell scripts:

- `--dataset-path`: 6D to 2D refined labels
- `--scene-path`: Original GraspNet scenes
- `--fullpc-path`: Full point clouds
- `--gtdepth-path`: Ground truth depth maps
- `--local-data-path`: Preprocessed local patch data

## Model Architectures

### AnchorNet (2D Network)

- Backbone: ResNet variants (18, 34, 50)
- Input: RGB-D images (4 channels)
- Output: Grasp center heatmap, classification mask, regression offsets
- Key Classes: `AnchorGraspNet`, `Backbone`, `convolution`, `trconvolution`

### LocalGraspNet (3D Network)

- Backbone: PointMLP, PointNet++, or MinkowskiFCNN
- Input: Local point cloud patches
- Output: Grasp pose (rotation, width, depth)
- Key Classes: `PointMultiGraspNet`, `PatchMultiGraspNet`

## Testing Strategy

The project does not use traditional unit tests. Instead, it relies on:

1. **Evaluation on GraspNet Dataset**:

   - Scene split: Training (0-100), Validation (100-130/160), Testing (130-190)
   - Metrics: AP (Average Precision), Grasp Coverage, Collision Rate

2. **Validation During Training**:

   - Validation scenes are evaluated at each epoch
   - Metrics: Accuracy, Coverage, Multi-classification loss

3. **Demo Scripts**:
   - Visual validation on sample images
   - Real robot testing via `execute_grasp.py`

## Key File References

| File                    | Purpose                                            |
| ----------------------- | -------------------------------------------------- |
| `dataset/config.py`     | Camera intrinsics and configuration                |
| `dataset/grasp.py`      | Grasp data structures (GraspGroup, RectGraspGroup) |
| `dataset/evaluation.py` | Evaluation metrics and post-processing             |
| `models/losses.py`      | Loss functions for training                        |
| `train_utils.py`        | Common training utilities and argument parsing     |
| `util.py`               | 6D/2D conversion utilities                         |

## Development Workflow

1. **Data Preparation**: Run `preprocess/save_local_data_with_patch.py` to generate local patch data
2. **Training**: Use `train_local.sh` with appropriate hyperparameters
3. **Evaluation**: Run test scripts to evaluate on validation/test scenes
4. **Demo**: Test on sample images using `demo.sh`
5. **Deployment**: Use `execute_grasp.py` for real robot experiments

## Agent Guidelines (Safe Development)

本项目遵循 `safe-init` skill 的安全开发规范。Kimi 在修改代码时必须遵守：

### 语言偏好

| 场景                         | 语言 | 说明                       |
| ---------------------------- | ---- | -------------------------- |
| **与用户交流、规划、回复**   | 中文 | 方便用户理解，默认使用中文 |
| **代码注释、文档、变量命名** | 英文 | 保持代码国际化标准         |

### 绝对禁止

- ❌ **不要擅自修改未授权的文件** - 只修改明确要求的文件，不"顺便"修改相关文件
- ❌ **不要自动执行 git 提交** - 必须等待用户明确说"提交"或"commit"
- ❌ **不要自动执行 git push** - 必须等待用户明确指示
- ❌ **不要擅自执行 `git checkout`** - 会丢弃工作区修改，必须先确认用户意图
- ❌ **不要删除模型文件** (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`)
- ❌ **不要擅自杀掉 GPU 进程** 或清空 GPU 内存

### 必须遵守的流程

1. **修改前确认** - 修改 >3 个文件或核心模块前，先展示计划并等待确认
2. **git 提交流程** - 展示 `git diff --stat` → 询问确认 → 执行提交 → 询问是否 push
3. **代码备份** - 修改前自动备份文件（`file.py.bak.时间戳`）
4. **批量操作** - 重构/删除代码前，先说明影响范围并等待确认

### 危险操作确认

以下操作必须先展示影响并明确询问：

- `git checkout -- .`、`git restore .` - 会丢弃所有未提交修改
- `git reset --hard`、`git clean -fd` - 强制重置/清理
- `git push -f` - 强制推送

详见：`~/.kimi/skills/safe-init/SKILL.md`

---

## Security Considerations

- No network services or APIs exposed
- No sensitive credentials in codebase
- CUDA operations require appropriate GPU drivers
- Robot execution scripts (`execute_grasp.py`) interface with physical hardware - use with caution

## Common Issues

1. **CUDA Out of Memory**: Reduce `--batch-size`, `--center-num`, or `--group-num`
2. **MinkowskiEngine Installation**: Requires specific PyTorch and CUDA versions
3. **Data Path Errors**: Ensure all dataset paths are absolute and accessible
4. **Pre-commit Failures**: Run `pre-commit run --all-files` to auto-fix formatting
