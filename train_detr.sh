#!/bin/bash
# DETR training script for single GPU training
# Usage: bash train_detr.sh

# NCCL environment variables (optional, for avoiding conflicts)
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

# ========================================
# Configuration
# ========================================
DESCRIPTION='detr_coordresnet_realsense'
CAMERA='realsense'
GPUS=0

# ========================================
# Dataset Paths
# ========================================
DATASET_PATH='/data/grasp_group/6dto2drefine_realsense'
SCENE_PATH='/ssd1/grasp_group/graspnet'
FULLPC_PATH='/data/grasp_group/graspnet_fullpc'
GTDEPTH_PATH='/data/grasp_group/graspnet_fullpc_singleview_realsense'
LOCAL_DATA_PATH='/ssd2/grasp_group/local_realsense_adapt_obj_0.02-rand0.1_512x64'

# ========================================
# Model Checkpoint
# ========================================
# HGGD checkpoint for 2D grasp detection
HGGD_CHECKPOINT='./checkpoints/graspnet_hggd_realsense'
# Pretrained checkpoint (optional, for resuming or fine-tuning)
CHECKPOINT=''

# ========================================
# Training Hyperparameters
# ========================================
EPOCHS=2
SCENE_L=0
SCENE_R=10
SAVE_FREQ=1
SCENE_INTERVAL=1
VIEW_INTERVAL=10
BATCH_SIZE=4
CENTER_NUM=16
STEP_CNT=2
LR=1e-3
GROUP_NUM=512
ANCHOR_NUM=7
ANCHOR_K=6
ANCHOR_Z=20
ANCHOR_W=60
EMBED_DIM=256
PATCH_SIZE=64
ALL_POINTS_NUM=25600
LOCAL_GRASP_NUM=500
GRASP_COUNT=5000
INPUT_W=640
INPUT_H=360
NUM_WORKERS=4
NOISE=0

# ========================================
# Network Configuration
# ========================================
MODE='coordresnet'  # 'coordresnet' for visual-only, 'pointmlp' for geometry-only
MODEL_TYPE='small'
OPTIM='adamw'
HGGD_MODE='50'
FUSION_TYPE='none'  # 'none' for single-stream, or 'hyper_gmlp'/'perceiver'/'gated'

# ========================================
# DETR Configuration
# ========================================
USE_DETR=true
DETR_NUM_QUERIES=32
DETR_GROUP_SIZE=4
WEIGHT_DECAY=1e-4

# ========================================
# Training Modes (true/false)
# ========================================
PATCH_ONLY=true
USE_PATCHPC=false
ADAPTIVE_PATCH=true
NORM_SPACE=true
USE_INFO=false
ANCHOR_SHIFT=false

# ========================================
# Build Command
# ========================================
cmd="CUDA_VISIBLE_DEVICES=${GPUS} python train_unified_detr.py \
  --world-size 1 \
  --rank 0 \
  --alpha 0.02 \
  --epochs ${EPOCHS} \
  --save-freq ${SAVE_FREQ} \
  --scene-interval ${SCENE_INTERVAL} \
  --view-interval ${VIEW_INTERVAL} \
  --batch-size ${BATCH_SIZE} \
  --center-num ${CENTER_NUM} \
  --step-cnt ${STEP_CNT} \
  --lr ${LR} \
  --group-num ${GROUP_NUM} \
  --anchor-num ${ANCHOR_NUM} \
  --anchor-k ${ANCHOR_K} \
  --anchor-z ${ANCHOR_Z} \
  --anchor-w ${ANCHOR_W} \
  --embed-dim ${EMBED_DIM} \
  --patch-size ${PATCH_SIZE} \
  --all-points-num ${ALL_POINTS_NUM} \
  --local-grasp-num ${LOCAL_GRASP_NUM} \
  --grasp-count ${GRASP_COUNT} \
  --input-w ${INPUT_W} \
  --input-h ${INPUT_H} \
  --num-workers ${NUM_WORKERS} \
  --noise ${NOISE} \
  --mode ${MODE} \
  --model-type ${MODEL_TYPE} \
  --optim ${OPTIM} \
  --hggd-mode ${HGGD_MODE} \
  --fusion-type ${FUSION_TYPE} \
  --scene-l ${SCENE_L} \
  --scene-r ${SCENE_R} \
  --camera ${CAMERA} \
  --dataset-path ${DATASET_PATH} \
  --scene-path ${SCENE_PATH} \
  --fullpc-path ${FULLPC_PATH} \
  --gtdepth-path ${GTDEPTH_PATH} \
  --local-data-path ${LOCAL_DATA_PATH} \
  --description ${DESCRIPTION} \
  --hggd-checkpoint ${HGGD_CHECKPOINT} \
  --detr-num-queries ${DETR_NUM_QUERIES} \
  --detr-group-size ${DETR_GROUP_SIZE} \
  --weight-decay ${WEIGHT_DECAY}"

# Add optional checkpoint if specified
if [ -n "$CHECKPOINT" ]; then
  cmd="${cmd} --checkpoint ${CHECKPOINT}"
fi

# Add boolean flags
if [ "$PATCH_ONLY" = true ]; then
  cmd="${cmd} --patch-only"
fi

if [ "$USE_PATCHPC" = true ]; then
  cmd="${cmd} --use-patchpc"
fi

if [ "$ADAPTIVE_PATCH" = true ]; then
  cmd="${cmd} --adaptive-patch"
fi

if [ "$NORM_SPACE" = true ]; then
  cmd="${cmd} --norm-space"
fi

if [ "$USE_INFO" = true ]; then
  cmd="${cmd} --use-info"
fi

if [ "$ANCHOR_SHIFT" = true ]; then
  cmd="${cmd} --anchor-shift"
fi

if [ "$USE_DETR" = true ]; then
  cmd="${cmd} --use-detr"
fi

cmd="${cmd} --shell-script \"$0\""

echo "========================================="
echo "DETR Training Configuration"
echo "========================================="
echo "Description: ${DESCRIPTION}"
echo "Mode: ${MODE}"
echo "Fusion Type: ${FUSION_TYPE}"
echo "Camera: ${CAMERA}"
echo "GPUs: ${GPUS}"
echo "Epochs: ${EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Center Num: ${CENTER_NUM}"
echo "Learning Rate: ${LR}"
echo "DETR Queries: ${DETR_NUM_QUERIES}"
echo "DETR Group Size: ${DETR_GROUP_SIZE}"
echo "========================================="
echo ""
echo "Running command:"
echo ${cmd}
echo ""
eval ${cmd}
