#!/bin/bash
# Training script for Point-NN based grasp network with prototype-based soft regression
# Usage: bash train_nn.sh

# NCCL environment variables (optional, for avoiding conflicts)
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

# ========================================
# Configuration
# ========================================
DESCRIPTION='pointnn_realsense'
CAMERA='realsense'
GPUS=3
WORLD_SIZE=1
RANK=0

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
HGGD_CHECKPOINT='./checkpoints/graspnet_hggd_realsense'
CHECKPOINT=''

# ========================================
# Training Hyperparameters
# ========================================
EPOCHS=10
SCENE_L=0
SCENE_R=100
SAVE_FREQ=1
SCENE_INTERVAL=1
VIEW_INTERVAL=1
BATCH_SIZE=4
CENTER_NUM=128
STEP_CNT=2
LR=3e-3
GROUP_NUM=512
ANCHOR_NUM=7
ANCHOR_K=6
ANCHOR_Z=20
ANCHOR_W=60
EMBED_DIM=128
PATCH_SIZE=64
ALL_POINTS_NUM=25600
LOCAL_GRASP_NUM=500
GRASP_COUNT=5000
INPUT_W=640
INPUT_H=360
NUM_WORKERS=4
NOISE=0

# ========================================
# Point-NN Specific
# ========================================
MEMORY_BANK_SIZE=50000
TOP_K_PROTOTYPES=64
PROTOTYPE_TEMP=0.1

# ========================================
# Network Configuration
# ========================================
MODE='pointnn'
MODEL_TYPE='small'
OPTIM='adamw'
HGGD_MODE='50'

# ========================================
# Training Modes (true/false)
# ========================================
PATCH_ONLY=false
USE_PATCHPC=true
ADAPTIVE_PATCH=true
NORM_SPACE=true
USE_INFO=true
ANCHOR_SHIFT=true
USE_MLP_HEADS=true

# ========================================
# Build Command
# ========================================
cmd="CUDA_VISIBLE_DEVICES=${GPUS} python train_nn.py \
  --world-size ${WORLD_SIZE} \
  --rank ${RANK} \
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
  --memory-bank-size ${MEMORY_BANK_SIZE} \
  --top-k-prototypes ${TOP_K_PROTOTYPES} \
  --prototype-temp ${PROTOTYPE_TEMP} \
  --mode ${MODE} \
  --model-type ${MODEL_TYPE} \
  --optim ${OPTIM} \
  --hggd-mode ${HGGD_MODE} \
  --scene-l ${SCENE_L} \
  --scene-r ${SCENE_R} \
  --camera ${CAMERA} \
  --dataset-path ${DATASET_PATH} \
  --scene-path ${SCENE_PATH} \
  --fullpc-path ${FULLPC_PATH} \
  --gtdepth-path ${GTDEPTH_PATH} \
  --local-data-path ${LOCAL_DATA_PATH} \
  --description ${DESCRIPTION} \
  --hggd-checkpoint ${HGGD_CHECKPOINT}"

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

if [ "$USE_MLP_HEADS" = true ]; then
  cmd="${cmd} --use-mlp-heads"
fi

cmd="${cmd} --shell-script \"$0\""

echo "========================================="
echo "Training Configuration"
echo "========================================="
echo "Description: ${DESCRIPTION}"
echo "Mode: ${MODE}"
echo "Camera: ${CAMERA}"
echo "GPUs: ${GPUS}"
echo "World Size: ${WORLD_SIZE}"
echo "Rank: ${RANK}"
echo "Epochs: ${EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Learning Rate: ${LR}"
echo "Memory Bank Size: ${MEMORY_BANK_SIZE}"
echo "========================================="
echo ""
echo "Running command:"
echo ${cmd}
echo ""
eval ${cmd}
