#!/bin/bash
# Training script for knowledge distillation
# Usage: bash train_distill.sh

# NCCL environment variables (optional, for avoiding conflicts)
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo

# ========================================
# Configuration
# ========================================
DESCRIPTION='graspnet_patch_fitnet_realsense'
CAMERA='realsense'
GPUS=0

# ========================================
# Dataset Paths
# ========================================
DATASET_PATH='/data/grasp_group/6dto2drefine_realsense_dense'
SCENE_PATH='/ssd1/grasp_group/graspnet'
FULLPC_PATH='/data/grasp_group/graspnet_fullpc'
GTDEPTH_PATH='/data/grasp_group/graspnet_fullpc_singleview_realsense'
LOCAL_DATA_PATH='/ssd2/grasp_group/local_data_realsense_random_sig64x0.5_0.06-0.12_25600x256x512_patch64_half'

# ========================================
# Model Checkpoint
# ========================================
HGGD_CHECKPOINT='./checkpoints/graspnet_hggd_realsense'
CHECKPOINT='./logs/231206_031135_graspnet_patch_gt_realsense/epoch_11_acc_0.974_cover_0.802'

# ========================================
# Training Hyperparameters
# ========================================
EPOCHS=12
SCENE_L=0
SCENE_R=100
SAVE_FREQ=1
BATCH_SIZE=4
CENTER_NUM=256
STEP_CNT=2
LR=1e-2
GROUP_NUM=512
ANCHOR_NUM=7
ANCHOR_K=6
ANCHOR_Z=20
ANCHOR_W=80
ANCHOR_W_HGGD=75
GRID_SIZE=12
MIN_DIS=12
PATCH_SIZE=64
ALL_POINTS_NUM=25600
LOCAL_GRASP_NUM=500
GRASP_COUNT=5000
INPUT_W=640
INPUT_H=360
NUM_WORKERS=6
NOISE=0

# ========================================
# Network Configuration
# ========================================
MODE='minfcnn'
OPTIM='adamw'

# ========================================
# Distillation Settings (true/false)
# ========================================
USE_FITNET=true
FITNET_COEF=100
PATCH_ONLY=true
USE_FULLPC=true

# ========================================
# Build Command
# ========================================
cmd="CUDA_VISIBLE_DEVICES=${GPUS} python train_distill.py \
  --world-size 1 \
  --rank 0 \
  --alpha 0.02 \
  --epochs ${EPOCHS} \
  --save-freq ${SAVE_FREQ} \
  --batch-size ${BATCH_SIZE} \
  --center-num ${CENTER_NUM} \
  --step-cnt ${STEP_CNT} \
  --lr ${LR} \
  --group-num ${GROUP_NUM} \
  --anchor-num ${ANCHOR_NUM} \
  --anchor-k ${ANCHOR_K} \
  --anchor-z ${ANCHOR_Z} \
  --anchor-w ${ANCHOR_W} \
  --anchor-w-hggd ${ANCHOR_W_HGGD} \
  --grid-size ${GRID_SIZE} \
  --min-dis ${MIN_DIS} \
  --patch-size ${PATCH_SIZE} \
  --all-points-num ${ALL_POINTS_NUM} \
  --local-grasp-num ${LOCAL_GRASP_NUM} \
  --grasp-count ${GRASP_COUNT} \
  --input-w ${INPUT_W} \
  --input-h ${INPUT_H} \
  --num-workers ${NUM_WORKERS} \
  --noise ${NOISE} \
  --mode ${MODE} \
  --optim ${OPTIM} \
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
  --checkpoint ${CHECKPOINT}"

# Add boolean flags
if [ "$USE_FITNET" = true ]; then
  cmd="${cmd} --use-fitnet --fitnet-coef ${FITNET_COEF}"
fi

if [ "$PATCH_ONLY" = true ]; then
  cmd="${cmd} --patch-only"
fi

if [ "$USE_FULLPC" = true ]; then
  cmd="${cmd} --use-fullpc"
fi

cmd="${cmd} --shell-script \"$0\""

echo "========================================="
echo "Training Configuration (Distillation)"
echo "========================================="
echo "Description: ${DESCRIPTION}"
echo "Mode: ${MODE}"
echo "Camera: ${CAMERA}"
echo "GPUs: ${GPUS}"
echo "Epochs: ${EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Learning Rate: ${LR}"
echo "Use FitNet: ${USE_FITNET}"
echo "========================================="
echo ""
echo "Running command:"
echo ${cmd}
echo ""
eval ${cmd}
