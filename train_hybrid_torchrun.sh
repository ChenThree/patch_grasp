#!/bin/bash
# NCCL environment variables to avoid conflicts with other training jobs
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
# Training script for HybridPointNN using torchrun for multi-GPU distributed training
# Usage: bash train_hybrid_torchrun.sh [num_gpus]

# Default: use 1 GPU if not specified
NGPUS=${1:-1}

# Get available GPUs (default: 0,1,2,...)
# You can override by setting CUDA_VISIBLE_DEVICES before running this script
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    # Auto-select first N GPUs
    GPU_LIST=$(seq -s, 0 $((NGPUS-1)))
else
    GPU_LIST=$CUDA_VISIBLE_DEVICES
fi

echo "========================================="
echo "Training HybridPointNN with torchrun"
echo "Number of GPUs: $NGPUS"
echo "CUDA_VISIBLE_DEVICES: $GPU_LIST"
echo "========================================="

# Set unique MASTER_PORT to avoid conflicts with other training jobs
MASTER_PORT=$((10000 + RANDOM % 50000))
echo "MASTER_PORT: $MASTER_PORT"

# Training configuration
DESCRIPTION='hybridpointnn_realsense'
CAMERA='realsense'
MODE='hybridpointnn'
MODEL_TYPE='small'

# Dataset paths
DATASET_PATH='/ssd2/grasp_group/6dto2drefine_realsense'
SCENE_PATH='/ssd1/grasp_group/graspnet'
FULLPC_PATH='/ssd1/grasp_group/graspnet_fullpc/'
GTDEPTH_PATH='/ssd2/grasp_group/graspnet_fullpc_singleview_realsense'
LOCAL_DATA_PATH='/ssd2/grasp_group/local_realsense_adapt_obj_0.02-rand0.1_512x64'

# Model checkpoint
HGGD_CHECKPOINT='logs/checkpoint/graspnet_hggd_realsense'
CHECKPOINT='logs/240120_020357_graspnet_adapt_norm_coordresnet_logw_randsize_realsense/epoch_9_acc_0.946_cover_0.813'

# Hyperparameters - optimized for memory
EPOCHS=10
BATCH_SIZE=8
CENTER_NUM=128
STEP_CNT=1  # Gradient accumulation steps
LR=3e-3
GROUP_NUM=256  # Reduced from 512 for memory
EMBED_DIM=128  # Reduced from 256 for memory
PATCH_SIZE=64
SCENE_L=0
SCENE_R=100
ANCHOR_W=60
ANCHOR_NUM=7
ANCHOR_K=6
ANCHOR_Z=20
INPUT_W=640
INPUT_H=360
NUM_WORKERS=4
LOCAL_GRASP_NUM=500
GRASP_COUNT=5000
OPTIM='adamw'

# HybridPointNN specific
FREEZE_CNN=false
CNN_BACKBONE='resnet18'

# Use torchrun for distributed training
# torchrun automatically sets WORLD_SIZE, RANK, LOCAL_RANK, etc.
CUDA_VISIBLE_DEVICES=$GPU_LIST MASTER_PORT=$MASTER_PORT torchrun \
    --nnodes=1 \
    --nproc_per_node=$NGPUS \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    train.py \
    --world-size 1 \
    --rank 0 \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --step-cnt $STEP_CNT \
    --center-num $CENTER_NUM \
    --lr $LR \
    --group-num $GROUP_NUM \
    --anchor-num $ANCHOR_NUM \
    --anchor-k $ANCHOR_K \
    --anchor-z $ANCHOR_Z \
    --anchor-w $ANCHOR_W \
    --embed-dim $EMBED_DIM \
    --patch-size $PATCH_SIZE \
    --scene-l $SCENE_L \
    --scene-r $SCENE_R \
    --mode $MODE \
    --model-type $MODEL_TYPE \
    --camera $CAMERA \
    --adaptive-patch \
    --norm-space \
    --patch-only \
    --anchor-shift \
    --input-w $INPUT_W \
    --input-h $INPUT_H \
    --num-workers $NUM_WORKERS \
    --local-grasp-num $LOCAL_GRASP_NUM \
    --grasp-count $GRASP_COUNT \
    --optim $OPTIM \
    --dataset-path $DATASET_PATH \
    --scene-path $SCENE_PATH \
    --fullpc-path $FULLPC_PATH \
    --gtdepth-path $GTDEPTH_PATH \
    --local-data-path $LOCAL_DATA_PATH \
    --hggd-checkpoint $HGGD_CHECKPOINT \
    --checkpoint $CHECKPOINT \
    --description $DESCRIPTION \
    --shell-script "$0"
