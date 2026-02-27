#!/bin/bash
# NCCL environment variables to avoid conflicts with other training jobs
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
# Training script for PointPN based grasp network with point cloud input using torchrun
# Usage: bash train_pc_torchrun.sh [num_gpus]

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
echo "Training LocalGraspNet (PC mode) with torchrun"
echo "Number of GPUs: $NGPUS"
echo "CUDA_VISIBLE_DEVICES: $GPU_LIST"
echo "========================================="

# Set unique MASTER_PORT to avoid conflicts with other training jobs
MASTER_PORT=$((10000 + RANDOM % 50000))
echo "MASTER_PORT: $MASTER_PORT"

# Training configuration
DESCRIPTION='pointpn_realsense'

# Dataset paths
DATASET_PATH='/ssd2/grasp_group/6dto2drefine_realsense'
SCENE_PATH='/ssd1/grasp_group/graspnet'
FULLPC_PATH='/ssd1/grasp_group/graspnet_fullpc'
GTDEPTH_PATH='/ssd2/grasp_group/graspnet_fullpc_singleview_realsense'
LOCAL_DATA_PATH='/ssd2/grasp_group/local_realsense_adapt_obj_0.02-rand0.1_512x64'

# Model checkpoint
HGGD_CHECKPOINT='logs/checkpoint/graspnet_hggd_realsense'
CHECKPOINT='logs/240120_020357_graspnet_adapt_norm_coordresnet_logw_randsize_realsense/epoch_9_acc_0.946_cover_0.813'

# Training hyperparameters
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
EMBED_DIM=256
PATCH_SIZE=64
ALL_POINTS_NUM=25600
LOCAL_GRASP_NUM=500
GRASP_COUNT=5000
INPUT_W=640
INPUT_H=360
NUM_WORKERS=4
NOISE=0

# Network configuration
MODE='pointpn'
MODEL_TYPE='small'
OPTIM='adamw'
HGGD_MODE='50'
CAMERA='realsense'

# Training modes
PATCH_ONLY=false
USE_PATCHPC=true
ADAPTIVE_PATCH=true
NORM_SPACE=true
USE_INFO=true
ANCHOR_SHIFT=true

# Build command
cmd="CUDA_VISIBLE_DEVICES=$GPU_LIST MASTER_PORT=$MASTER_PORT torchrun \
    --nnodes=1 \
    --nproc_per_node=$NGPUS \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    train.py \
    --epochs $EPOCHS \
    --save-freq $SAVE_FREQ \
    --scene-interval $SCENE_INTERVAL \
    --view-interval $VIEW_INTERVAL \
    --batch-size $BATCH_SIZE \
    --center-num $CENTER_NUM \
    --step-cnt $STEP_CNT \
    --lr $LR \
    --group-num $GROUP_NUM \
    --anchor-num $ANCHOR_NUM \
    --anchor-k $ANCHOR_K \
    --anchor-z $ANCHOR_Z \
    --anchor-w $ANCHOR_W \
    --embed-dim $EMBED_DIM \
    --patch-size $PATCH_SIZE \
    --all-points-num $ALL_POINTS_NUM \
    --local-grasp-num $LOCAL_GRASP_NUM \
    --grasp-count $GRASP_COUNT \
    --input-w $INPUT_W \
    --input-h $INPUT_H \
    --num-workers $NUM_WORKERS \
    --noise $NOISE \
    --mode $MODE \
    --model-type $MODEL_TYPE \
    --optim $OPTIM \
    --hggd-mode $HGGD_MODE \
    --alpha 0.02 \
    --scene-l $SCENE_L \
    --scene-r $SCENE_R \
    --camera $CAMERA \
    --dataset-path $DATASET_PATH \
    --scene-path $SCENE_PATH \
    --fullpc-path $FULLPC_PATH \
    --local-data-path $LOCAL_DATA_PATH \
    --gtdepth-path $GTDEPTH_PATH \
    --hggd-checkpoint $HGGD_CHECKPOINT \
    --checkpoint $CHECKPOINT \
    --description $DESCRIPTION"

# Add optional flags
if [ "$PATCH_ONLY" = true ]; then
    cmd="$cmd --patch-only"
fi

if [ "$USE_PATCHPC" = true ]; then
    cmd="$cmd --use-patchpc"
fi

if [ "$ADAPTIVE_PATCH" = true ]; then
    cmd="$cmd --adaptive-patch"
fi

if [ "$NORM_SPACE" = true ]; then
    cmd="$cmd --norm-space"
fi

if [ "$USE_INFO" = true ]; then
    cmd="$cmd --use-info"
fi

if [ "$ANCHOR_SHIFT" = true ]; then
    cmd="$cmd --anchor-shift"
fi

cmd="$cmd --shell-script \"$0\""

echo "Running command:"
echo $cmd
eval $cmd
