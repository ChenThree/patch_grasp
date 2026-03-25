#!/bin/bash
# Training script for Hybrid Point-NN (2D CNN + 3D Non-parametric)

DESCRIPTION='hybridpointnn_realsense'

# Default configuration
GPUS=4
WORLD_SIZE=2
RANK=1

# Dataset paths
DATASET_PATH='/ssd2/grasp_group/6dto2drefine_realsense'
SCENE_PATH='/ssd1/grasp_group/graspnet'
FULLPC_PATH='/ssd1/grasp_group/graspnet_fullpc/'
GTDEPTH_PATH='/ssd2/grasp_group/graspnet_fullpc_singleview_realsense'
LOCAL_DATA_PATH='/ssd2/grasp_group/local_realsense_adapt_obj_0.02-rand0.1_512x64'

# Model checkpoint ('checkpoint' for getting pre-trained anchors)
HGGD_CHECKPOINT='logs/checkpoint/graspnet_hggd_realsense'
CHECKPOINT='logs/240120_020357_graspnet_adapt_norm_coordresnet_logw_randsize_realsense/epoch_9_acc_0.946_cover_0.813'

# Training hyperparameters
EPOCHS=10
SCENE_L=0
SCENE_R=100
BATCH_SIZE=2
CENTER_NUM=64
STEP_CNT=4  # Gradient accumulation steps
LR=3e-3
GROUP_NUM=256  # Reduced from 512 for memory (HybridPointNN uses 256 internally)
ANCHOR_NUM=7
ANCHOR_K=6
ANCHOR_Z=20
ANCHOR_W=60
EMBED_DIM=128  # Reduced from 256 for memory (HybridPointNN adjusts to 48 internally)
PATCH_SIZE=64

# Hybrid Point-NN specific
FREEZE_CNN=false  # Set to true to freeze CNN backbone
CNN_BACKBONE='resnet18'  # Options: resnet18, resnet34, mobilenetv3

# Training modes
PATCH_ONLY=true  # HybridPointNN requires patch input
ADAPTIVE_PATCH=true
NORM_SPACE=true
USE_INFO=false
ANCHOR_SHIFT=true

cmd="CUDA_VISIBLE_DEVICES=${GPUS} python train.py \
  --world-size ${WORLD_SIZE} \
  --rank ${RANK} \
  --epochs ${EPOCHS} \
  --batch-size ${BATCH_SIZE} \
  --step-cnt ${STEP_CNT} \
  --center-num ${CENTER_NUM} \
  --lr ${LR} \
  --group-num ${GROUP_NUM} \
  --anchor-num ${ANCHOR_NUM} \
  --anchor-k ${ANCHOR_K} \
  --anchor-z ${ANCHOR_Z} \
  --anchor-w ${ANCHOR_W} \
  --embed-dim ${EMBED_DIM} \
  --patch-size ${PATCH_SIZE} \
  --scene-l ${SCENE_L} \
  --scene-r ${SCENE_R} \
  --mode 'hybridpointnn' \
  --model-type 'small' \
  --camera 'realsense' \
  --dataset-path ${DATASET_PATH} \
  --scene-path ${SCENE_PATH} \
  --fullpc-path ${FULLPC_PATH} \
  --local-data-path ${LOCAL_DATA_PATH} \
  --gtdepth-path ${GTDEPTH_PATH} \
  --hggd-checkpoint ${HGGD_CHECKPOINT} \
  --checkpoint ${CHECKPOINT} \
  --description ${DESCRIPTION}"

if [ "$PATCH_ONLY" = true ]; then
  cmd="${cmd} --patch-only"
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

cmd="${cmd} --shell-script \"$0\""

echo "Running command:"
echo ${cmd}
eval ${cmd}
