#!/bin/bash
# Test script for Point-NN based grasp network

DESCRIPTION='pointnn_test'

# Default configuration
GPUS=1

# Dataset paths
DATASET_PATH='/data/grasp_group/6dto2drefine_realsense'
SCENE_PATH='/ssd1/grasp_group/graspnet'
FULLPC_PATH='/data/grasp_group/graspnet_fullpc/'
GTDEPTH_PATH='/data/grasp_group/graspnet_fullpc_singleview_realsense'
LOCAL_DATA_PATH='/ssd2/grasp_group/local_realsense_adapt_obj_0.02-rand0.1_512x64'

# Model checkpoints
HEATMAP_CHECKPOINT='logs/checkpoint/graspnet_hggd_realsense'
CHECKPOINT='logs/pointnn_checkpoint/epoch_X_acc_X.XXX_cover_X.XXX'  # Update this path

# Test configuration
SCENE_L=100
SCENE_R=101
CENTER_NUM=48
GROUP_NUM=512
ANCHOR_NUM=7
ANCHOR_W=60
EMBED_DIM=256
PATCH_SIZE=64

# Point-NN specific
USE_PROTOTYPE=false  # Set to true to enable prototype-based soft regression
MEMORY_BANK_SIZE=50000
TOP_K_PROTOTYPES=64
PROTOTYPE_TEMP=0.1

# Test modes
PATCH_ONLY=false
USE_PATCHPC=true
ADAPTIVE_PATCH=true
NORM_SPACE=true

cmd="CUDA_VISIBLE_DEVICES=${GPUS} python test_graspnet_heatmap_nn.py \\
  --heatmap-checkpoint-path ${HEATMAP_CHECKPOINT} \\
  --checkpoint-path ${CHECKPOINT} \\
  --scene-l ${SCENE_L} \\
  --scene-r ${SCENE_R} \\
  --center-num ${CENTER_NUM} \\
  --group-num ${GROUP_NUM} \\
  --anchor-num ${ANCHOR_NUM} \\
  --anchor-w ${ANCHOR_W} \\
  --embed-dim ${EMBED_DIM} \\
  --patch-size ${PATCH_SIZE} \\
  --top-k-prototypes ${TOP_K_PROTOTYPES} \\
  --prototype-temp ${PROTOTYPE_TEMP} \\
  --dataset-path ${DATASET_PATH} \\
  --scene-path ${SCENE_PATH} \\
  --fullpc-path ${FULLPC_PATH} \\
  --gtdepth-path ${GTDEPTH_PATH} \\
  --local-data-path ${LOCAL_DATA_PATH} \\
  --description ${DESCRIPTION}"

if [ "$USE_PATCHPC" = true ]; then
  cmd="${cmd} --use-patchpc"
fi

if [ "$PATCH_ONLY" = true ]; then
  cmd="${cmd} --patch-only"
fi

if [ "$ADAPTIVE_PATCH" = true ]; then
  cmd="${cmd} --adaptive-patch"
fi

if [ "$NORM_SPACE" = true ]; then
  cmd="${cmd} --norm-space"
fi

if [ "$USE_PROTOTYPE" = true ]; then
  cmd="${cmd} --use-prototype"
fi

echo "Running command:"
echo ${cmd}
eval ${cmd}
