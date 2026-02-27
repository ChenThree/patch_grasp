#!/bin/bash
# Training script for Point-NN based grasp network with prototype-based soft regression

DESCRIPTION='pointnn_realsense'

# Default configuration
GPUS=3
WORLD_SIZE=1
RANK=0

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
BATCH_SIZE=4
CENTER_NUM=128
STEP_CNT=2  # Gradient accumulation steps
LR=3e-3
GROUP_NUM=512
ANCHOR_NUM=7
ANCHOR_K=6
ANCHOR_Z=20
ANCHOR_W=60
EMBED_DIM=128
PATCH_SIZE=64

# Point-NN specific
MEMORY_BANK_SIZE=50000
TOP_K_PROTOTYPES=64
PROTOTYPE_TEMP=0.1

# Training modes
PATCH_ONLY=false
USE_PATCHPC=true
ADAPTIVE_PATCH=true
NORM_SPACE=true
USE_INFO=true
ANCHOR_SHIFT=true
USE_MLP_HEADS=true  # Set to true to use MLP heads instead of simple linear

cmd="CUDA_VISIBLE_DEVICES=${GPUS} python train_nn.py \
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
  --memory-bank-size ${MEMORY_BANK_SIZE} \
  --top-k-prototypes ${TOP_K_PROTOTYPES} \
  --prototype-temp ${PROTOTYPE_TEMP} \
  --scene-l ${SCENE_L} \
  --scene-r ${SCENE_R} \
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

echo "Running command:"
echo ${cmd}
eval ${cmd}
