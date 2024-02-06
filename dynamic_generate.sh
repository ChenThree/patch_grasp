CUDA_VISIBLE_DEVICES=0 python dynamic_generate.py \
--times 1000 \
--center-num 64 \
--mode coordresnet \
--model-type small \
--use-info \
--norm-space \
--adaptive-patch \
--embed-dim 256 \
--patch-size 64 \
--anchor-w 60 \
--grid-size 12 \
--all-points-num 20000 \
--group-num 512 \
--local-k 10 \
--ratio 8 \
--anchor-num 7 \
--anchor-k 6 \
--anchor-z 20 \
--input-h 360 \
--input-w 640 \
--local-thres 0.01 \
--heatmap-thres 0.01 \
--checkpoint 'logs/240120_020357_graspnet_adapt_norm_coordgatedresnet_logw_randsize_realsense/epoch_6_acc_0.947_cover_0.813'
# --rgb-path './images/rgb_0067.png' \
# --depth-path './images/depth_0067.png'
