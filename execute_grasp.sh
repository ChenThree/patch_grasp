CUDA_VISIBLE_DEVICES=0 python execute_grasp.py \
--anchor-k 6 \
--anchor-w 50 \
--anchor-z 20 \
--ratio 8 \
--grid-size 12 \
--input-h 360 \
--input-w 640 \
--anchor-num 7 \
--all-points-num 51200 \
--group-num 512 \
--center-num 128 \
--local-k 5 \
--rotation-num 1 \
--local-thres 0.01 \
--heatmap-thres 0.01 \
--checkpoint './real2'
# --vis-heatmap
