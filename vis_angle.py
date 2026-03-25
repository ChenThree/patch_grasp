import os
import numpy as np
from matplotlib import pyplot as plt
from customgraspnetAPI import GraspNet

np.set_printoptions(precision=4, suppress=True)

res_seen = np.load('logs/checkpoint/rss2024/rss2024-test/graspnet_test240129_163309_heatmap_adapt_norm_coordresnet_logw_randsize_realsense_seen/temp_result.npy')
res_similar = np.load('logs/checkpoint/rss2024/rss2024-test/graspnet_test240129_163253_heatmap_adapt_norm_coordresnet_logw_randsize_realsense_similar/temp_result.npy')
res_novel = np.load('logs/checkpoint/rss2024/rss2024-test/graspnet_test240129_174815_heatmap_adapt_norm_coordresnet_logw_randsize_realsense_novel/temp_result.npy')
res = np.concatenate([res_similar, res_novel], 0)

res_nogate_seen = np.load('logs/checkpoint/rss2024/rss2024-test/graspnet_test240131_131259_heatmap_rgbxyz_adapt_norm_resnet_logw_randsize_realsense_seen/temp_result.npy')
res_nogate_similar = np.load('logs/checkpoint/rss2024/rss2024-test/graspnet_test240131_131020_heatmap_rgbxyz_adapt_norm_resnet_logw_randsize_realsense_similar/temp_result.npy')
res_nogate_novel = np.load('logs/checkpoint/rss2024/rss2024-test/graspnet_test240131_151706_heatmap_rgbxyz_adapt_norm_resnet_logw_randsize_realsense_novel/temp_result.npy')
res_nogate = np.concatenate([res_nogate_similar, res_nogate_novel], 0)
print(res.mean(), res_nogate.mean())

dataset_root = '/ssd1/grasp_group/graspnet'
scene_split = (130, 190)
camera = 'realsense'
camera_poses = []
for sceneId in range(*scene_split):
    camera_pose = np.load(
        os.path.join(dataset_root, 'scenes', 'scene_%04d' % sceneId, camera,
                     'camera_poses.npy'))
    align_mat = np.load(
        os.path.join(dataset_root, 'scenes', 'scene_%04d' % sceneId, camera,
                     'cam0_wrt_table.npy'))
    # print(align_mat.shape, camera_pose.shape)
    camera_pose = np.matmul(align_mat, camera_pose)
    camera_poses.append(camera_pose)
camera_poses = np.stack(camera_poses, 0)
print(res.shape, res_nogate.shape)
print(camera_poses.shape)

# get angle with table
res = res.mean(-1).mean(-1).reshape(-1)
res_nogate = res_nogate.mean(-1).mean(-1).reshape(-1)
angle = camera_poses[:, :, 2, 2].reshape(-1)
angle = -np.arcsin(angle) / np.pi
# make angle into bins
print(angle.min(), angle.max())
bins = np.linspace(0.2, 0.5, 16)
angle_bin = np.digitize(angle, bins)
count = np.bincount(angle_bin)
print(count)
bin_res = []
bin_res_nogate = []
for i in range(1, len(count)):
    bin_res.append(np.mean(res[angle_bin == i]))
    bin_res_nogate.append(np.mean(res_nogate[angle_bin == i]))
bin_res = np.array(bin_res)
bin_res_nogate = np.array(bin_res_nogate)
# plt.plot(range(1, len(count)), bin_res, c='r')
# plt.plot(range(1, len(count)), bin_res_nogate, c='b')
print((bin_res - bin_res_nogate) / bin_res_nogate * 100)
plt.plot(bins[:len(count) - 1], (bin_res - bin_res_nogate) / bin_res_nogate * 100)
plt.savefig('score-angle.png', dpi=400)