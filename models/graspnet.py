"""GraspNet baseline model definition.

Author: chenxi-wang
"""

import os
import sys

import MinkowskiEngine as ME
import numpy as np
import torch
import torch.nn as nn
from pytorch3d.ops import knn_gather, sample_farthest_points

from .minresunet import MinkUNet14D

GRASP_MAX_WIDTH = 0.1
GRASPNESS_THRESHOLD = 0.2
NUM_VIEW = 300
NUM_ANGLE = 12
NUM_DEPTH = 4


class GraspableNet(nn.Module):

    def __init__(self, seed_feature_dim):
        super().__init__()
        self.in_dim = seed_feature_dim
        self.conv_graspable = nn.Conv1d(self.in_dim, 3, 1)

    def forward(self, seed_features, end_points):
        graspable_score = self.conv_graspable(seed_features)  # (B, 3, num_seed)
        end_points['objectness_score'] = graspable_score[:, :2]
        end_points['graspness_score'] = graspable_score[:, 2]
        return end_points


class GraspNet(nn.Module):

    def __init__(self, seed_feat_dim=512):
        super().__init__()
        self.seed_feature_dim = seed_feat_dim
        self.num_depth = NUM_DEPTH
        self.num_angle = NUM_ANGLE
        self.num_view = NUM_VIEW

        self.backbone = MinkUNet14D(in_channels=3,
                                    out_channels=self.seed_feature_dim,
                                    D=3)
        self.graspable = GraspableNet(seed_feature_dim=self.seed_feature_dim)

    def forward(self, end_points, center_num=1024):
        seed_xyz = end_points[
            'point_clouds']  # use all sampled point cloud, B*Ns*3
        B, point_num, _ = seed_xyz.shape  # batch_size
        # point-wise features
        coordinates_batch = end_points['coors']
        features_batch = end_points['feats']
        mink_input = ME.SparseTensor(features_batch,
                                     coordinates=coordinates_batch)
        seed_features = self.backbone(mink_input).F
        seed_features = seed_features[end_points['quantize2original']].view(
            B, point_num, -1).transpose(1, 2)

        end_points = self.graspable(seed_features, end_points)
        objectness_score = end_points['objectness_score']
        graspness_score = end_points['graspness_score'].squeeze(1)
        objectness_pred = torch.argmax(objectness_score, 1)
        objectness_mask = (objectness_pred == 1)
        graspness_mask = graspness_score > GRASPNESS_THRESHOLD
        graspable_mask = objectness_mask & graspness_mask

        seed_xyz_graspable = []
        graspable_num_batch = 0
        for i in range(B):
            cur_mask = graspable_mask[i]
            graspable_num_batch += cur_mask.sum()
            cur_seed_xyz = seed_xyz[i][cur_mask]  # Ns*3

            cur_seed_xyz = cur_seed_xyz.unsqueeze(0)  # 1*Ns*3
            cur_seed_xyz = sample_farthest_points(cur_seed_xyz, K=center_num)[0]
            seed_xyz_graspable.append(cur_seed_xyz.squeeze())
        # print(graspable_num_batch, point_num)

        return seed_xyz_graspable
