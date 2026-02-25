# Hybrid Point-NN: 2D CNN + 3D Non-parametric Feature Aggregation
# Combines 2D CNN feature extraction with Point-NN style 3D aggregation

import logging
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from .localgraspnet import LinearLNReLU, get_grasp_infos
from .pointnn import Point_NN


class HybridPointNNGraspNet(nn.Module):
    """Hybrid architecture: 2D CNN frontend + Point-NN style 3D aggregation.

    Architecture:
    1. 2D CNN (ResNet/DINO) extracts features from 6-channel input (RGB+XYZ)
    2. Project 2D features to 3D using camera intrinsics
    3. Point-NN style non-parametric aggregation (FPS + kNN + LGA)
    4. Parametric heads for classification and regression

    Key features:
    - 2D CNN can be frozen or fine-tuned
    - 3D aggregation is completely non-parametric
    - Total trainable params < pure CNN approach
    """

    def __init__(
            self,
            k_cls,
            in_dim=6,  # RGB + XYZ
            points=512,
            theta_k_cls=6,
            embed_dim=256,
            anchor_w=100.0,
            dropout_p=0.2,
            use_info=False,
            k_neighbors=16,
            cnn_backbone='resnet18',
            freeze_cnn=False,
            cnn_feat_dim=256,
            num_stages=4):
        super().__init__()
        self.k_cls = k_cls
        self.theta_k_cls = theta_k_cls
        self.anchor_w = anchor_w
        self.dropout_p = dropout_p
        self.in_dim = in_dim
        self.use_info = use_info
        self.freeze_cnn = freeze_cnn
        self.cnn_feat_dim = cnn_feat_dim
        self.num_stages = num_stages
        self.input_points = min(points,
                                256)  # Store for sampling (limited for memory)

        logging.info(f'HybridPointNNGraspNet')
        logging.info(f'  CNN backbone: {cnn_backbone}')
        logging.info(f'  Freeze CNN: {freeze_cnn}')
        logging.info(f'  CNN feat dim: {cnn_feat_dim}')
        logging.info(f'  3D embed_dim: {embed_dim}')
        logging.info(f'  use_info: {use_info}')

        # 1. 2D CNN Frontend
        self.cnn_encoder = self._build_cnn_encoder(cnn_backbone, cnn_feat_dim)

        if freeze_cnn:
            for param in self.cnn_encoder.parameters():
                param.requires_grad = False
            logging.info('  CNN encoder frozen')

        # 2. Feature projection layer (CNN feat -> 3D point feature)
        # Project CNN features to match Point-NN input dimension (reduced for memory)
        embed_dim_efficient = 48  # Match adjusted embed_dim (48 = 6*8)
        self.feat_project = nn.Sequential(
            nn.Conv2d(cnn_feat_dim, embed_dim_efficient, 1),
            nn.BatchNorm2d(embed_dim_efficient), nn.ReLU(inplace=True))

        # 3. Non-parametric 3D Aggregation (Point-NN style)
        # Use smaller embed_dim and fewer stages to save memory
        # Original: embed_dim=256, 4 stages, 512 points -> 4032 dim, huge memory
        # Optimized: embed_dim=48, 3 stages, 256 points -> 384 dim, much smaller
        embed_dim_efficient = 48
        embed_dim_adjusted = (embed_dim_efficient //
                              6) * 6  # 48 (divisible by 6)
        if embed_dim_adjusted == 0:
            embed_dim_adjusted = 6

        num_stages_efficient = 3  # Reduced from 4 to save memory
        points_efficient = min(points, 256)  # Reduce points from 512 to 256

        logging.info(f'  Using memory-efficient config:')
        logging.info(f'    embed_dim: {embed_dim_adjusted} (from {embed_dim})')
        logging.info(
            f'    num_stages: {num_stages_efficient} (from {num_stages})')
        logging.info(f'    input_points: {points_efficient} (from {points})')

        self.pointnn_encoder = Point_NN(
            input_points=points_efficient,
            num_stages=num_stages_efficient,
            embed_dim=embed_dim_adjusted,
            k_neighbors=min(k_neighbors, 8),  # Reduce k_neighbors
            beta=1000,
            alpha=100)
        logging.info(f'  Point-NN k_neighbors: {min(k_neighbors, 8)}')

        # Feature dimension after Point-NN
        point_feat_dim = embed_dim_adjusted * (2**num_stages_efficient)
        logging.info(f'  Final 3D feature dim: {point_feat_dim}')

        # 4. Parametric heads (same as Point-NN version)
        self.theta_cls = nn.Linear(point_feat_dim, theta_k_cls)
        self.theta_offset = nn.Linear(point_feat_dim, theta_k_cls)
        self.width_reg = nn.Linear(point_feat_dim, theta_k_cls)

        if self.use_info:
            info_dim = 2
            self.info_layer = nn.Linear(info_dim, 32)
            self.feat_layer = nn.Linear(point_feat_dim + 32, point_feat_dim)

        self.anchor_cls_head = nn.Linear(point_feat_dim, k_cls)
        self.offset_reg_head = nn.Linear(point_feat_dim, k_cls * 3)

        self._init_weights()

    def _build_cnn_encoder(self, backbone, feat_dim):
        """Build 2D CNN encoder.

        Args:
            backbone: 'resnet18', 'resnet34', or 'mobilenetv3'
            feat_dim: Target feature dimension (e.g., 256)

        Returns:
            encoder: Output channels will match feat_dim
        """
        if backbone == 'resnet18':
            base_model = tv_models.resnet18(pretrained=True)
            # Modify first conv to accept 6 channels
            base_model.conv1 = nn.Conv2d(6,
                                         64,
                                         kernel_size=7,
                                         stride=2,
                                         padding=3,
                                         bias=False)

            # ResNet18 children: [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc]
            # Indices:         0      1     2     3       4       5       6       7       8        9
            # Channel dims:    64     64    64    64      64      128     256     512
            children = list(base_model.children())

            if feat_dim == 256:
                # Take up to layer3: output 256 channels
                modules = children[:7]  # indices 0-6
                encoder = nn.Sequential(*modules)
            elif feat_dim == 512:
                # Take up to layer4: output 512 channels
                modules = children[:8]  # indices 0-7
                encoder = nn.Sequential(*modules)
            elif feat_dim == 128:
                # Take up to layer2: output 128 channels
                modules = children[:6]  # indices 0-5
                encoder = nn.Sequential(*modules)
            else:
                # Generic: take up to layer4 and add projection
                modules = children[:8]
                encoder = nn.Sequential(*modules)

            # Add adaptive pooling to get fixed size
            encoder = nn.Sequential(
                encoder,
                nn.AdaptiveAvgPool2d(8)  # 8x8 spatial
            )
        elif backbone == 'resnet34':
            base_model = tv_models.resnet34(pretrained=True)
            base_model.conv1 = nn.Conv2d(6,
                                         64,
                                         kernel_size=7,
                                         stride=2,
                                         padding=3,
                                         bias=False)

            # ResNet34 has same channel structure as ResNet18
            children = list(base_model.children())
            if feat_dim == 256:
                modules = children[:7]  # Up to layer3, output 256
            elif feat_dim == 128:
                modules = children[:6]  # Up to layer2, output 128
            else:
                modules = children[:8]  # Up to layer4, output 512

            encoder = nn.Sequential(*modules, nn.AdaptiveAvgPool2d(8))
        elif backbone == 'mobilenetv3':
            base_model = tv_models.mobilenet_v3_small(pretrained=True)
            # Modify first conv
            base_model.features[0][0] = nn.Conv2d(6,
                                                  16,
                                                  kernel_size=3,
                                                  stride=2,
                                                  padding=1,
                                                  bias=False)

            # MobileNetV3-Small last channel is 96 or 1024 depending on config
            # Add projection if needed
            encoder = nn.Sequential(base_model.features,
                                    nn.AdaptiveAvgPool2d(8))

            # Add channel projection if needed
            last_channels = 1024  # MobileNetV3 classifier input
            if last_channels != feat_dim:
                encoder = nn.Sequential(encoder,
                                        nn.Conv2d(last_channels, feat_dim, 1),
                                        nn.BatchNorm2d(feat_dim),
                                        nn.ReLU(inplace=True))
        else:
            raise ValueError(f'Unknown backbone: {backbone}')

        return encoder

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def project_2d_to_3d(self, cnn_feats, xyz_map, intrinsics):
        """Project 2D CNN features to 3D points.

        Args:
            cnn_feats: [B, C, H, W] 2D features from CNN
            xyz_map: [B, 3, H_orig, W_orig] XYZ coordinates
            intrinsics: Camera intrinsics [3, 3]

        Returns:
            points: [B, N, 3] 3D coordinates
            point_feats: [B, N, C] features projected to 3D
        """
        B, C, H, W = cnn_feats.shape

        # Downsample xyz_map to match cnn_feats size
        xyz_down = F.interpolate(xyz_map,
                                 size=(H, W),
                                 mode='bilinear',
                                 align_corners=False)

        # Permute to [B, H, W, 3] for point cloud format
        xyz = xyz_down.permute(0, 2, 3, 1).contiguous()  # [B, H, W, 3]

        # Flatten spatial dimensions
        xyz_flat = xyz.view(B, H * W, 3)  # [B, N, 3]
        feats_flat = cnn_feats.permute(0, 2, 3,
                                       1).contiguous().view(B, H * W,
                                                            C)  # [B, N, C]

        # Filter out invalid points (zero depth)
        mask = xyz_flat[..., 2] > 0  # [B, N]

        # Sample fixed number of points (FPS-like)
        points_list = []
        feats_list = []
        for b in range(B):
            valid_xyz = xyz_flat[b][mask[b]]  # [N_valid, 3]
            valid_feats = feats_flat[b][mask[b]]  # [N_valid, C]

            if len(valid_xyz) == 0:
                # Fallback: use all points if none valid
                valid_xyz = xyz_flat[b]
                valid_feats = feats_flat[b]

            # Random sample/pad to fixed size (must be same for all batches)
            N_target = self.input_points  # Fixed size for all batches
            if len(valid_xyz) >= N_target:
                # Sample exactly N_target points
                indices = torch.randperm(len(valid_xyz))[:N_target]
                valid_xyz = valid_xyz[indices]
                valid_feats = valid_feats[indices]
            else:
                # Pad with repeated points to reach N_target
                pad_size = N_target - len(valid_xyz)
                # Repeat points cyclically
                repeat_times = (pad_size // len(valid_xyz)) + 1
                xyz_padding = valid_xyz.repeat(repeat_times, 1)[:pad_size]
                feats_padding = valid_feats.repeat(repeat_times, 1)[:pad_size]
                valid_xyz = torch.cat([valid_xyz, xyz_padding], dim=0)
                valid_feats = torch.cat([valid_feats, feats_padding], dim=0)

            # Ensure exact size
            assert valid_xyz.shape[
                0] == N_target, f'Expected {N_target}, got {valid_xyz.shape[0]}'
            points_list.append(valid_xyz)
            feats_list.append(valid_feats)

        points = torch.stack(points_list, dim=0)  # [B, N, 3]
        point_feats = torch.stack(feats_list, dim=0)  # [B, N, C]

        return points, point_feats

    def forward(self, patches, intrinsics=None):
        """Forward pass.

        Args:
            patches: [B, H, W, 6] input patches (RGB + XYZ)
            intrinsics: Camera intrinsics (optional)

        Returns:
            features, pred, offset, theta_cls, theta_offset, width_reg
        """
        B = patches.shape[0]

        # Split RGB and XYZ
        rgb = patches[..., :3]  # [B, H, W, 3]
        xyz = patches[..., 3:]  # [B, H, W, 3]

        # Permute to [B, C, H, W] for CNN
        rgb = rgb.permute(0, 3, 1, 2).contiguous()
        xyz_map = xyz.permute(0, 3, 1, 2).contiguous()
        x = torch.cat([rgb, xyz_map], dim=1)  # [B, 6, H, W]

        # 1. 2D CNN feature extraction
        with torch.no_grad() if self.freeze_cnn else torch.enable_grad():
            cnn_feats = self.cnn_encoder(x)  # [B, cnn_feat_dim, H', W']

        # Project features
        cnn_feats = self.feat_project(cnn_feats)  # [B, embed_dim, H', W']

        # 2. Project to 3D
        points_3d, point_feats = self.project_2d_to_3d(cnn_feats, xyz_map,
                                                       intrinsics)
        # points_3d: [B, N, 3], point_feats: [B, N, embed_dim]

        # 3. Non-parametric 3D aggregation (Point-NN style)
        # Use point coordinates for geometry, point_feats as initial features
        with torch.no_grad():
            # Point-NN expects [B, N, 3] coordinates
            # It internally creates features via PosE_Initial
            # We need to modify to use our CNN features instead
            aggregated_feats = self.pointnn_encoder_with_features(
                points_3d, point_feats)

        # 4. Parametric heads
        features = aggregated_feats  # [B, point_feat_dim]

        theta_cls = self.theta_cls(features)
        theta_offset = self.theta_offset(features)
        width_reg = self.width_reg(features)

        if self.use_info:
            info = get_grasp_infos(theta_cls, theta_offset, width_reg)
            info = self.info_layer(info)
            features_info = self.feat_layer(torch.cat([features, info], 1))
        else:
            features_info = features

        pred = self.anchor_cls_head(features_info)
        offset = self.offset_reg_head(features_info).view(-1, self.k_cls, 3)

        return features, pred, offset, theta_cls, theta_offset, width_reg

    def pointnn_encoder_with_features(self, xyz, features):
        """Modified Point-NN encoder that uses external features instead of
        PosE_Initial.

        Args:
            xyz: [B, N, 3] point coordinates
            features: [B, N, C] external features (from CNN)

        Returns:
            aggregated: [B, C_out] aggregated features
        """
        # Get encoder components
        enc = self.pointnn_encoder.EncNP if hasattr(
            self.pointnn_encoder, 'EncNP') else self.pointnn_encoder

        # Skip raw_point_embed, use CNN features directly
        # FPS_kNN expects:
        #   xyz: [B, 3, N] coordinates
        #   x: [B, N, C] features (note: N is the point dimension!)
        xyz = xyz.permute(0, 2, 1).contiguous()  # [B, N, 3] -> [B, 3, N]
        x = features  # Already [B, N, C], keep as-is for FPS_kNN

        # Multi-stage hierarchy
        for i in range(enc.num_stages):
            # FPS, kNN
            lc_xyz, lc_x, knn_xyz, knn_x = enc.FPS_kNN_list[i](xyz, x)
            # Local Geometry Aggregation (non-parametric)
            knn_x_w = enc.LGA_list[i](lc_xyz, lc_x, knn_xyz, knn_x)
            # Pooling (non-parametric) - returns [B, out_dim, G]
            x = enc.Pooling_list[i](knn_x_w)
            # Pooling returns [B, out_dim, G], but FPS_kNN expects [B, N, C]
            # So we need to permute: [B, out_dim, G] -> [B, G, out_dim]
            x = x.permute(0, 2, 1).contiguous()
            # Update xyz for next stage: lc_xyz is [B, G, 3], convert to [B, 3, G]
            xyz = lc_xyz.permute(0, 2, 1).contiguous()

        # Global pooling
        # x is [B, G, C] at this point, need [B, C, G] for max/mean
        x = x.permute(0, 2, 1).contiguous()  # [B, G, C] -> [B, C, G]
        x = x.max(-1)[0] + x.mean(-1)
        return x


# For compatibility with existing code
def create_hybrid_model(k_cls, **kwargs):
    """Factory function to create HybridPointNN model."""
    return HybridPointNNGraspNet(k_cls=k_cls, **kwargs)
