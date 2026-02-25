# Point-NN based Grasp Network with Prototype-based Soft Regression
import logging
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .localgraspnet import LinearLNReLU, get_grasp_infos
from .pointnn import Point_NN


class FeatureMemoryBank(nn.Module):
    """Memory bank to store feature prototypes for prototype-based soft regression.
    
    Stores (feature, delta_t) pairs for offset and width regression via feature
    similarity interpolation.
    
    Note: Inherits from nn.Module so it can be saved/loaded with model.state_dict()
    """

    def __init__(self, feature_dim, max_size=50000, device='cuda'):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_size = max_size
        self.device = device
        # Register buffers for persistent storage
        self.register_buffer('features_buffer', torch.zeros(0, feature_dim))
        self.register_buffer('offsets_buffer', torch.zeros(0, 1, 3))
        self.register_buffer('widths_buffer', torch.zeros(0, 1))
        self.register_buffer('theta_offsets_buffer', torch.zeros(0, 1))
        self.register_buffer('anchor_cls_buffer', torch.zeros(0, 1))
        self.register_buffer('size_buffer', torch.tensor(0, dtype=torch.long))
        self.reset()

    def reset(self):
        """Reset the memory bank."""
        self.features_list = []  # Temporary list for batched adding
        self.offsets_list = []
        self.widths_list = []
        self.theta_offsets_list = []
        self.anchor_cls_list = []
        self._size = 0
        # Also reset buffers
        self.features_buffer = torch.zeros(0, self.feature_dim)
        self.offsets_buffer = torch.zeros(0, 1, 3)
        self.widths_buffer = torch.zeros(0, 1)
        self.theta_offsets_buffer = torch.zeros(0, 1)
        self.anchor_cls_buffer = torch.zeros(0, 1)
        self.size_buffer = torch.tensor(0, dtype=torch.long)

    @property
    def size(self):
        """Return current size of memory bank."""
        return self._size

    def add(self, features, offsets, widths, theta_offsets, anchor_cls):
        """Add samples to memory bank.
        
        Args:
            features: [B, feature_dim] tensor
            offsets: [B, k_cls, 3] tensor
            widths: [B, theta_k_cls] tensor
            theta_offsets: [B, theta_k_cls] tensor
            anchor_cls: [B, k_cls] tensor
        """
        # Detach and move to CPU to save GPU memory
        features = features.detach().cpu()
        offsets = offsets.detach().cpu()
        widths = widths.detach().cpu()
        theta_offsets = theta_offsets.detach().cpu()
        anchor_cls = anchor_cls.detach().cpu()

        self.features_list.append(features)
        self.offsets_list.append(offsets)
        self.widths_list.append(widths)
        self.theta_offsets_list.append(theta_offsets)
        self.anchor_cls_list.append(anchor_cls)

        self._size += features.shape[0]

        # Remove oldest samples if exceeding max_size
        if self._size > self.max_size:
            self._remove_oldest(self._size - self.max_size)

    def _remove_oldest(self, n):
        """Remove n oldest samples from memory bank."""
        removed = 0
        while removed < n and len(self.features_list) > 0:
            batch_size = self.features_list[0].shape[0]
            if removed + batch_size <= n:
                self.features_list.pop(0)
                self.offsets_list.pop(0)
                self.widths_list.pop(0)
                self.theta_offsets_list.pop(0)
                self.anchor_cls_list.pop(0)
                removed += batch_size
            else:
                # Partial removal from first batch
                keep = removed + batch_size - n
                self.features_list[0] = self.features_list[0][keep:]
                self.offsets_list[0] = self.offsets_list[0][keep:]
                self.widths_list[0] = self.widths_list[0][keep:]
                self.theta_offsets_list[0] = self.theta_offsets_list[0][keep:]
                self.anchor_cls_list[0] = self.anchor_cls_list[0][keep:]
                removed = n
        self._size -= removed

    def get_all(self):
        """Get all stored prototypes."""
        if self._size == 0:
            return None, None, None, None, None

        features = torch.cat(self.features_list, dim=0).to(self.device)
        offsets = torch.cat(self.offsets_list, dim=0).to(self.device)
        widths = torch.cat(self.widths_list, dim=0).to(self.device)
        theta_offsets = torch.cat(self.theta_offsets_list, dim=0).to(self.device)
        anchor_cls = torch.cat(self.anchor_cls_list, dim=0).to(self.device)

        return features, offsets, widths, theta_offsets, anchor_cls

    def save(self, path):
        """Save memory bank to file (legacy method, now use state_dict)."""
        if self._size == 0:
            return
        data = {
            'features': torch.cat(self.features_list, dim=0),
            'offsets': torch.cat(self.offsets_list, dim=0),
            'widths': torch.cat(self.widths_list, dim=0),
            'theta_offsets': torch.cat(self.theta_offsets_list, dim=0),
            'anchor_cls': torch.cat(self.anchor_cls_list, dim=0),
        }
        torch.save(data, path)

    def load(self, path):
        """Load memory bank from file (legacy method, now use load_state_dict)."""
        data = torch.load(path, map_location='cpu')
        self.features_list = [data['features']]
        self.offsets_list = [data['offsets']]
        self.widths_list = [data['widths']]
        self.theta_offsets_list = [data['theta_offsets']]
        self.anchor_cls_list = [data['anchor_cls']]
        self._size = data['features'].shape[0]

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        """Override state_dict to include memory bank data."""
        state = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        if self._size > 0:
            state['memory_features'] = torch.cat(self.features_list, dim=0)
            state['memory_offsets'] = torch.cat(self.offsets_list, dim=0)
            state['memory_widths'] = torch.cat(self.widths_list, dim=0)
            state['memory_theta_offsets'] = torch.cat(self.theta_offsets_list, dim=0)
            state['memory_anchor_cls'] = torch.cat(self.anchor_cls_list, dim=0)
            state['memory_size'] = torch.tensor(self._size, dtype=torch.long)
        return state

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Override load_state_dict to restore memory bank data."""
        # Extract memory bank data if present
        if 'memory_features' in state_dict:
            self.features_list = [state_dict.pop('memory_features')]
            self.offsets_list = [state_dict.pop('memory_offsets')]
            self.widths_list = [state_dict.pop('memory_widths')]
            self.theta_offsets_list = [state_dict.pop('memory_theta_offsets')]
            self.anchor_cls_list = [state_dict.pop('memory_anchor_cls')]
            self._size = int(state_dict.pop('memory_size').item())
        # Call parent load_state_dict for buffers
        super().load_state_dict(state_dict, strict=strict, assign=assign)


class PointNNMultiGraspNet(nn.Module):
    """Point-NN based grasp network with prototype-based soft regression.
    
    Uses non-parametric Point-NN for feature extraction (no trainable params)
    and simple linear parametric heads for prediction.
    
    Following Point-NN paper: the encoder is completely non-parametric.
    Only the final regression heads have trainable parameters.
    """

    def __init__(self,
                 k_cls,
                 in_dim=6,
                 points=512,
                 theta_k_cls=6,
                 embed_dim=256,
                 anchor_w=100.0,
                 dropout_p=0.2,
                 use_info=False,  # Disabled by default to keep it simple
                 k_neighbors=16,
                 memory_bank_size=50000,
                 top_k_prototypes=500,
                 temperature=0.1,
                 use_mlp_heads=False):  # Use MLP heads instead of simple linear
        super().__init__()
        self.k_cls = k_cls
        self.theta_k_cls = theta_k_cls
        self.anchor_w = anchor_w
        self.dropout_p = dropout_p
        self.in_dim = in_dim
        self.use_info = use_info
        self.top_k_prototypes = top_k_prototypes
        self.temperature = temperature
        self.use_mlp_heads = use_mlp_heads

        logging.info(f'PointNNGraspNet use_info is set to {use_info}')
        logging.info(f'PointNNGraspNet with embed_dim == {embed_dim}')
        logging.info(f'Use MLP heads: {use_mlp_heads}')
        logging.info(f'Memory bank size: {memory_bank_size}')
        logging.info(f'Top-k prototypes: {top_k_prototypes}')
        logging.info(f'Softmax temperature: {temperature}')

        # Non-parametric Point-NN encoder (NO trainable parameters)
        # Point-NN multiplies embed_dim by 2 each stage
        # Ensure embed_dim is divisible by 6 (in_dim * 2 = 3 * 2 = 6)
        # This is required by PosE_Initial which generates in_dim * feat_dim * 2 features
        embed_dim_adjusted = (embed_dim // 6) * 6
        if embed_dim_adjusted == 0:
            embed_dim_adjusted = 6
        if embed_dim_adjusted != embed_dim:
            logging.warning(f'embed_dim {embed_dim} adjusted to {embed_dim_adjusted} to be divisible by 6')
        
        self.pointnn = Point_NN(input_points=points,
                                num_stages=4,
                                embed_dim=embed_dim_adjusted,
                                k_neighbors=k_neighbors,
                                beta=1000,
                                alpha=100)
        logging.info(f'Point-NN k_neighbors: {k_neighbors}')

        # Feature dimension after Point-NN
        # embed_dim * 2^4 (doubled each stage for 4 stages)
        point_feat_dim = embed_dim_adjusted * (2**4)
        logging.info(f'point_feat_dim: {point_feat_dim}')

        # Following Point-NN paper: use simple linear layers as parametric heads
        # But optionally use small MLP for better regression performance
        # This ensures the encoder remains non-parametric

        if self.use_mlp_heads:
            # Small MLP heads (similar to PointPN version)
            mid_dim = 512
            neck_dim = 256
            self.theta_cls = nn.Sequential(
                nn.LayerNorm(point_feat_dim),
                nn.Linear(point_feat_dim, neck_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_p),
                nn.Linear(neck_dim, theta_k_cls)
            )
            self.theta_offset = nn.Sequential(
                nn.LayerNorm(point_feat_dim),
                nn.Linear(point_feat_dim, neck_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_p),
                nn.Linear(neck_dim, theta_k_cls)
            )
            self.width_reg = nn.Sequential(
                nn.LayerNorm(point_feat_dim),
                nn.Linear(point_feat_dim, neck_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_p),
                nn.Linear(neck_dim, theta_k_cls)
            )
            self.anchor_cls_head = nn.Sequential(
                nn.LayerNorm(point_feat_dim),
                nn.Linear(point_feat_dim, neck_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_p),
                nn.Linear(neck_dim, k_cls)
            )
            self.offset_reg_head = nn.Sequential(
                nn.LayerNorm(point_feat_dim),
                nn.Linear(point_feat_dim, neck_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_p),
                nn.Linear(neck_dim, k_cls * 3)
            )
        else:
            # Simple linear heads (parametric part) - original Point-NN style
            self.theta_cls = nn.Linear(point_feat_dim, theta_k_cls)
            self.theta_offset = nn.Linear(point_feat_dim, theta_k_cls)
            self.width_reg = nn.Linear(point_feat_dim, theta_k_cls)
            self.anchor_cls_head = nn.Linear(point_feat_dim, k_cls)
            self.offset_reg_head = nn.Linear(point_feat_dim, k_cls * 3)

        # Anchor classification and offset regression heads
        if self.use_info:
            info_dim = 2
            if self.use_mlp_heads:
                self.info_layer = nn.Sequential(
                    nn.Linear(info_dim, 32),
                    nn.LayerNorm(32),
                    nn.ReLU(inplace=True)
                )
                self.feat_layer = nn.Sequential(
                    nn.Linear(point_feat_dim + 32, point_feat_dim),
                    nn.LayerNorm(point_feat_dim),
                    nn.ReLU(inplace=True)
                )
            else:
                self.info_layer = nn.Linear(info_dim, 32)
                self.feat_layer = nn.Linear(point_feat_dim + 32, point_feat_dim)

        # Memory bank for prototype-based soft regression
        self.memory_bank = FeatureMemoryBank(point_feat_dim,
                                             max_size=memory_bank_size)

        # Initialize weights
        self._init_weights()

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

    def extract_features(self, points):
        """Extract features using Point-NN (non-parametric).
        
        Args:
            points: [B, N, in_dim] tensor with xyz at points[..., 3:6] or [B, N, 3] for pure xyz
        
        Returns:
            features: [B, point_feat_dim] Point-NN features (non-parametric)
        """
        # Point-NN takes xyz coordinates [B, N, 3]
        # Point_NN.forward() internally permutes to [B, 3, N]
        # Handle both 3D (xyz only) and 6D (xyz + other features) inputs
        if points.shape[-1] == 3:
            xyz = points.contiguous()
        elif points.shape[-1] >= 6:
            xyz = points[..., 3:6].contiguous()
        else:
            raise ValueError(f"Expected input with 3 or 6+ dimensions, got {points.shape[-1]}")

        # Non-parametric feature extraction (NO trainable parameters)
        # Point-NN encoder uses FPS, kNN, and geometric aggregation only
        with torch.no_grad():
            features = self.pointnn(xyz)  # [B, point_feat_dim]

        return features

    def forward_train(self, points, update_memory=True):
        """Forward pass during training with memory bank updates.
        
        Args:
            points: [B, N, in_dim] input point cloud
            update_memory: whether to update memory bank with current batch
        
        Returns:
            Dictionary containing predictions and features
        """
        # Extract features (non-parametric Point-NN)
        features = self.extract_features(points)  # [B, point_feat_dim]

        # Get theta predictions
        theta_cls = self.theta_cls(features)
        theta_offset = self.theta_offset(features)
        width_reg = self.width_reg(features)

        # Apply info layer if enabled
        if self.use_info:
            info = get_grasp_infos(theta_cls, theta_offset, width_reg)
            info = self.info_layer(info)
            features_info = self.feat_layer(torch.cat([features, info], 1))
        else:
            features_info = features

        # Get anchor classification and offset regression
        pred = self.anchor_cls_head(features_info)
        offset = self.offset_reg_head(features_info).view(-1, self.k_cls, 3)

        # Update memory bank if requested
        if update_memory and self.training:
            # Create pseudo-labels from current predictions
            with torch.no_grad():
                pred_sigmoid = torch.sigmoid(pred)
                pred_binary = (pred_sigmoid > 0.5).float()
                width_norm = torch.sigmoid(width_reg)  # Normalize to [0, 1]

            self.memory_bank.add(features, offset, width_norm, theta_offset,
                                 pred_binary)

        return {
            'features': features,
            'pred': pred,
            'offset': offset,
            'theta_cls': theta_cls,
            'theta_offset': theta_offset,
            'width_reg': width_reg
        }

    def prototype_soft_regression(self, features):
        """Prototype-based soft regression for offset and width prediction.
        
        Uses feature similarity to retrieve prototypes from memory bank and
        performs soft regression via similarity-weighted interpolation.
        
        Args:
            features: [B, point_feat_dim] query features from Point-NN
        
        Returns:
            pred: [B, k_cls] anchor classification scores
            offset: [B, k_cls, 3] offset regression
            width_reg: [B, theta_k_cls] width regression
        """
        if self.memory_bank.size == 0:
            # Fallback to parametric heads if memory bank is empty
            if self.use_info:
                theta_cls = self.theta_cls(features)
                theta_offset = self.theta_offset(features)
                width_reg = self.width_reg(features)
                info = get_grasp_infos(theta_cls, theta_offset, width_reg)
                info = self.info_layer(info)
                features_info = self.feat_layer(torch.cat([features, info], 1))
            else:
                features_info = features

            pred = self.anchor_cls_head(features_info)
            offset = self.offset_reg_head(features_info).view(
                -1, self.k_cls, 3)
            return pred, offset, self.width_reg(features)

        # Get all prototypes from memory bank
        proto_features, proto_offsets, proto_widths, proto_theta_offsets, proto_anchor_cls = \
            self.memory_bank.get_all()

        # Compute cosine similarity between query features and prototypes
        # [B, 1, D] x [1, N, D] -> [B, N]
        features_norm = F.normalize(features, p=2, dim=1)
        proto_features_norm = F.normalize(proto_features, p=2, dim=1)
        similarity = torch.matmul(features_norm,
                                  proto_features_norm.T)  # [B, N]

        # Apply temperature scaling
        similarity = similarity / self.temperature

        # Get top-k most similar prototypes for efficiency
        if proto_features.shape[0] > self.top_k_prototypes:
            topk_sim, topk_idx = torch.topk(similarity,
                                            self.top_k_prototypes,
                                            dim=1)
            # Recompute similarity weights for top-k
            weights = F.softmax(topk_sim, dim=1)  # [B, K]

            # Gather top-k prototypes
            B = features.shape[0]
            K = self.top_k_prototypes

            # Index into prototypes [B, K, ...]
            topk_offsets = proto_offsets[topk_idx]  # [B, K, k_cls, 3]
            topk_widths = proto_widths[topk_idx]  # [B, K, theta_k_cls]
            topk_anchor_cls = proto_anchor_cls[topk_idx]  # [B, K, k_cls]
        else:
            # Use all prototypes
            weights = F.softmax(similarity, dim=1)  # [B, N]
            topk_offsets = proto_offsets.unsqueeze(0).expand(
                features.shape[0], -1, -1, -1)  # [B, N, k_cls, 3]
            topk_widths = proto_widths.unsqueeze(0).expand(
                features.shape[0], -1, -1)  # [B, N, theta_k_cls]
            topk_anchor_cls = proto_anchor_cls.unsqueeze(0).expand(
                features.shape[0], -1, -1)  # [B, N, k_cls]

        # Soft regression: weighted average of prototype values
        # [B, K, 1, 1] * [B, K, k_cls, 3] -> [B, k_cls, 3]
        weights_expanded = weights.unsqueeze(-1).unsqueeze(-1)
        offset = (weights_expanded * topk_offsets).sum(dim=1)

        # [B, K, 1] * [B, K, theta_k_cls] -> [B, theta_k_cls]
        weights_width = weights.unsqueeze(-1)
        width_reg = (weights_width * topk_widths).sum(dim=1)

        # For classification, use weighted average of prototype labels
        weights_cls = weights.unsqueeze(-1)  # [B, K, 1]
        pred = (weights_cls * topk_anchor_cls).sum(dim=1)  # [B, k_cls]

        return pred, offset, width_reg

    def forward(self, points, patches=None, use_prototype=False):
        """Forward pass.
        
        Args:
            points: [B, N, in_dim] input point cloud
            patches: not used, for compatibility
            use_prototype: whether to use prototype-based soft regression
        
        Returns:
            features, pred, offset, theta_cls, theta_offset, width_reg
        """
        if self.training or not use_prototype:
            # Training mode: use parametric heads and update memory bank
            output = self.forward_train(points, update_memory=self.training)
            return (output['features'], output['pred'], output['offset'],
                    output['theta_cls'], output['theta_offset'],
                    output['width_reg'])
        else:
            # Inference mode with prototype-based soft regression
            features = self.extract_features(points)

            # Get theta predictions from parametric heads (these are classification)
            theta_cls = self.theta_cls(features)
            theta_offset = self.theta_offset(features)

            # Get offset and width via prototype-based soft regression
            pred, offset, width_reg = self.prototype_soft_regression(features)

            return features, pred, offset, theta_cls, theta_offset, width_reg

    def save_memory_bank(self, path):
        """Save memory bank to file."""
        self.memory_bank.save(path)

    def load_memory_bank(self, path):
        """Load memory bank from file."""
        self.memory_bank.load(path)
