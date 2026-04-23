"""Unified Patch Multi-Grasp Net.

Supports flexible switching between:
- Geometry encoders: PointMLP, SE(3)-VN, SE(3)-Transformer
- Fusion strategies: Hyper-gMLP, Perceiver, Gated

Author: PatchGrasp Team
"""

import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resnet import BasicBlock, CoordResNet
from .pointmlp import Model as PointMLP
from .fusion_modules import (HypergMLPHierarchicalFusion,
                             PerceiverHierarchicalFusion,
                             GatedHierarchicalFusion)
from .detr_head import GroupDETRGraspHead
from .gradient_reversal import GradientReversal


class PointMLPGeometryEncoder(nn.Module):
    """PointMLP-based Geometry Encoder Wraps the existing PointMLP to provide
    multi-scale features."""

    def __init__(self,
                 in_dim=6,
                 num_points=512,
                 embed_dim=64,
                 num_stages=4,
                 dim_expansion=2,
                 target_dims=[64, 128, 256, 256]):
        super().__init__()

        self.num_stages = num_stages
        self.embed_dim = embed_dim

        # PointMLP stages
        self.pointmlp = PointMLP(in_dim=in_dim,
                                 feature_dim=None,
                                 points=num_points,
                                 embed_dim=embed_dim,
                                 groups=1,
                                 res_expansion=0.25,
                                 activation='relu',
                                 bias=False,
                                 use_xyz=False,
                                 normalize='anchor',
                                 dim_expansion=[dim_expansion] * num_stages,
                                 pre_blocks=[2] * num_stages,
                                 pos_blocks=[2] * num_stages,
                                 k_neighbors=[24] * num_stages,
                                 reducers=[2] * num_stages)

        # Projection layers to match target_dims
        actual_dims = [
            embed_dim * (dim_expansion**(i + 1)) for i in range(num_stages)
        ]
        self.proj_layers = nn.ModuleList()
        for actual_d, target_d in zip(actual_dims, target_dims):
            if actual_d != target_d:
                self.proj_layers.append(nn.Linear(actual_d, target_d))
            else:
                self.proj_layers.append(nn.Identity())

    def forward(self, points):
        """
        Args:
            points: (B, N, 6) - xyz + features

        Returns:
            List[Tensor]: Multi-scale geometry features, each (B, N_i, target_C_i)
        """
        # points: (B, N, 6) -> (B, 6, N) for PointMLP
        x = points.transpose(1, 2).contiguous()
        xyz = points[..., :3]

        # Embedding
        f = self.pointmlp.embedding(x)  # (B, C, N)

        feats = []
        for i in range(self.num_stages):
            # Local grouping and processing
            xyz, grouped_x = self.pointmlp.local_grouper_list[i](xyz,
                                                                 f.permute(
                                                                     0, 2, 1))
            x_processed = self.pointmlp.pre_blocks_list[i](grouped_x)
            x_out = self.pointmlp.pos_blocks_list[i](x_processed)  # (B, C, N')

            # Project to target dimension
            feat = x_out.permute(0, 2, 1)  # (B, N', C)
            feat = self.proj_layers[i](feat)  # (B, N', target_C)
            feats.append(feat)

            # Prepare for next stage
            f = x_out

        return feats


class UnifiedGraspHead(nn.Module):
    """Unified Grasp Prediction Head.

    Predicts grasp parameters from fused features:
    - theta_cls: Angle classification
    - theta_offset: Angle refinement
    - width_reg: Gripper width
    - anchor_cls: Anchor classification
    - offset_reg: 3D position offset
    """

    def __init__(self,
                 feat_dim,
                 k_cls,
                 theta_k_cls,
                 dropout_p=0.2,
                 use_info=True):
        super().__init__()

        self.k_cls = k_cls
        self.theta_k_cls = theta_k_cls
        self.use_info = use_info

        neck_dim = 256

        # Theta prediction
        self.theta_cls = nn.Sequential(nn.Linear(feat_dim, neck_dim),
                                       nn.LayerNorm(neck_dim), nn.ReLU(),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))

        self.theta_offset = nn.Sequential(nn.Linear(feat_dim, neck_dim),
                                          nn.LayerNorm(neck_dim), nn.ReLU(),
                                          nn.Dropout(dropout_p),
                                          nn.Linear(neck_dim, theta_k_cls))

        # Width prediction
        self.width_reg = nn.Sequential(nn.Linear(feat_dim, neck_dim),
                                       nn.LayerNorm(neck_dim), nn.ReLU(),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))

        # Info fusion (optional)
        if use_info:
            self.info_layer = nn.Sequential(nn.Linear(2, 32), nn.LayerNorm(32),
                                            nn.ReLU())
            self.feat_fusion = ResMLP(feat_dim + 32, feat_dim)

        # Anchor and offset prediction
        self.anchor_cls = nn.Sequential(nn.Linear(feat_dim, neck_dim),
                                        nn.LayerNorm(neck_dim), nn.ReLU(),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls))

        self.offset_reg = nn.Sequential(nn.Linear(feat_dim, neck_dim),
                                        nn.LayerNorm(neck_dim), nn.ReLU(),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls * 3))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, fused_feat):
        """
        Args:
            fused_feat: (B, feat_dim) pooled feature

        Returns:
            dict: predictions
        """
        # Theta predictions
        theta_cls = self.theta_cls(fused_feat)
        theta_offset = self.theta_offset(fused_feat)
        width_reg = self.width_reg(fused_feat)

        # Info fusion
        if self.use_info:
            # Get grasp info from theta predictions
            with torch.no_grad():
                info = self._get_grasp_infos(theta_cls, theta_offset, width_reg)
            info_feat = self.info_layer(info)
            fused_feat = self.feat_fusion(
                fused_feat, torch.cat([fused_feat, info_feat], dim=-1))

        # Final predictions
        pred = self.anchor_cls(fused_feat)
        offset = self.offset_reg(fused_feat).view(-1, self.k_cls, 3)

        return {
            'theta_cls': theta_cls,
            'theta_offset': theta_offset,
            'width_reg': width_reg,
            'anchor_cls': pred,
            'offset_reg': offset
        }

    @staticmethod
    def _get_grasp_infos(theta_cls, theta_offset, width_reg):
        """Get grasp info for feature fusion."""
        eps = 1e-6
        anchors = theta_cls.sigmoid().clip(eps, 1 - eps).max(1)[1].unsqueeze(1)
        da = torch.gather(theta_offset.clip(-0.5, 0.5), dim=1, index=anchors)
        w = torch.gather(width_reg, dim=1, index=anchors)
        theta_range = torch.pi
        anchor_step = theta_range / theta_cls.shape[1]
        theta = anchor_step * (anchors + da + 0.5) - theta_range / 2
        return torch.cat([theta, w], dim=1)


class ResMLP(nn.Module):
    """Residual MLP block."""

    def __init__(self, in_dim, out_dim, expand=0.25):
        super().__init__()
        neck_dim = int(expand * out_dim)
        self.net = nn.Sequential(nn.Linear(in_dim, neck_dim),
                                 nn.LayerNorm(neck_dim), nn.ReLU(),
                                 nn.Linear(neck_dim, out_dim),
                                 nn.LayerNorm(out_dim))

    def forward(self, x1, x2):
        return F.relu(x1 + self.net(x2), inplace=True)


def build_domain_classifier(in_dim, dropout_p, neck_dim=256):
    return nn.Sequential(nn.Linear(in_dim, neck_dim), nn.LayerNorm(neck_dim),
                         nn.ReLU(inplace=True), nn.Dropout(dropout_p),
                         nn.Linear(neck_dim, 2))


class UnifiedPatchMultiGraspNet(nn.Module):
    """Unified Patch Multi-Grasp Net.

    Flexible architecture supporting:
    - Multiple geometry encoders (PointMLP, SE3-VN, SE3-Trans)
    - Multiple fusion strategies (Hyper-gMLP, Perceiver, Gated)

    Args:
        k_cls: Number of anchor classes
        theta_k_cls: Number of theta bins
        feat_dim: Feature dimension (default: 256)
        anchor_w: Anchor width (default: 100.0)
        geometry_encoder: 'pointmlp' | 'se3_vn' | 'se3_trans'
        fusion_type: 'hyper_gmlp' | 'perceiver' | 'gated'
        num_points: Number of points for geometry encoder
        embed_dim: Embedding dimension for geometry encoder
        dropout_p: Dropout probability
        use_info: Use info fusion in head
    """

    GEOMETRY_ENCODERS = ['pointmlp', 'se3_vn', 'se3_trans', 'coordresnet']
    FUSION_TYPES = ['hyper_gmlp', 'perceiver', 'gated', 'none']

    def __init__(self,
                 k_cls,
                 theta_k_cls=6,
                 feat_dim=256,
                 anchor_w=100.0,
                 geometry_encoder='pointmlp',
                 fusion_type='hyper_gmlp',
                 num_points=512,
                 embed_dim=64,
                 dropout_p=0.2,
                 use_info=True,
                 use_grl=False,
                 grl_alpha=1.0,
                 use_detr_head=False,
                 detr_num_queries=32,
                 detr_group_size=4):
        super().__init__()

        self.k_cls = k_cls
        self.theta_k_cls = theta_k_cls
        self.feat_dim = feat_dim
        self.anchor_w = anchor_w
        self.use_grl = use_grl
        self.use_detr_head = use_detr_head

        # Validate options
        if geometry_encoder not in self.GEOMETRY_ENCODERS:
            raise ValueError(
                f'geometry_encoder must be one of {self.GEOMETRY_ENCODERS}')
        if fusion_type not in self.FUSION_TYPES:
            raise ValueError(f'fusion_type must be one of {self.FUSION_TYPES}')

        logging.info(f'Initializing UnifiedPatchMultiGraspNet:')
        logging.info(f'  Geometry encoder: {geometry_encoder}')
        logging.info(f'  Fusion type: {fusion_type}')
        logging.info(f'  Feature dim: {feat_dim}')
        logging.info(f'  Num points: {num_points}')
        logging.info(f'  Use DETR head: {use_detr_head}')
        logging.info(f'  Use GRL: {use_grl}')
        if use_detr_head:
            logging.info(f'    DETR queries: {detr_num_queries}')
            logging.info(f'    DETR group size: {detr_group_size}')

        # Feature dimensions
        vis_dims = [feat_dim // 4, feat_dim // 2, feat_dim, feat_dim]

        # Visual Stream: CoordResNet (only needed for visual or fusion modes)
        if geometry_encoder == 'coordresnet' or fusion_type != 'none':
            self.visual_encoder = CoordResNet(block=BasicBlock,
                                              in_dim=6,
                                              num_planes=vis_dims,
                                              num_blocks=[2, 2, 2, 2],
                                              dedifferential=True,
                                              gated=True)
        else:
            self.visual_encoder = None

        # Geometry Stream (only needed for non-coordresnet or fusion modes)
        if geometry_encoder == 'pointmlp':
            self.geometry_encoder = PointMLPGeometryEncoder(
                in_dim=6,
                num_points=num_points,
                embed_dim=embed_dim,
                num_stages=4,
                target_dims=vis_dims  # Match visual dims
            )
        elif geometry_encoder == 'coordresnet':
            # coordresnet mode: visual-only, no geometry encoder needed
            logging.info(
                "  'coordresnet' uses visual-only mode (no geometry encoder)")
            self.geometry_encoder = None
        elif geometry_encoder == 'se3_vn':
            # Placeholder - will be implemented in se3_encoder.py
            raise NotImplementedError(
                "SE3-VN encoder not yet implemented. Use 'pointmlp' for now.")
        elif geometry_encoder == 'se3_trans':
            # Placeholder - will be implemented in se3_encoder.py
            raise NotImplementedError(
                "SE3-Transformer encoder not yet implemented. Use 'pointmlp' for now."
            )

        # Fusion Module
        # Both visual and geometry features now have the same dims
        logging.info(f'  Feature dims (visual & geometry): {vis_dims}')

        if fusion_type == 'none':
            logging.info(f'  Using single-stream mode (no fusion)')
            self.fusion = None
            # Mark single-stream mode: coordresnet uses visual, others use geometry
            if geometry_encoder == 'coordresnet':
                self._single_stream_mode = 'visual'
            else:
                self._single_stream_mode = 'geometry'
        elif fusion_type == 'hyper_gmlp':
            self.fusion = HypergMLPHierarchicalFusion(vis_dims, vis_dims)
        elif fusion_type == 'perceiver':
            self.fusion = PerceiverHierarchicalFusion(vis_dims, vis_dims)
        elif fusion_type == 'gated':
            self.fusion = GatedHierarchicalFusion(vis_dims, vis_dims)

        self.num_feature_scales = len(vis_dims)
        self.multiscale_token_projs = nn.ModuleList([
            nn.Identity() if dim == feat_dim else nn.Linear(dim, feat_dim)
            for dim in vis_dims
        ])
        self.multiscale_level_embeds = nn.Parameter(
            torch.zeros(1, self.num_feature_scales, feat_dim))

        # Keep DETR memory compact by capping each stage to a fixed token budget.
        self.max_detr_tokens_per_stage = 64

        if not use_detr_head:
            self.multiscale_pool_fusion = ResMLP(
                feat_dim * self.num_feature_scales, feat_dim)

        # Grasp Head
        if use_detr_head:
            # Group DETR head (predicts angles, widths, offsets directly)
            self.grasp_head = GroupDETRGraspHead(feat_dim=feat_dim,
                                                 num_queries=detr_num_queries,
                                                 group_size=detr_group_size,
                                                 query_dim=256,
                                                 num_decoder_layers=3)
        else:
            # Traditional MLP head
            self.grasp_head = UnifiedGraspHead(feat_dim=feat_dim,
                                               k_cls=k_cls,
                                               theta_k_cls=theta_k_cls,
                                               dropout_p=dropout_p,
                                               use_info=use_info)

        if self.use_grl:
            domain_input_dim = (self.grasp_head.query_dim
                                if use_detr_head else feat_dim)
            self.grl = GradientReversal(alpha=grl_alpha)
            self.domain_classifier = build_domain_classifier(
                domain_input_dim, dropout_p)

        self._init_weights()

    def set_grl_alpha(self, alpha):
        if self.use_grl:
            self.grl.set_alpha(alpha)

    def _forward_domain_classifier(self, feat):
        return self.domain_classifier(self.grl(feat))

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _pool_token_sequence(tokens, max_tokens=None):
        """Downsample long token sequences while preserving channel dim."""
        if max_tokens is None or tokens.size(1) <= max_tokens:
            return tokens

        pooled = F.adaptive_avg_pool1d(tokens.transpose(1, 2), max_tokens)
        return pooled.transpose(1, 2).contiguous()

    def _prepare_multiscale_tokens(self, fused_feats, max_tokens=None):
        """Project heterogeneous stage features into a shared token space."""
        multiscale_tokens = []

        for stage_idx, (feat, proj) in enumerate(
                zip(fused_feats, self.multiscale_token_projs)):
            if feat.dim() == 4:
                stage_tokens = feat.flatten(2).permute(0, 2, 1).contiguous()
            else:
                stage_tokens = feat

            stage_tokens = proj(stage_tokens)
            stage_tokens = self._pool_token_sequence(stage_tokens, max_tokens)
            stage_tokens = (
                stage_tokens +
                self.multiscale_level_embeds[:, stage_idx:stage_idx + 1])
            multiscale_tokens.append(stage_tokens)

        return multiscale_tokens

    def forward(self, patches, points):
        """Forward pass.

        Args:
            patches: (B, 64, 64, 6) RGB-D patches
            points: (B, N, 6) Point cloud (xyz + features)

        Returns:
            dict: predictions (format depends on use_detr_head)
        """
        # Single-stream mode optimization: skip unnecessary encoder
        if self.fusion is None and hasattr(self, '_single_stream_mode'):
            if self._single_stream_mode == 'visual':
                # Visual-only mode: only compute visual features
                patches = patches.permute(0, 3, 1, 2).contiguous()
                visual_feats = self.visual_encoder(patches)
                fused_feats = visual_feats
                # Dummy geom_feats for compatibility
                geom_feats = visual_feats
            else:
                # Geometry-only mode: only compute geometry features
                geom_feats = self.geometry_encoder(points)
                fused_feats = geom_feats
                # Dummy visual_feats for compatibility
                visual_feats = geom_feats
        else:
            # Fusion mode: compute both
            assert self.visual_encoder is not None and self.geometry_encoder is not None, \
                'Fusion mode requires both visual and geometry encoders'
            # Visual features (multi-scale)
            patches = patches.permute(0, 3, 1, 2).contiguous()
            visual_feats = self.visual_encoder(patches)  # List[Tensor]

            # Geometry features (multi-scale)
            geom_feats = self.geometry_encoder(points)  # List[Tensor]

            # Fusion
            fused_feats = self.fusion(visual_feats, geom_feats)  # List[Tensor]

        if self.use_detr_head:
            # Build compact multi-scale memory instead of only using the last
            # stage. Early high-resolution features are pooled to keep memory
            # length bounded.
            multiscale_tokens = self._prepare_multiscale_tokens(
                fused_feats, max_tokens=self.max_detr_tokens_per_stage)
            final_feat = torch.cat(multiscale_tokens, dim=1)
        else:
            # Aggregate all scales before the MLP head so coarse and fine cues
            # can jointly contribute to anchor classification and offsets.
            multiscale_tokens = self._prepare_multiscale_tokens(fused_feats)
            pooled_scales = [tokens.mean(dim=1) for tokens in multiscale_tokens]
            final_feat = self.multiscale_pool_fusion(
                pooled_scales[-1], torch.cat(pooled_scales, dim=-1))

        # Grasp prediction
        predictions = self.grasp_head(final_feat)

        if self.use_grl and self.training:
            domain_feat = (predictions['query_features']
                           if self.use_detr_head else final_feat)
            predictions['source_cls'] = self._forward_domain_classifier(
                domain_feat)

        # Also return intermediate features for potential auxiliary losses
        predictions['visual_feats'] = visual_feats
        predictions['fused_feats'] = fused_feats
        predictions['multiscale_tokens'] = multiscale_tokens

        return predictions


def test_unified_graspnet():
    """Unit test for UnifiedPatchMultiGraspNet."""
    print('Testing UnifiedPatchMultiGraspNet...')

    # Check CUDA
    if not torch.cuda.is_available():
        print('CUDA not available, skipping test')
        return

    device = torch.device('cuda')

    # Test configurations
    configs = [
        {
            'geometry_encoder': 'pointmlp',
            'fusion_type': 'hyper_gmlp'
        },
        {
            'geometry_encoder': 'pointmlp',
            'fusion_type': 'perceiver'
        },
        {
            'geometry_encoder': 'pointmlp',
            'fusion_type': 'gated'
        },
    ]

    for config in configs:
        print(f'\nTesting: {config}')

        model = UnifiedPatchMultiGraspNet(k_cls=49,
                                          theta_k_cls=6,
                                          feat_dim=256,
                                          **config).to(device).eval()

        # Dummy input on GPU
        patches = torch.randn(2, 64, 64, 6, device=device)
        points = torch.randn(2, 512, 6, device=device)

        # Forward
        with torch.no_grad():
            outputs = model(patches, points)

        # Check outputs
        assert 'theta_cls' in outputs
        assert 'theta_offset' in outputs
        assert 'width_reg' in outputs
        assert 'anchor_cls' in outputs
        assert 'offset_reg' in outputs

        assert outputs['theta_cls'].shape == (2, 6)
        assert outputs['theta_offset'].shape == (2, 6)
        assert outputs['width_reg'].shape == (2, 6)
        assert outputs['anchor_cls'].shape == (2, 49)
        assert outputs['offset_reg'].shape == (2, 49, 3)

        print(f'  ✓ Output shapes correct')

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f'  ✓ Total parameters: {num_params:,}')

        # Test backward (briefly)
        patches_grad = patches.clone().requires_grad_(True)
        points_grad = points.clone().requires_grad_(True)
        outputs_grad = model(patches_grad, points_grad)
        loss = outputs_grad['anchor_cls'].sum()
        loss.backward()
        assert patches_grad.grad is not None
        print(f'  ✓ Backward pass successful')

    print('\n✓ All tests passed!')


if __name__ == '__main__':
    test_unified_graspnet()
