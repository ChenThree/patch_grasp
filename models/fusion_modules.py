"""Fusion Modules for UnifiedPatchMultiGraspNet.

Supports multiple multimodal fusion strategies:
- HypergMLP: Efficient fusion using gMLP + HyperNetwork
- Perceiver: Perceiver IO style with learnable latent tokens
- Gated: Enhanced gated fusion (baseline)

Author: PatchGrasp Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HypergMLPFusion(nn.Module):
    """Hyper-gMLP Fusion Module.

    Combines gMLP (gated MLP) with HyperNetwork for dynamic,
    geometry-conditioned feature fusion.

    Reference:
    - gMLP: "Pay Attention to MLPs" (Liu et al., 2021)
    - HyperNetwork: "HyperNetworks" (Ha et al., 2016)

    Args:
        vis_dim: Visual feature dimension
        geom_dim: Geometry feature dimension
        expansion: Hidden dimension expansion factor (default: 4)
    """

    def __init__(self, vis_dim, geom_dim, expansion=4):
        super().__init__()
        self.vis_dim = vis_dim
        self.geom_dim = geom_dim
        self.hidden_dim = vis_dim * expansion

        # Visual projection: split for SGU (Spatial Gating Unit)
        self.vis_proj_in = nn.Linear(vis_dim, self.hidden_dim * 2)
        self.vis_proj_out = nn.Linear(self.hidden_dim, vis_dim)

        # HyperNetwork: generates gating from geometry
        self.hyper_gate = nn.Sequential(
            nn.Linear(geom_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim),
            nn.GELU(), nn.Linear(self.hidden_dim, self.hidden_dim))

        # LayerNorm for stability
        self.norm = nn.LayerNorm(vis_dim)

    def forward(self, vis_tokens, geom_feat):
        """
        Args:
            vis_tokens: (B, N_vis, vis_dim) visual features as tokens
            geom_feat: (B, N_geom, geom_dim) or (B, geom_dim) geometry features

        Returns:
            fused: (B, N_vis, vis_dim) fused visual features
        """
        B, N, _ = vis_tokens.shape

        # Residual connection
        residual = vis_tokens

        # Project visual features and split for gating
        x = self.vis_proj_in(vis_tokens)  # (B, N, 2*H)
        x, gate = x.chunk(2, dim=-1)  # Each: (B, N, H)

        # HyperNetwork generates geometry-conditioned gate
        if geom_feat.dim() == 3:
            geom_pooled = geom_feat.mean(dim=1)  # (B, geom_dim)
        else:
            geom_pooled = geom_feat

        hyper_gate = self.hyper_gate(geom_pooled).unsqueeze(1)  # (B, 1, H)
        gate = gate * hyper_gate  # Broadcast: (B, N, H) * (B, 1, H)

        # Spatial gating (simplified, no depthwise conv for flexibility)
        # Using channel-wise gating instead for arbitrary sequence length
        gate = torch.sigmoid(gate)

        # Apply gating
        out = x * gate
        out = self.vis_proj_out(out)

        # Residual connection
        return self.norm(out + residual)


class HypergMLPHierarchicalFusion(nn.Module):
    """Hierarchical Hyper-gMLP Fusion.

    Applies Hyper-gMLP fusion at multiple scales (after each stage).
    Supports different visual and geometry feature dimensions per stage.

    Args:
        vis_dims: List of visual feature dimensions per stage
        geom_dims: List of geometry feature dimensions per stage
        expansion: gMLP expansion factor (default: 4)
    """

    def __init__(self,
                 vis_dims=[64, 128, 256, 256],
                 geom_dims=[64, 128, 256, 256],
                 expansion=4):
        super().__init__()
        assert len(vis_dims) == len(geom_dims), \
            f'vis_dims ({len(vis_dims)}) must match geom_dims ({len(geom_dims)})'

        self.num_stages = len(vis_dims)

        # Create fusion module for each stage
        self.fusion_stages = nn.ModuleList([
            HypergMLPFusion(vis_d, geom_d, expansion)
            for vis_d, geom_d in zip(vis_dims, geom_dims)
        ])

        # Geometry feature upsamplers (for dimension matching between stages)
        self.geom_upsamplers = nn.ModuleList()
        for i in range(self.num_stages - 1):
            if geom_dims[i] != geom_dims[i + 1]:
                self.geom_upsamplers.append(
                    nn.Sequential(nn.Linear(geom_dims[i], geom_dims[i + 1]),
                                  nn.LayerNorm(geom_dims[i + 1]), nn.GELU()))
            else:
                self.geom_upsamplers.append(nn.Identity())

    def forward(self, visual_feats, geom_feats):
        """
        Args:
            visual_feats: List[Tensor] [(B,C1,H1,W1), (B,C2,H2,W2), ...]
            geom_feats: List[Tensor] [(B,N1,C1), (B,N2,C2), ...]

        Returns:
            fused_feats: List[Tensor] fused visual features per stage
        """
        assert len(visual_feats) == self.num_stages, \
            f'Expected {self.num_stages} visual features, got {len(visual_feats)}'
        assert len(geom_feats) == self.num_stages, \
            f'Expected {self.num_stages} geometry features, got {len(geom_feats)}'

        fused_feats = []
        current_geom_feats = list(geom_feats)  # Copy for modification

        for i, (vis_f, geom_f, fusion) in enumerate(
                zip(visual_feats, current_geom_feats, self.fusion_stages)):
            B, C, H, W = vis_f.shape

            # Convert visual feature to tokens
            vis_tokens = vis_f.flatten(2).permute(0, 2, 1)  # (B, H*W, C)

            # Fuse
            fused_tokens = fusion(vis_tokens, geom_f)  # (B, H*W, C)

            # Convert back to spatial
            fused_f = fused_tokens.permute(0, 2, 1).reshape(B, C, H, W)
            fused_feats.append(fused_f)

            # Upsample geometry features for next stage
            if i < self.num_stages - 1:
                next_geom = current_geom_feats[i + 1]
                # If dimensions match, add residual from current
                if next_geom.shape[-1] == geom_f.shape[-1]:
                    # Simple addition for same dimension
                    pass
                else:
                    # Project current to match next
                    projected = self.geom_upsamplers[i](geom_f.mean(
                        dim=1, keepdim=True))
                    current_geom_feats[i + 1] = next_geom + projected.expand(
                        -1, next_geom.size(1), -1)

        return fused_feats


class PerceiverBlock(nn.Module):
    """Single Perceiver Block.

    Latent tokens attend to input features, then self-attend among themselves.

    Reference: "Perceiver: General Perception with Iterative Attention"
               (Jaegle et al., 2021)
    """

    def __init__(self, latent_dim, num_heads=8, dropout=0.1):
        super().__init__()

        # Cross-attention: Latents (Q) attend to Inputs (K, V)
        self.cross_attn = nn.MultiheadAttention(latent_dim,
                                                num_heads,
                                                dropout=dropout,
                                                batch_first=True)

        # Self-attention among latents
        self.self_attn = nn.MultiheadAttention(latent_dim,
                                               num_heads,
                                               dropout=dropout,
                                               batch_first=True)

        # Feed-forward network
        self.ffn = nn.Sequential(nn.Linear(latent_dim, latent_dim * 4),
                                 nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(latent_dim * 4, latent_dim),
                                 nn.Dropout(dropout))

        # Layer norms
        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.norm3 = nn.LayerNorm(latent_dim)

    def forward(self, latents, inputs):
        """
        Args:
            latents: (B, L, D) learnable latent tokens
            inputs: (B, N, D) input features (visual + geometry)

        Returns:
            latents: (B, L, D) updated latent tokens
        """
        # Cross-attention: latents attend to inputs
        attn_out, _ = self.cross_attn(latents, inputs, inputs)
        latents = self.norm1(latents + attn_out)

        # Self-attention among latents
        self_attn_out, _ = self.self_attn(latents, latents, latents)
        latents = self.norm2(latents + self_attn_out)

        # Feed-forward
        ffn_out = self.ffn(latents)
        latents = self.norm3(latents + ffn_out)

        return latents


class PerceiverFusion(nn.Module):
    """Perceiver-style Fusion Module.

    Uses learnable latent tokens as a bottleneck for cross-modal fusion.
    Scales well with input size and provides strong feature abstraction.

    Args:
        vis_dim: Visual feature dimension
        geom_dim: Geometry feature dimension
        num_latents: Number of latent tokens (default: 64)
        latent_dim: Dimension of latent tokens (default: 256)
        num_blocks: Number of Perceiver blocks (default: 2)
        num_heads: Number of attention heads (default: 8)
    """

    def __init__(self,
                 vis_dim,
                 geom_dim,
                 num_latents=64,
                 latent_dim=256,
                 num_blocks=2,
                 num_heads=8,
                 dropout=0.1):
        super().__init__()

        self.num_latents = num_latents
        self.latent_dim = latent_dim

        # Learnable latent tokens (the "bottleneck")
        self.latent_tokens = nn.Parameter(
            torch.randn(1, num_latents, latent_dim))

        # Input projections to latent dimension
        self.vis_to_latent = nn.Sequential(nn.Linear(vis_dim, latent_dim),
                                           nn.LayerNorm(latent_dim))
        self.geom_to_latent = nn.Sequential(nn.Linear(geom_dim, latent_dim),
                                            nn.LayerNorm(latent_dim))

        # Perceiver blocks
        self.perceiver_blocks = nn.ModuleList([
            PerceiverBlock(latent_dim, num_heads, dropout)
            for _ in range(num_blocks)
        ])

        # Output projection back to visual dimension
        self.latent_to_vis = nn.Sequential(nn.Linear(latent_dim, vis_dim),
                                           nn.LayerNorm(vis_dim))

        # Final cross-attention: visual tokens query latents
        self.output_cross_attn = nn.MultiheadAttention(vis_dim,
                                                       num_heads,
                                                       dropout=dropout,
                                                       batch_first=True,
                                                       kdim=latent_dim,
                                                       vdim=latent_dim)

        self.norm = nn.LayerNorm(vis_dim)

    def forward(self, vis_tokens, geom_feat):
        """
        Args:
            vis_tokens: (B, N_vis, vis_dim) visual features
            geom_feat: (B, N_geom, geom_dim) or (B, geom_dim) geometry features

        Returns:
            fused: (B, N_vis, vis_dim) fused visual features
        """
        B = vis_tokens.size(0)

        # Expand latent tokens
        latents = self.latent_tokens.expand(B, -1, -1)  # (B, L, D)

        # Project inputs to latent dimension
        vis_proj = self.vis_to_latent(vis_tokens)  # (B, N_vis, D)

        if geom_feat.dim() == 3:
            geom_proj = self.geom_to_latent(geom_feat)  # (B, N_geom, D)
            inputs = torch.cat([vis_proj, geom_proj],
                               dim=1)  # (B, N_vis+N_geom, D)
        else:
            geom_proj = self.geom_to_latent(geom_feat).unsqueeze(1)  # (B, 1, D)
            inputs = torch.cat(
                [vis_proj, geom_proj.expand(-1, vis_proj.size(1), -1)], dim=1)

        # Process through Perceiver blocks
        for block in self.perceiver_blocks:
            latents = block(latents, inputs)

        # Visual tokens query latents
        attn_out, _ = self.output_cross_attn(vis_tokens, latents, latents)

        # Residual connection
        return self.norm(vis_tokens + attn_out)


class PerceiverHierarchicalFusion(nn.Module):
    """Hierarchical Perceiver Fusion.

    Applies Perceiver fusion at multiple scales.
    Each stage can have different latent dimensions.

    Args:
        vis_dims: List of visual feature dimensions per stage
        geom_dims: List of geometry feature dimensions per stage
        num_latents: Number of latent tokens per stage (int or list)
        latent_dim: Dimension of latent tokens (int or list)
        num_blocks: Number of Perceiver blocks per stage
    """

    def __init__(self,
                 vis_dims=[64, 128, 256, 256],
                 geom_dims=[64, 128, 256, 256],
                 num_latents=64,
                 latent_dim=256,
                 num_blocks=2,
                 num_heads=8):
        super().__init__()

        self.num_stages = len(vis_dims)

        # Handle scalar or list for num_latents and latent_dim
        if isinstance(num_latents, int):
            num_latents = [num_latents] * self.num_stages
        if isinstance(latent_dim, int):
            latent_dim = [latent_dim] * self.num_stages

        assert len(num_latents) == self.num_stages
        assert len(latent_dim) == self.num_stages

        # Create fusion modules for each stage
        self.fusion_stages = nn.ModuleList([
            PerceiverFusion(vis_dims[i],
                            geom_dims[i],
                            num_latents=num_latents[i],
                            latent_dim=latent_dim[i],
                            num_blocks=num_blocks,
                            num_heads=num_heads) for i in range(self.num_stages)
        ])

    def forward(self, visual_feats, geom_feats):
        """
        Args:
            visual_feats: List[Tensor] [(B,C1,H1,W1), (B,C2,H2,W2), ...]
            geom_feats: List[Tensor] [(B,N1,C1), (B,N2,C2), ...]

        Returns:
            fused_feats: List[Tensor] fused visual features
        """
        assert len(visual_feats) == self.num_stages
        assert len(geom_feats) == self.num_stages

        fused_feats = []

        for vis_f, geom_f, fusion in zip(visual_feats, geom_feats,
                                         self.fusion_stages):
            B, C, H, W = vis_f.shape

            # Convert to tokens
            vis_tokens = vis_f.flatten(2).permute(0, 2, 1)  # (B, H*W, C)

            # Fuse
            fused_tokens = fusion(vis_tokens, geom_f)

            # Convert back
            fused_f = fused_tokens.permute(0, 2, 1).reshape(B, C, H, W)
            fused_feats.append(fused_f)

        return fused_feats


class GatedFusion(nn.Module):
    """Enhanced Gated Fusion (Baseline)

    Improved version of the original gated fusion with:
    - Bidirectional gating
    - Channel attention
    - Residual connections
    """

    def __init__(self, vis_dim, geom_dim):
        super().__init__()

        # Bidirectional gates
        self.vis_to_geom_gate = nn.Sequential(nn.Linear(vis_dim, geom_dim),
                                              nn.LayerNorm(geom_dim),
                                              nn.Sigmoid())
        self.geom_to_vis_gate = nn.Sequential(nn.Linear(geom_dim, vis_dim),
                                              nn.LayerNorm(vis_dim),
                                              nn.Sigmoid())

        # Channel attention
        self.channel_att = nn.Sequential(
            nn.Linear(vis_dim + geom_dim,
                      (vis_dim + geom_dim) // 16), nn.ReLU(),
            nn.Linear((vis_dim + geom_dim) // 16, vis_dim + geom_dim),
            nn.Sigmoid())

        # Fusion projection
        self.fusion_proj = nn.Sequential(nn.Linear(vis_dim + geom_dim, vis_dim),
                                         nn.LayerNorm(vis_dim), nn.ReLU(),
                                         nn.Dropout(0.1))

        self.norm = nn.LayerNorm(vis_dim)

    def forward(self, vis_tokens, geom_feat):
        """
        Args:
            vis_tokens: (B, N, vis_dim)
            geom_feat: (B, N_geom, geom_dim) or (B, geom_dim)
        """
        residual = vis_tokens

        # Pool geometry if needed
        if geom_feat.dim() == 3:
            geom_pooled = geom_feat.mean(dim=1, keepdim=True).expand(
                -1, vis_tokens.size(1), -1)
        else:
            geom_pooled = geom_feat.unsqueeze(1).expand(-1, vis_tokens.size(1),
                                                        -1)

        # Bidirectional gating
        vis_gated = vis_tokens * self.geom_to_vis_gate(geom_pooled)
        geom_gated = geom_pooled * self.vis_to_geom_gate(vis_tokens)

        # Concatenate and apply channel attention
        concat_feat = torch.cat([vis_gated, geom_gated], dim=-1)
        att_weights = self.channel_att(concat_feat)
        concat_feat = concat_feat * att_weights

        # Fusion projection
        fused = self.fusion_proj(concat_feat)

        return self.norm(fused + residual)


class GatedHierarchicalFusion(nn.Module):
    """Hierarchical Gated Fusion."""

    def __init__(self,
                 vis_dims=[64, 128, 256, 256],
                 geom_dims=[64, 128, 256, 256]):
        super().__init__()

        self.fusion_stages = nn.ModuleList([
            GatedFusion(vis_d, geom_d)
            for vis_d, geom_d in zip(vis_dims, geom_dims)
        ])

    def forward(self, visual_feats, geom_feats):
        """Same interface as other hierarchical fusions."""
        fused_feats = []

        for vis_f, geom_f, fusion in zip(visual_feats, geom_feats,
                                         self.fusion_stages):
            B, C, H, W = vis_f.shape
            vis_tokens = vis_f.flatten(2).permute(0, 2, 1)
            fused_tokens = fusion(vis_tokens, geom_f)
            fused_f = fused_tokens.permute(0, 2, 1).reshape(B, C, H, W)
            fused_feats.append(fused_f)

        return fused_feats


if __name__ == '__main__':
    # Unit tests
    print('Testing fusion modules...')

    # Test HypergMLPFusion
    print('\n1. Testing HypergMLPFusion...')
    fusion = HypergMLPFusion(vis_dim=128, geom_dim=64)
    vis = torch.randn(2, 64 * 64, 128)  # (B, H*W, C)
    geom = torch.randn(2, 512, 64)  # (B, N_points, C)
    out = fusion(vis, geom)
    print(f'   Input: vis {vis.shape}, geom {geom.shape}')
    print(f'   Output: {out.shape}')
    assert out.shape == vis.shape, 'Shape mismatch!'

    # Test HypergMLPHierarchicalFusion
    print('\n2. Testing HypergMLPHierarchicalFusion...')
    h_fusion = HypergMLPHierarchicalFusion(vis_dims=[64, 128, 256, 256],
                                           geom_dims=[64, 128, 256, 256])
    vis_feats = [
        torch.randn(2, 64, 64, 64),
        torch.randn(2, 128, 32, 32),
        torch.randn(2, 256, 16, 16),
        torch.randn(2, 256, 8, 8)
    ]
    geom_feats = [
        torch.randn(2, 512, 64),
        torch.randn(2, 256, 128),
        torch.randn(2, 128, 256),
        torch.randn(2, 64, 256)
    ]
    out_feats = h_fusion(vis_feats, geom_feats)
    print(f'   Input stages: {len(vis_feats)}')
    print(f'   Output stages: {len(out_feats)}')
    for i, (inp, out) in enumerate(zip(vis_feats, out_feats)):
        print(f'   Stage {i}: input {inp.shape} -> output {out.shape}')
        assert inp.shape == out.shape, f'Shape mismatch at stage {i}!'

    # Test PerceiverFusion
    print('\n3. Testing PerceiverFusion...')
    p_fusion = PerceiverFusion(vis_dim=128, geom_dim=64, num_latents=32)
    out = p_fusion(vis, geom)
    print(f'   Input: vis {vis.shape}, geom {geom.shape}')
    print(f'   Output: {out.shape}')
    assert out.shape == vis.shape, 'Shape mismatch!'

    # Test PerceiverHierarchicalFusion
    print('\n4. Testing PerceiverHierarchicalFusion...')
    ph_fusion = PerceiverHierarchicalFusion(vis_dims=[64, 128, 256, 256],
                                            geom_dims=[64, 128, 256, 256],
                                            num_latents=32)
    out_feats = ph_fusion(vis_feats, geom_feats)
    print(f'   Output stages: {len(out_feats)}')
    for i, (inp, out) in enumerate(zip(vis_feats, out_feats)):
        assert inp.shape == out.shape, f'Shape mismatch at stage {i}!'

    print('\n✓ All tests passed!')
