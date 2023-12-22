# Non-Parametric Networks for 3D Point Cloud Classification
import torch
import torch.nn as nn


# PosE for Raw-point Embedding
class PosE_Initial(nn.Module):

    def __init__(self, in_dim, out_dim, alpha, beta):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha, self.beta = alpha, beta

    def forward(self, xyz):
        B, C, H, W = xyz.shape
        N = H * W
        xyz = xyz.view(B, C, -1)
        feat_dim = self.out_dim // (self.in_dim * 2)

        feat_range = torch.arange(feat_dim).float().cuda()
        # out == 36
        # sin(beta * xyz / alpha ** (0 ~ 5 / 6))
        dim_embed = torch.pow(self.alpha, feat_range / feat_dim)
        div_embed = torch.div(self.beta * xyz.unsqueeze(-1), dim_embed)

        sin_embed = torch.sin(div_embed)
        cos_embed = torch.cos(div_embed)
        position_embed = torch.stack([sin_embed, cos_embed], dim=4).flatten(3)
        position_embed = position_embed.permute(0, 1, 3, 2).reshape(
            B, self.out_dim, H, W)

        return torch.cat([xyz.view(B, C, H, W), position_embed], 1)
