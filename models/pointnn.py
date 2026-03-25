# Non-Parametric Networks for 3D Point Cloud Classification
import torch
import torch.nn as nn
import torch.nn.functional as F
from pointnet2_ops import pointnet2_utils
from pytorch3d.ops import sample_farthest_points, knn_points, knn_gather


def square_distance(src, dst):
    """Calculate Euclid distance between each two points. src^T * dst = xn * xm
    + yn * ym + zn * zm； sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;

    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src**2, -1).view(B, N, 1)
    dist += torch.sum(dst**2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(
        B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists,
                              nsample,
                              dim=-1,
                              largest=False,
                              sorted=False)
    return group_idx


# FPS + k-NN
class FPS_kNN(nn.Module):

    def __init__(self, group_num, k_neighbors):
        super().__init__()
        self.group_num = group_num
        self.k_neighbors = k_neighbors

    def forward(self, xyz, x):
        # xyz: [B, 3, N] coordinates (from Point_NN)
        # x: [B, N, C] features
        B, N = x.shape[0], x.shape[1]

        # FPS using pytorch3d
        # sample_farthest_points expects [B, N, 3], so transpose xyz
        xyz_t = xyz.permute(0, 2, 1).contiguous()  # [B, 3, N] -> [B, N, 3]
        _, fps_idx = sample_farthest_points(points=xyz_t, K=self.group_num)
        lc_xyz = index_points(xyz_t, fps_idx)  # [B, G, 3]
        lc_x = index_points(x, fps_idx)  # [B, G, C]

        # kNN using pytorch3d
        # Ensure k_neighbors doesn't exceed the number of points
        k = min(self.k_neighbors, N)
        _, knn_idx, _ = knn_points(lc_xyz, xyz_t, K=k)
        knn_xyz = knn_gather(xyz_t, knn_idx)  # [B, G, K, 3]
        knn_x = knn_gather(x, knn_idx)  # [B, G, K, C]

        return lc_xyz, lc_x, knn_xyz, knn_x


# Local Geometry Aggregation
class LGA(nn.Module):

    def __init__(self, out_dim, alpha, beta):
        super().__init__()
        self.geo_extract = PosE_Geo(3, out_dim, alpha, beta)

    def forward(self, lc_xyz, lc_x, knn_xyz, knn_x):

        # Normalize x (features) and xyz (coordinates)
        mean_x = lc_x.unsqueeze(dim=-2)
        std_x = torch.std(knn_x - mean_x)

        mean_xyz = lc_xyz.unsqueeze(dim=-2)
        std_xyz = torch.std(knn_xyz - mean_xyz)

        knn_x = (knn_x - mean_x) / (std_x + 1e-5)
        knn_xyz = (knn_xyz - mean_xyz) / (std_xyz + 1e-5)

        # Feature Expansion
        B, G, K, C = knn_x.shape
        knn_x = torch.cat(
            [knn_x, lc_x.reshape(B, G, 1, -1).repeat(1, 1, K, 1)], dim=-1)

        # Geometry Extraction
        knn_xyz = knn_xyz.permute(0, 3, 1, 2)
        knn_x = knn_x.permute(0, 3, 1, 2)
        knn_x_w = self.geo_extract(knn_xyz, knn_x)

        return knn_x_w


# Pooling
class Pooling(nn.Module):
    """Non-parametric pooling layer.

    Following Point-NN paper: no trainable parameters.
    Uses simple max/mean aggregation without BatchNorm.
    """

    def __init__(self, out_dim):
        super().__init__()
        # No trainable parameters - following Point-NN paper
        self.out_dim = out_dim

    def forward(self, knn_x_w):
        # Feature Aggregation (Pooling) - non-parametric
        # Max pooling + Average pooling
        lc_x = knn_x_w.max(-1)[0] + knn_x_w.mean(-1)
        # Apply GELU activation (non-parametric)
        lc_x = F.gelu(lc_x)
        return lc_x


# PosE for Raw-point Embedding
class PosE_Initial(nn.Module):

    def __init__(self, in_dim, out_dim, alpha, beta):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha, self.beta = alpha, beta

    def forward(self, xyz):
        # xyz: [B, N, in_dim] - coordinates as features
        B, N, _ = xyz.shape
        # Note: feat_dim calculation must ensure out_dim = in_dim * feat_dim * 2
        feat_dim = self.out_dim // (self.in_dim * 2)
        # Calculate actual output dimension (may differ from self.out_dim if not divisible)
        actual_out_dim = self.in_dim * feat_dim * 2

        feat_range = torch.arange(feat_dim).float().cuda()
        dim_embed = torch.pow(self.alpha, feat_range / feat_dim)

        # xyz: [B, N, in_dim] -> [B, N, in_dim, 1] for broadcasting
        div_embed = torch.div(self.beta * xyz.unsqueeze(-1), dim_embed)

        sin_embed = torch.sin(div_embed)
        cos_embed = torch.cos(div_embed)
        # stack along last dim, then flatten to merge sin/cos
        position_embed = torch.stack([sin_embed, cos_embed], dim=-1).flatten(-2)
        # position_embed: [B, N, in_dim, feat_dim*2]
        # Reshape to [B, actual_out_dim, N]
        position_embed = position_embed.permute(0, 2, 3, 1).reshape(
            B, actual_out_dim, N)

        return position_embed


# PosE for Local Geometry Extraction
class PosE_Geo(nn.Module):

    def __init__(self, in_dim, out_dim, alpha, beta):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha, self.beta = alpha, beta

    def forward(self, knn_xyz, knn_x):
        B, _, G, K = knn_xyz.shape
        feat_dim = self.out_dim // (self.in_dim * 2)

        feat_range = torch.arange(feat_dim).float().cuda()
        dim_embed = torch.pow(self.alpha, feat_range / feat_dim)
        div_embed = torch.div(self.beta * knn_xyz.unsqueeze(-1), dim_embed)

        sin_embed = torch.sin(div_embed)
        cos_embed = torch.cos(div_embed)
        position_embed = torch.stack([sin_embed, cos_embed], dim=5).flatten(4)
        position_embed = position_embed.permute(0, 1, 4, 2, 3).reshape(
            B, self.out_dim, G, K)

        # Weigh
        knn_x_w = knn_x + position_embed
        knn_x_w *= position_embed

        return knn_x_w


# Non-Parametric Encoder
class EncNP(nn.Module):

    def __init__(self, input_points, num_stages, embed_dim, k_neighbors, alpha,
                 beta):
        super().__init__()
        self.input_points = input_points
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.alpha, self.beta = alpha, beta

        # Raw-point Embedding
        self.raw_point_embed = PosE_Initial(3, self.embed_dim, self.alpha,
                                            self.beta)

        self.FPS_kNN_list = nn.ModuleList()  # FPS, kNN
        self.LGA_list = nn.ModuleList()  # Local Geometry Aggregation
        self.Pooling_list = nn.ModuleList()  # Pooling

        out_dim = self.embed_dim
        group_num = self.input_points

        # Multi-stage Hierarchy
        for i in range(self.num_stages):
            out_dim = out_dim * 2
            group_num = group_num // 2
            self.FPS_kNN_list.append(FPS_kNN(group_num, k_neighbors))
            self.LGA_list.append(LGA(out_dim, self.alpha, self.beta))
            self.Pooling_list.append(Pooling(out_dim))

    def forward(self, xyz, x):
        # Ensure contiguous tensors
        xyz = xyz.contiguous()
        x = x.contiguous()

        # Raw-point Embedding
        # x: [B, N, 3] coordinates as initial features
        x = self.raw_point_embed(x)

        # Multi-stage Hierarchy
        for i in range(self.num_stages):
            # FPS, kNN
            # xyz is [B, 3, N] format (coordinates)
            lc_xyz, lc_x, knn_xyz, knn_x = self.FPS_kNN_list[i](xyz,
                                                                x.permute(
                                                                    0, 2, 1))
            # Local Geometry Aggregation
            knn_x_w = self.LGA_list[i](lc_xyz, lc_x, knn_xyz, knn_x)
            # Pooling
            x = self.Pooling_list[i](knn_x_w)
            # Update xyz for next stage: lc_xyz is [B, G, 3], need [B, 3, G]
            xyz = lc_xyz.permute(0, 2, 1).contiguous()

        # Global Pooling
        x = x.max(-1)[0] + x.mean(-1)
        return x


# Non-Parametric Network
class Point_NN(nn.Module):

    def __init__(self,
                 input_points=1024,
                 num_stages=4,
                 embed_dim=72,
                 k_neighbors=90,
                 beta=1000,
                 alpha=100):
        super().__init__()
        # Non-Parametric Encoder
        self.EncNP = EncNP(input_points, num_stages, embed_dim, k_neighbors,
                           alpha, beta)

    def forward(self, x):
        # xyz: point coordinates
        # x: point features
        xyz = x.permute(0, 2, 1)

        # Non-Parametric Encoder
        x = self.EncNP(xyz, x)
        return x
