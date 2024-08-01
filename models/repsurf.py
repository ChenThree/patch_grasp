import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

eps = 1e-6


class RepSurf(nn.Module):

    def __init__(self,
                 dim=8,
                 check_zeros=False,
                 polar_mode='centroid',
                 reduce='mean') -> None:
        super().__init__()
        self.dim = dim
        self.check_zeros = check_zeros
        assert polar_mode in ['xyz', 'centroid']
        self.polar_mode = polar_mode
        self.reduce = reduce
        self.surf_dim = 7 + 3 * (polar_mode == 'centroid')
        self.indexs = torch.LongTensor([0, 1, 2, 5, 8, 7, 6, 3])
        self.mlps = nn.Sequential(nn.Conv2d(self.surf_dim, dim * 2, 1),
                                  nn.BatchNorm2d(dim * 2), nn.ReLU(True),
                                  nn.Conv2d(dim * 2, dim, 1))

    def forward(self, xyzs):
        B, C, H, W = xyzs.shape
        neighbors = F.unfold(xyzs, kernel_size=3, padding=1)
        neighbors = neighbors.view(B, C, 9, -1)  # [B,3,9,N]
        # check zero neighbors
        if self.check_zeros:
            invalid_mask = (neighbors == 0).all(1, keepdim=True)  # [B,1,9,N]
            neighbors += neighbors[:, :, 4:
                                   5] * invalid_mask  # set the same as center point
        # get pairs and centroids
        edges = neighbors[:, :, self.indexs] - neighbors[:, :, 4:5]
        edges = edges.unsqueeze(2)  # [B,3,1,K,N]
        pairs = torch.cat([edges, edges.roll(-1, -2)], dim=2)  # [B,3,2,K,N]
        centroids = xyzs.view(B, C, 1, H * W) + pairs.mean(2)  # [B,3,K,N]
        # get normals and position
        normals = torch.cross(pairs[:, :, 0], pairs[:, :, 1],
                              dim=1)  # [B,3,K,N]
        normals = normals / (torch.norm(normals, dim=1, keepdim=True) + eps
                             )  # [B,3,K,N]
        pos_mask = (normals[:, 0, 0] > 0) * 2 - 1
        pos_mask = pos_mask[:, None, None]  # [B,1,1,N]
        random_mask = torch.rand(pos_mask.shape, device='cuda') * 2 - 1
        normals *= pos_mask * random_mask  # [B,3,K,N]
        positions = torch.sum(normals * centroids, dim=1,
                              keepdim=True) / math.sqrt(3)  # [B,1,K,N]
        if self.polar_mode == 'centroid':
            # get polar
            rho = torch.sqrt((centroids**2).sum(1, keepdim=True)).clip(min=0)
            theta = torch.acos(centroids[:, 2:3] / rho)  # range: [0, pi]
            phi = torch.atan2(centroids[:, 1:2],
                              centroids[:, 0:1])  # range: [-pi, pi]
            # check nan
            theta[rho == 0] = 0
            # normalize
            theta, phi = theta / torch.pi, phi / (2 * torch.pi) + 0.5  # [0, 1]
            polars = torch.cat([rho, theta, phi], dim=1).view(B, 3, 8,
                                                              -1)  # [B,3,K,N]
            # concat and process surf features
            surfs = torch.concat([centroids, polars, normals, positions],
                                 dim=1)  # [B,10,K,N]
        else:
            # concat and process surf features
            surfs = torch.concat([centroids, normals, positions],
                                 dim=1)  # [B,10,K,N]
        surfs = self.mlps(surfs)  # [B,C,K,N]
        if self.reduce == 'max':
            surfs = surfs.max(-2)[0]  # [B,C,N]
        elif self.reduce == 'mean':
            surfs = surfs.mean(-2)  # [B,C,N]
        elif self.reduce == 'sum':
            surfs = surfs.sum(-2)  # [B,C,N]
        else:
            raise NotImplementedError(f'Reduce mode {self.reduce} not found!')
        # check zero centers
        if self.check_zeros:
            valid_mask = (xyzs != 0).view(B, C, -1).any(1, keepdim=True)
            surfs *= valid_mask
        surfs = surfs.reshape(B, self.dim, H, W)  # [B,C,H,W]
        if self.polar_mode == 'xyz':
            # get polar
            rho = torch.sqrt((xyzs**2).sum(1, keepdim=True)).clip(min=0)
            theta = torch.acos(xyzs[:, 2:3] / rho)  # range: [0, pi]
            phi = torch.atan2(xyzs[:, 1:2], xyzs[:, 0:1])  # range: [-pi, pi]
            # check nan
            theta[rho == 0] = 0
            # normalize
            theta, phi = theta / torch.pi, phi / (2 * torch.pi) + 0.5  # [0, 1]
            polars = torch.cat([rho, theta, phi], dim=1).view(B, 3, H,
                                                              W)  # [B,3,H,W]
            surfs = torch.cat([xyzs, polars, surfs], 1)
        else:
            surfs = torch.cat([xyzs, surfs], 1)
        return surfs


if __name__ == '__main__':
    m = RepSurf().cuda()
    x = torch.randn((48, 3, 64, 64), device='cuda')
    out = m(x)
    print(out.shape)
    from time import time
    start = time()
    T = 200
    torch.cuda.synchronize()
    for _ in range(T):
        out = m(x)
        torch.cuda.synchronize()
    print((time() - start) * 1e3 / T)
