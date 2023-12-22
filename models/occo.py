import itertools
import math
from time import time

import MinkowskiEngine as ME
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
from pytorch3d.loss import chamfer_distance
from pytorch3d.ops import knn_points

from .minfcnn import MinkowskiFCNN
from .ml_decoder import GroupFC, MLDecoder
from .pointmlp import Model as PointMLP
from .pointnet import PointNetfeat


class Completer(nn.Module):

    def __init__(self, feat_dim=16, **kwargs):
        super(Completer, self).__init__()

        self.grid_size = 2
        self.grid_scale = 0.05
        self.num_coarse = 512
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.__dict__.update(
            kwargs)  # to update args, num_coarse, grid_size, grid_scale

        self.num_fine = self.grid_size**2 * self.num_coarse  # 512 * 4 = 2048
        self.meshgrid = [[-self.grid_scale, self.grid_scale, self.grid_size],
                         [-self.grid_scale, self.grid_scale, self.grid_size]]

        self.folding1 = nn.Sequential(nn.Linear(feat_dim, 1024),
                                      nn.LayerNorm(1024), nn.ReLU(True),
                                      nn.Linear(1024, 1024), nn.LayerNorm(1024),
                                      nn.ReLU(True),
                                      nn.Linear(1024, self.num_coarse * 3))

        self.folding2 = nn.Sequential(nn.Conv1d(feat_dim + 2 + 3, 512, 1),
                                      nn.BatchNorm1d(512), nn.ReLU(True),
                                      nn.Conv1d(512, 512, 1),
                                      nn.BatchNorm1d(512), nn.ReLU(True),
                                      nn.Conv1d(512, 3, 1))

    def build_grid(self, batch_size):
        x, y = np.linspace(*self.meshgrid[0]), np.linspace(*self.meshgrid[1])
        points = np.array(list(itertools.product(x, y)))
        points = np.repeat(points[np.newaxis, ...], repeats=batch_size, axis=0)
        return torch.tensor(points).float().to(self.device)

    def tile(self, tensor, multiples):
        # substitute for tf.tile:
        # https://www.tensorflow.org/versions/r1.15/api_docs/python/tf/tile
        # Ref: https://discuss.pytorch.org/t/how-to-tile-a-tensor/13853/3
        def tile_single_axis(a, dim, n_tile):
            init_dim = a.size()[dim]
            repeat_idx = [1] * a.dim()
            repeat_idx[dim] = n_tile
            a = a.repeat(*repeat_idx)
            order_index = torch.Tensor(
                np.concatenate([
                    init_dim * np.arange(n_tile) + i for i in range(init_dim)
                ])).long()
            return torch.index_select(a, dim, order_index.to(self.device))

        for dim, n_tile in enumerate(multiples):
            if n_tile == 1:
                continue
            tensor = tile_single_axis(tensor, dim, n_tile)
        return tensor

    @staticmethod
    def expand_dims(tensor, dim):
        # substitute for tf.expand_dims:
        # https://www.tensorflow.org/versions/r1.15/api_docs/python/tf/expand_dims
        return tensor.unsqueeze(-1).transpose(-1, dim)

    def forward(self, feature):
        coarse = self.folding1(feature)
        coarse = coarse.view(-1, self.num_coarse, 3)

        grid = self.build_grid(feature.shape[0])
        grid_feat = grid.repeat(1, self.num_coarse, 1)

        point_feat = self.tile(self.expand_dims(coarse, 2),
                               [1, 1, self.grid_size**2, 1])
        point_feat = point_feat.view([-1, self.num_fine, 3])

        global_feat = self.tile(self.expand_dims(feature, 1),
                                [1, self.num_fine, 1])
        feat = torch.cat([grid_feat, point_feat, global_feat], dim=2)

        center = self.tile(self.expand_dims(coarse, 2),
                           [1, 1, self.grid_size**2, 1])
        center = center.view([-1, self.num_fine, 3])

        fine = self.folding2(feat.transpose(2, 1)).transpose(2, 1) + center

        return coarse, fine


class PointCompleterNet(nn.Module):

    def __init__(self,
                 embed_dim=16,
                 dim_expansion=[4, 4],
                 pre_blocks=[1, 1],
                 pos_blocks=[1, 1],
                 k_neighbors=[16, 16],
                 reducers=[4, 4],
                 mode='minfcnn'):
        super().__init__()
        self.mode = mode

        # feature extractor
        if mode == 'pointnet':
            self.pointnet = PointNetfeat(feature_len=3)
            point_feat_dim = 1024
        elif mode == 'pointmlp':
            self.pointmlp = PointMLP(in_dim=3,
                                     feature_dim=None,
                                     points=512,
                                     embed_dim=embed_dim,
                                     groups=1,
                                     res_expansion=0.25,
                                     activation='relu',
                                     bias=False,
                                     use_xyz=False,
                                     normalize='anchor',
                                     dim_expansion=dim_expansion,
                                     pre_blocks=pre_blocks,
                                     pos_blocks=pos_blocks,
                                     k_neighbors=k_neighbors,
                                     reducers=reducers)
            point_feat_dim = embed_dim * np.prod(dim_expansion)
        elif mode == 'minfcnn':
            self.voxel_size = 0.005
            point_feat_dim = embed_dim * 64
            self.minfcnn = MinkowskiFCNN(in_channel=3,
                                         out_channel=None,
                                         embedding_channel=point_feat_dim // 2,
                                         D=3,
                                         with_classifier=False)
        else:
            raise RuntimeError('Network mode {mode} not found!')

        # completer
        self.completer = Completer(feat_dim=point_feat_dim)

        # init weights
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

    def forward(self, points):
        # stage0: get features
        if self.mode == 'pointnet':
            points = points.transpose(1, 2)  # (B, 3, N)
            features = self.pointnet(points)
        elif self.mode == 'pointmlp':
            points = points.transpose(1, 2)  # (B, 3, N)
            features = self.pointmlp(points)
        else:
            # pre-process for sparse tensor
            feats = points.clone()
            points /= self.voxel_size
            points, feats = ME.utils.sparse_collate(list(points), list(feats))
            points, feats = ME.utils.sparse_quantize(points.float(),
                                                     feats.float(),
                                                     return_index=False,
                                                     return_inverse=False)
            mink_input = ME.TensorField(features=feats,
                                        coordinates=points,
                                        device='cuda')
            # net
            features = self.minfcnn(mink_input).F

        # completer
        coarse, fine = self.completer(features)
        return coarse, fine


def completer_loss(coarse, fine, input_pc, gt, alpha=1):
    # print(coarse.shape, fine.shape, gt.shape)
    loss = chamfer_distance(coarse, gt, point_reduction='sum')[0]  # coarse loss
    input_loss = chamfer_distance(input_pc, gt, point_reduction='sum')[0]
    # print(input_loss.item(), loss.item())
    loss += alpha * chamfer_distance(fine, gt,
                                     point_reduction='sum')[0]  # fine loss
    return loss


def plot_pcd_three_views(filename,
                         pcds,
                         titles,
                         suptitle='',
                         sizes=None,
                         cmap='viridis',
                         zdir='y',
                         xlim=(-0.3, 0.3),
                         ylim=(-0.3, 0.3),
                         zlim=(-0.3, 0.3),
                         zoom=1):
    if sizes is None:
        sizes = [0.5 for _ in range(len(pcds))]
    fig = plt.figure(figsize=(len(pcds) * 3, 9))
    for i in range(3):
        elev = 30
        azim = -45 + 90 * i
        for j, (pcd, size) in enumerate(zip(pcds, sizes)):
            color = pcd[:, 0]
            ax = fig.add_subplot(3,
                                 len(pcds),
                                 i * len(pcds) + j + 1,
                                 projection='3d')
            ax.view_init(elev, azim)
            ax.scatter(pcd[:, 0] * zoom,
                       pcd[:, 1] * zoom,
                       pcd[:, 2] * zoom,
                       zdir=zdir,
                       c=color,
                       s=size,
                       cmap=cmap,
                       vmin=-1,
                       vmax=0.5)
            ax.set_title(titles[j])
            ax.set_axis_off()
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_zlim(zlim)
    plt.subplots_adjust(left=0.05,
                        right=0.95,
                        bottom=0.05,
                        top=0.9,
                        wspace=0.1,
                        hspace=0.1)
    plt.suptitle(suptitle)
    fig.savefig(filename)
    plt.close(fig)
