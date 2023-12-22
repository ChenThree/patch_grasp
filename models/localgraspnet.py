import itertools
import logging
import math
from time import time

import MinkowskiEngine as ME
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsparse
from pytorch3d.ops import knn_points
from torchsparse.utils.quantize import sparse_quantize

from .convnext import ConvNeXt
from .dcn import InternImage
from .minfcnn import MinkowskiFCNN
from .mixer import MLPMixer, Permutator
from .ml_decoder import GroupFC, MLDecoder
from .pointmlp import Model as PointMLP
from .pointnet import PointNetfeat
from .pointnn import PosE_Initial
from .repsurf import RepSurf
from .resnet import BasicBlock, BottleNeck, HGGDResNet, RepSurfResNet, ResNet
from .torchsparse_models import TSResnet

eps = 1e-6


class LinearLNReLU(nn.Sequential):

    def __init__(self, in_dim, out_dim) -> None:
        super().__init__()
        self.append(nn.Linear(in_dim, out_dim))
        self.append(nn.LayerNorm(out_dim))
        self.append(nn.ReLU(inplace=True))


class ResMLP(nn.Module):

    def __init__(self, in_dim, out_dim, expand=0.25) -> None:
        super().__init__()
        neck_dim = int(expand * out_dim)
        self.net = nn.Sequential(LinearLNReLU(in_dim, neck_dim),
                                 nn.Linear(neck_dim, out_dim),
                                 nn.LayerNorm(out_dim))

    def forward(self, x1, x2):
        return F.relu(x1 + self.net(x2), True)


@torch.no_grad()
def get_grasp_infos(theta_cls, theta_offset, width_reg, anchor_w):
    # get anchor position
    anchors = theta_cls.sigmoid().clip(eps, 1 - eps).max(1)[1]  # (B, 1)
    anchors = anchors.unsqueeze(1)
    da = torch.gather(theta_offset.clip(-0.5, 0.5), dim=1, index=anchors)
    dw = torch.gather(width_reg, dim=1, index=anchors)
    # get w
    w = anchor_w * torch.exp(dw) / 1000
    # get theta
    theta_range = torch.pi
    anchor_step = theta_range / theta_cls.shape[1]
    theta = anchor_step * (anchors + da + 0.5) - theta_range / 2
    info_features = torch.cat([theta, w], 1)
    return info_features


class BEVfusion(nn.Module):

    def __init__(self, feat_dim, out_dim, channel_attention=False):
        super().__init__()
        self.channel_attention = channel_attention
        # fusion
        self.conv1 = self.get_conv_block(feat_dim, out_dim)
        if channel_attention:
            self.conv2 = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(out_dim, out_dim, 1, 1, bias=False), nn.Sigmoid())

    def get_conv_block(self,
                       in_dim,
                       out_dim,
                       kernel_size=3,
                       padding=1,
                       stride=1,
                       bias=False):
        return nn.Sequential(
            nn.Conv2d(in_dim,
                      out_dim,
                      kernel_size,
                      stride,
                      padding=padding,
                      bias=bias), nn.BatchNorm2d(out_dim), nn.LeakyReLU(True))

    def forward(self, point_feat, patch_feat):
        # downsample point features
        feat = torch.cat([point_feat, patch_feat], 1)
        feat = self.conv1(feat)
        if self.channel_attention:
            weight = self.conv2(feat)
            return weight * feat
        return feat


class PointMultiGraspNet(nn.Module):

    def __init__(self,
                 k_cls,
                 theta_k_cls=6,
                 embed_dim=16,
                 dim_expansion=[4, 4],
                 pre_blocks=[1, 1],
                 pos_blocks=[1, 1],
                 k_neighbors=[16, 16],
                 reducers=[4, 4],
                 anchor_w=80.0,
                 dropout_p=0.2,
                 mode='tsresnet',
                 patch_fusion=False):
        super().__init__()
        self.mode = mode
        self.anchor_w = anchor_w
        self.theta_k_cls = theta_k_cls
        self.k_cls = k_cls  # anchor_num**2
        self.dropout_p = dropout_p
        self.patch_fusion = patch_fusion
        self.input_feat_len = 3

        mid_dim, neck_dim = 512, 256

        # feature extractor
        if mode == 'pointnet':
            self.pointnet = PointNetfeat(feature_len=self.input_feat_len)
            point_feat_dim = 1024
        elif mode == 'pointmlp':
            self.pointmlp = PointMLP(in_dim=self.input_feat_len,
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
            self.spatial_center = 0.12
            self.voxel_size = 0.004  # (60, 60, 60)
            channels = (embed_dim, ) + tuple(
                [embed_dim * 2**i for i in range(4)])
            point_feat_dim = 2 * channels[-1]  # embed_dim * 2**4
            channels_str = ', '.join(list(map(str, channels)))
            logging.info(f'Using MinFCNN as point backbone')
            logging.info(
                f'channels: ({channels_str}), out_channel: {point_feat_dim}')
            self.minfcnn = MinkowskiFCNN(in_channel=self.input_feat_len,
                                         out_channel=point_feat_dim,
                                         channels=channels,
                                         D=3,
                                         use_resblock=True,
                                         z_pool=True)
            minfcnn_params = sum(p.numel() for p in self.minfcnn.parameters())
            logging.info(f'minfcnn paras == {minfcnn_params}')
        elif mode == 'tsresnet':
            self.spatial_center = 0.12
            self.voxel_size = 0.004  # (60, 60, 60)
            point_feat_dim = embed_dim * 16
            logging.info(f'Using TSResnet as point backbone')
            self.tsresnet = TSResnet(embed_dim=embed_dim)
            tsresnet_params = sum(p.numel() for p in self.tsresnet.parameters())
            logging.info(f'tsresnet paras == {tsresnet_params}')
        else:
            raise RuntimeError('Network mode {mode} not found!')

        # patch feature extractor
        if patch_fusion:  # with minfcnn
            self.patch_dim = 6  # 3 -> rgb, 6- > rgbxyz
            num_planes = [embed_dim * 2**(i + 1) for i in range(3)]
            num_blocks = [2, 2, 2]
            channels_str = ', '.join(list(map(str, num_planes)))
            logging.info(f'Patchnet channels: ({channels_str})')
            # spatial to channel operation, depth = 8
            fuse_dim = point_feat_dim + num_planes[-1]
            self.backbone = ResNet(BasicBlock,
                                   in_dim=self.patch_dim,
                                   num_planes=num_planes,
                                   num_blocks=num_blocks)
            patch_backbone_params = sum(p.numel()
                                        for p in self.backbone.parameters())
            logging.info(f'patch backbone paras == {patch_backbone_params}')
            self.fusion_layer = BEVfusion(fuse_dim, point_feat_dim)
            bevfusion_params = sum(p.numel()
                                   for p in self.fusion_layer.parameters())
            logging.info(f'bevfusion paras == {bevfusion_params}')

        self.feature_project = nn.Sequential(
            LinearLNReLU(point_feat_dim, mid_dim), nn.Dropout(dropout_p))

        # stage 1
        self.width_reg = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_cls = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_offset = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                          nn.Dropout(dropout_p),
                                          nn.Linear(neck_dim, theta_k_cls))
        # stage 2
        info_size, info_dim = 2, 32
        self.info_layer = LinearLNReLU(info_size, info_dim)
        self.feature_layer = ResMLP(mid_dim + info_dim, mid_dim)
        self.anchor_cls = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls))
        self.offset_reg = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls * 3))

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

    def forward(self, points, patches=None):
        # stage0: get features
        if self.mode == 'pointnet':
            points = points.transpose(1, 2).contiguous()  # (B, 3, N)
            features = self.pointnet(points)
        elif self.mode == 'pointmlp':
            points = points.transpose(1, 2).contiguous()  # (B, 3, N)
            features = self.pointmlp(points)
        elif self.mode == 'minfcnn':
            # pre-process for sparse tensor
            feats = points.clone()
            # move center to spatial_center then quant to voxel
            points += self.spatial_center
            # points = torch.clip(points + self.spatial_center, eps,
            #                     self.spatial_center * 2 - eps)
            points /= self.voxel_size
            points, feats = ME.utils.sparse_collate(list(points), list(feats))
            # point pruning
            mask = (torch.abs(feats) < self.spatial_center).all(-1)
            points, feats = ME.utils.sparse_quantize(points[mask].float(),
                                                     feats[mask].float(),
                                                     return_index=False,
                                                     return_inverse=False)
            mink_input = ME.TensorField(features=feats,
                                        coordinates=points,
                                        device='cuda')
            # feature to dense
            if self.patch_fusion:
                point_feat_maps = self.minfcnn(mink_input, return_maps=True)
                point_feat_maps = point_feat_maps.dense()[0].squeeze(
                )  # BxCx8x8
                if point_feat_maps.shape[2:] != (8, 8):
                    # after center moving, can only be smaller than 8
                    l_x, l_y = point_feat_maps.shape[2:]
                    # logging.info(f'feature maps shape error: ({l_x}, {l_y})')
                    # pad to 8x8x8, only pad on right sides
                    point_feat_maps = F.pad(point_feat_maps,
                                            (0, 8 - l_y, 0, 8 - l_x),
                                            'constant', 0)
                    # print(point_feature_maps.shape)
            else:
                features = self.minfcnn(mink_input, return_maps=False).F
        else:
            batch_size = points.shape[0]
            # pre-process for sparse tensor
            feats = points.clone()
            # move center to spatial_center then quant to voxel
            points += self.spatial_center
            # points = torch.clip(points + self.spatial_center, eps,
            #                     self.spatial_center * 2 - eps)
            points /= self.voxel_size
            points, feats = ME.utils.sparse_collate(list(points), list(feats))
            # point pruning
            mask = (torch.abs(feats) < self.spatial_center).all(-1)
            points, feats = ME.utils.sparse_quantize(points[mask].float(),
                                                     feats[mask].float(),
                                                     return_index=True,
                                                     return_inverse=False)
            # get sparsetensor input
            x = torchsparse.SparseTensor(coords=points.int(),
                                         feats=feats,
                                         spatial_range=(points.shape[0], 60, 60,
                                                        60))
            features = self.tsresnet(x, batch_size)

        # feature project
        if self.patch_fusion:
            # get patch features
            patches = patches.permute(0, 3, 1, 2).contiguous()
            patch_feat_maps = self.backbone(patches)[-1]
            # bev fusion
            feat_maps = self.fusion_layer(point_feat_maps, patch_feat_maps)
            features = F.adaptive_max_pool2d(feat_maps, 1).squeeze()

        features = self.feature_project(features)

        # stage1: get theta, theta_offset and width
        theta_cls = self.theta_cls(features)
        theta_offset = self.theta_offset(features)
        width_reg = self.width_reg(features)

        # get infos
        infos = get_grasp_infos(theta_cls, theta_offset, width_reg,
                                self.anchor_w)

        # stage2: get anchors, offset and z_offset
        info_features = self.info_layer(infos)
        x = torch.cat([features, info_features], 1)
        x = self.feature_layer(features, x)
        pred = self.anchor_cls(x)
        offset = self.offset_reg(x).view(-1, self.k_cls, 3)

        return features, pred, offset, theta_cls, theta_offset, width_reg


class PointMLDecoderGraspNet(nn.Module):

    def __init__(self,
                 k_cls,
                 theta_k_cls=6,
                 embed_dim=16,
                 anchor_w=80.0,
                 dropout_p=0.2):
        super().__init__()
        self.anchor_w = anchor_w
        self.theta_k_cls = theta_k_cls
        self.k_cls = k_cls  # anchor_num**2
        self.dropout_p = dropout_p

        # feature extractor
        self.voxel_size = 0.005
        point_feat_dim = embed_dim * 64
        self.minfcnn = MinkowskiFCNN(in_channel=3,
                                     out_channel=None,
                                     embedding_channel=point_feat_dim // 2,
                                     D=3,
                                     with_classifier=False)

        # stage 1
        mid_dim, neck_dim = 512, 256
        self.feature_upsample = nn.Sequential(
            LinearLNReLU(point_feat_dim, mid_dim), nn.Dropout(dropout_p))
        self.width_reg = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_cls = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_offset = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                          nn.Dropout(dropout_p),
                                          nn.Linear(neck_dim, theta_k_cls))
        # stage 2
        self.ml_decoder = MLDecoder(num_classes=k_cls,
                                    num_layers_decoder=1,
                                    dim_feedforward=1024,
                                    decoder_embedding=point_feat_dim // 2,
                                    initial_num_features=point_feat_dim // 2)
        self.anchor_cls = torch.jit.script(
            GroupFC(k_cls, point_feat_dim // 2, 1))
        self.offset_reg = torch.jit.script(
            GroupFC(k_cls, point_feat_dim // 2, 3))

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
        feature_maps, features = self.minfcnn(mink_input, return_maps=True)
        # feature to dense
        min_coord = torch.IntTensor([-32, -32, -32])
        feature_maps = feature_maps.dense(
            min_coordinate=min_coord)[0]  # BxCx8x8x8

        # stage1: get theta, theta_offset and width
        features = self.feature_upsample(features.F)
        theta_cls = self.theta_cls(features)
        theta_offset = self.theta_offset(features)
        width_reg = self.width_reg(features)

        # stage2: get anchors, offset and z_offset
        cls_embeddings = self.ml_decoder(feature_maps)
        cls_embeddings = cls_embeddings.transpose(1, 2).contiguous()
        pred = self.anchor_cls(cls_embeddings).squeeze()
        offset = self.offset_reg(cls_embeddings)

        return cls_embeddings, pred, offset, theta_cls, theta_offset, width_reg


class PatchMultiGraspNet(nn.Module):

    def __init__(self,
                 k_cls,
                 theta_k_cls=6,
                 feat_dim=256,
                 anchor_w=80.0,
                 dropout_p=0.2,
                 mode='resnet',
                 model_type='small',
                 xyz_mode=None):
        super().__init__()
        self.anchor_w = anchor_w
        self.theta_k_cls = theta_k_cls
        self.k_cls = k_cls  # anchor_num**2
        self.dropout_p = dropout_p
        self.mode = mode
        self.xyz_mode = mode
        if xyz_mode == 'pos_encode':
            self.embed_dim = 24
            self.patch_dim = self.embed_dim + 6
            self.rgb_embed = nn.Identity()
            self.xyz_encode = PosE_Initial(in_dim=3,
                                           out_dim=self.embed_dim,
                                           alpha=100,
                                           beta=1000)
            logging.info(f'Patchnet with pos xyz encode == {self.embed_dim}')
        elif xyz_mode == 'repsurf':
            self.embed_dim = 8
            self.patch_dim = self.embed_dim + 9
            self.rgb_embed = nn.Identity()
            self.xyz_encode = RepSurf(dim=self.embed_dim)
            logging.info(
                f'Patchnet with repsurf xyz encode == {self.embed_dim}')
        else:
            self.xyz_encode = None
            self.patch_dim = 6  # 1 -> z, 3 -> rgb/xyz, 4 -> rgbd, 6 -> rgbxyz
            logging.info(f'Patchnet with dim == {self.patch_dim}')
        if mode == 'repsurfresnet' and self.xyz_encode is not None:
            raise NotImplementedError(
                'Standalone xyz_encode is not needed when use repsurfresnet!')
        # feature extractor
        logging.info(f'Using {mode}-{model_type}')
        if mode in ['resnet', 'repsurfresnet']:
            num_planes = [feat_dim // 2**(3 - i) for i in range(4)]
            blocks_dict = {
                'tiny': BasicBlock,
                'small': BasicBlock,
                'base': BottleNeck,
                'large': BottleNeck
            }
            num_blocks_dict = {
                'tiny': [1, 1, 1, 1],
                'small': [2, 2, 2, 2],
                'base': [3, 3, 9, 3],
                'large': [3, 3, 27, 3]
            }
            num_blocks = num_blocks_dict[model_type]
            channels_str = ', '.join(list(map(str, num_planes)))
            logging.info(f'Patchnet channels: ({channels_str})')
            blocks_str = ', '.join(list(map(str, num_blocks)))
            logging.info(f'Patchnet blocks: ({blocks_str})')
            if mode == 'repsurfresnet':
                repsurf_mode = 'sample'
                logging.info(f'Using repsurf mode == {repsurf_mode}')
                self.backbone = RepSurfResNet(blocks_dict[model_type],
                                              in_dim=self.patch_dim,
                                              num_planes=num_planes,
                                              num_blocks=num_blocks,
                                              mode=repsurf_mode)
            else:
                self.backbone = ResNet(blocks_dict[model_type],
                                       in_dim=self.patch_dim,
                                       num_planes=num_planes,
                                       num_blocks=num_blocks)
            if blocks_dict[model_type] is BottleNeck:
                feat_dim *= 4
        elif mode == 'convnext':
            logging.info('Using convnext for patchgraspnet')
            num_planes = [int(feat_dim * 1.5) // 2**(3 - i) for i in range(4)]
            num_blocks_dict = {
                'small': [2, 2, 2, 2],
                'base': [3, 3, 9, 3],
                'large': [3, 3, 27, 3]
            }
            num_blocks = num_blocks_dict[model_type]
            channels_str = ', '.join(list(map(str, num_planes)))
            logging.info(f'Patchnet channels: ({channels_str})')
            blocks_str = ', '.join(list(map(str, num_blocks)))
            logging.info(f'Patchnet blocks: ({blocks_str})')
            self.backbone = ConvNeXt(in_chans=self.patch_dim,
                                     feat_chans=feat_dim,
                                     depths=num_blocks,
                                     dims=num_planes,
                                     drop_path_rate=0.1,
                                     layer_scale_init_value=1e-6)
        elif mode == 'internimage':
            logging.info('Using internimage for patchgraspnet')
            num_blocks_dict = {
                'small': [2, 2, 2, 2],
                'base': [3, 3, 9, 3],
                'large': [3, 3, 27, 3]
            }
            num_blocks = num_blocks_dict[model_type]
            num_groups = [2, 4, 8, 16]
            blocks_str = ', '.join(list(map(str, num_blocks)))
            logging.info(f'Patchnet blocks: ({blocks_str})')
            groups_str = ', '.join(list(map(str, num_groups)))
            logging.info(f'Patchnet groups: ({groups_str})')
            self.backbone = InternImage(core_op='DCNv3',
                                        in_channels=self.patch_dim,
                                        feat_dim=feat_dim,
                                        depths=num_blocks,
                                        groups=num_groups,
                                        mlp_ratio=4.0,
                                        offset_scale=1.0,
                                        layer_scale=None,
                                        post_norm=False,
                                        drop_path_rate=0.1)
        elif mode == 'permutator':
            logging.info('Using permutator for patchgraspnet')
            num_planes = [feat_dim * 16]
            patch_size = 4
            depth = 16
            expansion_factor = 3
            logging.info(
                f'Patch size: {patch_size} Depth: {depth} Factor: {expansion_factor}'
            )
            self.backbone = Permutator(
                image_size=64,
                patch_size=patch_size,
                in_dim=self.patch_dim,
                dim=num_planes[-1],
                depth=depth,
                segments=feat_dim * 16 // 64 *
                patch_size,  # dim // (image_size // patch_size)
                num_classes=0,
                expansion_factor=expansion_factor,
                dropout=0.)
        else:
            raise NotImplementedError
        patch_backbone_params = sum(p.numel()
                                    for p in self.backbone.parameters())
        logging.info(f'patch backbone paras == {patch_backbone_params}')

        neck_dim = 256
        # stage 1
        self.width_reg = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_cls = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_offset = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                          nn.Dropout(dropout_p),
                                          nn.Linear(neck_dim, theta_k_cls))
        # stage 2
        # info_size, info_dim = 2, 32
        # self.info_layer = LinearLNReLU(info_size, info_dim)
        # self.feature_layer = ResMLP(feat_dim + info_dim, feat_dim)
        self.anchor_cls = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls))
        self.offset_reg = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls * 3))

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

    def forward(self, patches):
        # stage0: get features
        patches = patches.permute(0, 3, 1, 2).contiguous()
        if self.xyz_encode is not None:
            rgbs = self.rgb_embed(patches[:, :3])
            xyzs = self.xyz_encode(patches[:, 3:])
            patches = torch.cat([rgbs, xyzs], 1)
        elif self.patch_dim < 6:
            # using rgbd
            if self.patch_dim == 4:
                index = torch.LongTensor([0, 1, 2, 5])
            elif self.patch_dim == 3:
                index = torch.LongTensor([3, 4, 5])
            elif self.patch_dim == 1:
                index = torch.LongTensor([5])
            else:
                raise NotImplementedError
            patches = patches[:, index]
        features = self.backbone(patches)
        # f = F.adaptive_max_pool2d(features[-1], 1)
        f = F.adaptive_avg_pool2d(features[-1], 1)
        f = torch.flatten(f, 1)
        # stage1: get theta, theta_offset and width
        theta_cls = self.theta_cls(f)
        theta_offset = self.theta_offset(f)
        width_reg = self.width_reg(f)

        # get infos
        # infos = get_grasp_infos(theta_cls, theta_offset, width_reg,
        #                         self.anchor_w)

        # stage2: get anchors, offset and z_offset
        # info_features = self.info_layer(infos)
        # x = torch.cat([f, info_features], 1)
        # x = self.feature_layer(f, x)
        # pred = self.anchor_cls(x)
        # offset = self.offset_reg(x).view(-1, self.k_cls, 3)

        pred = self.anchor_cls(f)
        offset = self.offset_reg(f).view(-1, self.k_cls, 3)
        return features, pred, offset, theta_cls, theta_offset, width_reg


if __name__ == '__main__':
    net = PointMultiGraspNet(k_cls=49,
                             embed_dim=16,
                             dim_expansion=[4, 4],
                             pre_blocks=[1, 1],
                             pos_blocks=[1, 1],
                             k_neighbors=[16, 16],
                             reducers=[4, 4])
    net = net.cuda()
    input_data = torch.randn((64, 512, 3), dtype=torch.float32, device='cuda')
    net(input_data)

    T = 100
    start = time()
    with torch.no_grad():
        for i in range(T):
            a = net(input_data)
            torch.cuda.synchronize()
    print((time() - start) * 1e3 / T)
