import itertools
import logging
import math
from time import time

import MinkowskiEngine as ME
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# import torchsparse
from pytorch3d.ops import knn_points
# from torchsparse.utils.quantize import sparse_quantize
import e2cnn.nn as enn
import matplotlib
from e2cnn import gspaces

from .convnext import ConvNeXt
from .efficientnet import EfficientNet
# from .dcn import InternImage
from .minfcnn import MinkowskiFCNN
from .mixer import MLPMixer, Permutator
from .ml_decoder import GroupFC, MLDecoder
from .pointmlp import Model as PointMLP
from .pointnet import PointNetfeat
from .pointnn import Point_NN
from .pointpn import Point_PN
from .pos_encode import PosE_Initial
from .repsurf import RepSurf
from .resnet import BasicBlock, BottleNeck, HGGDResNet, RepSurfResNet, ResNet, CoordResNet
from .e2cnn_resnet import EquiResNet, EquiResBlock, EquiCoordResNet, equi_conv2d
from .TVconv import MobileNetV2
from .gradient_reversal import GradientReversal
# from .tinyvit import TinyVit
# from .cbam import ChannelAttention, SpatialAttention
# from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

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
def get_grasp_infos(theta_cls, theta_offset, width_reg):
    # get anchor position
    anchors = theta_cls.sigmoid().clip(eps, 1 - eps).max(1)[1]  # (B, 1)
    anchors = anchors.unsqueeze(1)
    da = torch.gather(theta_offset.clip(-0.5, 0.5), dim=1, index=anchors)
    # get normalized w
    w = torch.gather(width_reg, dim=1, index=anchors)
    # get theta
    theta_range = torch.pi
    anchor_step = theta_range / theta_cls.shape[1]
    theta = anchor_step * (anchors + da + 0.5) - theta_range / 2
    return torch.cat([theta, w], 1)


def build_domain_classifier(in_dim, dropout_p, neck_dim=256):
    return nn.Sequential(LinearLNReLU(in_dim, neck_dim), nn.Dropout(dropout_p),
                         nn.Linear(neck_dim, 2))


class PointMultiGraspNet(nn.Module):

    def __init__(self,
                 k_cls,
                 in_dim=6,
                 points=512,
                 theta_k_cls=6,
                 embed_dim=256,
                 dim_expansion=[4, 4],
                 pre_blocks=[1, 1],
                 pos_blocks=[1, 1],
                 k_neighbors=[16, 16],
                 reducers=[4, 4],
                 anchor_w=100.0,
                 dropout_p=0.2,
                 mode='pointmlp',
                 use_info=True,
                 use_grl=False,
                 grl_alpha=1.0):
        super().__init__()
        self.mode = mode
        self.anchor_w = anchor_w
        self.theta_k_cls = theta_k_cls
        self.k_cls = k_cls  # anchor_num**2
        self.dropout_p = dropout_p
        self.in_dim = in_dim
        self.use_info = use_info
        self.use_grl = use_grl
        # Save original embed_dim for pointnn mode
        original_embed_dim = embed_dim
        embed_dim //= 16  # to align with patchnet

        logging.info(f'Localnet use_info is set to {use_info}')
        logging.info(f'Localpcnet with embed_dim == {embed_dim}')

        mid_dim, neck_dim = 512, 256

        # feature extractor
        if mode == 'pointnet':
            self.pointnet = PointNetfeat(feature_len=self.in_dim)
            point_feat_dim = 1024
        elif mode == 'pointmlp':
            self.pointmlp = PointMLP(in_dim=self.in_dim,
                                     feature_dim=None,
                                     points=points,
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
            norm_space = True
            self.spatial_center = 0.15  # for easier rgb and depth fusion
            self.voxel_size = 0.005  # (60, 60, 60)
            if norm_space:
                logging.info('Using normalized voxel_size for minfcnn!')
                self.spatial_center = 0
                self.voxel_size /= anchor_w / 1e3
            channels = (embed_dim, ) + tuple(
                [embed_dim * 2**i for i in range(4)])
            point_feat_dim = 2 * channels[-1]  # embed_dim * 2**4
            channels_str = ', '.join(list(map(str, channels)))
            logging.info(f'Using MinFCNN as point backbone')
            logging.info(
                f'channels: ({channels_str}), out_channel: {point_feat_dim}')
            self.minfcnn = MinkowskiFCNN(in_channel=self.in_dim,
                                         out_channel=point_feat_dim,
                                         channels=channels,
                                         D=3,
                                         use_resblock=True,
                                         z_pool=True)
            minfcnn_params = sum(p.numel() for p in self.minfcnn.parameters())
            logging.info(f'minfcnn paras == {minfcnn_params}')
        elif mode == 'pointpn':
            embed_dim = embed_dim * 3
            dim_expansion = [2, 2, 2, 1]
            point_feat_dim = embed_dim * np.prod(dim_expansion)
            self.pointpn = Point_PN(in_channels=self.in_dim,
                                    input_points=points,
                                    num_stages=4,
                                    embed_dim=embed_dim,
                                    k_neighbors=16,
                                    beta=100,
                                    alpha=1000,
                                    LGA_block=[2, 1, 1, 1],
                                    dim_expansion=dim_expansion)
            pointpn_params = sum(p.numel() for p in self.pointpn.parameters())
            logging.info(f'pointpn paras == {pointpn_params}')
        elif mode == 'pointnn':
            # Non-parametric Point-NN feature extractor
            # Use original embed_dim (before division by 16)
            # Note: embed_dim will be multiplied by 2**num_stages internally
            point_feat_dim = original_embed_dim * (
                2**4)  # embed_dim doubles per stage
            # Adjust k_neighbors based on number of points
            # After 4 stages: points -> points/16, need k_neighbors < min_group_size
            min_group_size = points // 16
            k_neighbors = min(32, min_group_size - 1)
            k_neighbors = max(16, k_neighbors)
            self.pointnn = Point_NN(input_points=points,
                                    num_stages=4,
                                    embed_dim=original_embed_dim,
                                    k_neighbors=k_neighbors,
                                    beta=1000,
                                    alpha=100)
            logging.info(f'Using Point-NN (non-parametric) feature extractor')
            logging.info(f'pointnn feature dim == {point_feat_dim}')
            logging.info(f'pointnn k_neighbors == {k_neighbors}')
        elif mode == 'hybridpointnn':
            # Hybrid: 2D CNN + 3D Non-parametric aggregation
            from .hybridpointnn import HybridPointNNGraspNet
            # Note: HybridPointNN handles its own architecture
            # point_feat_dim will be set by the hybrid model
            # Memory-efficient config: embed_dim=48, num_stages=3, points=256 -> 384 dim
            self.hybridnet = HybridPointNNGraspNet(
                k_cls=k_cls,
                in_dim=self.in_dim,
                points=points,
                theta_k_cls=theta_k_cls,
                embed_dim=original_embed_dim,
                anchor_w=anchor_w,
                dropout_p=dropout_p,
                use_info=use_info,
                k_neighbors=16,
                cnn_backbone='resnet18',
                freeze_cnn=False,
                cnn_feat_dim=128,  # Reduced from 256 for memory
                num_stages=4)
            # Get the actual feature dimension from hybridnet
            # Point-NN output: embed_dim * (2 ** num_stages)
            # For memory config: 48 * (2 ** 3) = 384
            point_feat_dim = self.hybridnet.theta_cls.in_features
            logging.info(f'Using HybridPointNN (2D CNN + 3D Non-parametric)')
            logging.info(f'  Feature dim: {point_feat_dim}')
            # Use identity projection since hybridnet already outputs correct dim
            self.feature_project = nn.Identity()
        else:
            raise RuntimeError(f'Network mode {mode} not found!')

        domain_input_dim = point_feat_dim if mode == 'hybridpointnn' else mid_dim
        self.feature_project = nn.Sequential(
            LinearLNReLU(point_feat_dim, mid_dim), nn.Dropout(dropout_p))

        info_dim, neck_dim = 2, 256

        # heads
        self.width_reg = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_cls = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))
        self.theta_offset = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                          nn.Dropout(dropout_p),
                                          nn.Linear(neck_dim, theta_k_cls))
        if self.use_info:
            self.info_layer = LinearLNReLU(info_dim, 32)
            self.feat_layer = ResMLP(mid_dim + 32, mid_dim)
        self.anchor_cls = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls))
        self.offset_reg = nn.Sequential(LinearLNReLU(mid_dim, neck_dim),
                                        nn.Dropout(dropout_p),
                                        nn.Linear(neck_dim, k_cls * 3))
        if self.use_grl:
            self.grl = GradientReversal(alpha=grl_alpha)
            self.domain_classifier = build_domain_classifier(domain_input_dim,
                                                             dropout_p,
                                                             neck_dim=neck_dim)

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

    def set_grl_alpha(self, alpha):
        if self.use_grl:
            self.grl.set_alpha(alpha)

    def _forward_domain_classifier(self, feat):
        return self.domain_classifier(self.grl(feat))

    def forward(self, points, patches=None):
        # stage0: get features
        if self.mode == 'pointnet':
            points = points.transpose(1, 2).contiguous()  # (B, 3, N)
            features = self.pointnet(points)
        elif self.mode == 'pointmlp':
            if self.in_dim == 6:
                features = self.pointmlp(
                    points.transpose(1, 2).clone(), points[..., 3:])
            else:
                features = self.pointmlp(points.transpose(1, 2).clone(), points)
        elif self.mode == 'minfcnn':
            # pre-process for sparse tensor
            feats = points.clone()
            points = points[..., 3:].clone()
            # move center to spatial_center then quant to voxel
            points += self.spatial_center
            # points = torch.clip(points + self.spatial_center, eps,
            #                     self.spatial_center * 2 - eps)
            points /= self.voxel_size
            points, feats = ME.utils.sparse_collate(list(points), list(feats))
            # point pruning
            # mask = (torch.abs(feats) < self.spatial_center).all(-1)
            # points, feats = ME.utils.sparse_quantize(points[mask].float(),
            #                                          feats[mask].float(),
            #                                          return_index=False,
            #                                          return_inverse=False)
            points, feats = ME.utils.sparse_quantize(points.float(),
                                                     feats.float(),
                                                     return_index=False,
                                                     return_inverse=False)
            mink_input = ME.TensorField(features=feats,
                                        coordinates=points,
                                        device='cuda')
            features = self.minfcnn(mink_input, return_maps=False).F
        elif self.mode == 'pointpn':
            # Point_PN expects: forward(x, xyz) where x is features, xyz is coordinates
            # points: [B, N, 6] -> [xyz: 0-2, features: 3-5] (features can be rgb or other)
            # in_dim=6, so pass all 6 channels as features, and xyz as coordinates
            features = self.pointpn(
                points.transpose(
                    1, 2).contiguous(),  # features: all channels [B, 6, N]
                points[..., :3].contiguous())  # xyz coordinates [B, N, 3]
        elif self.mode == 'pointnn':
            # Point-NN takes xyz as input [B, N, 3] (non-parametric)
            # Point_NN.forward() internally permutes to [B, 3, N]
            xyz = points[..., 3:].contiguous()
            features = self.pointnn(xyz)
        elif self.mode == 'hybridpointnn':
            # HybridPointNN expects patches [B, H, W, 6] format
            # Convert from points format back to patches
            # This is a simplified version - assumes patches are passed correctly
            # The actual patch extraction should be done before calling forward
            if patches is not None:
                features, pred, offset, theta_cls, theta_offset, width_reg = self.hybridnet(
                    patches)
                if self.use_grl and self.training:
                    source_cls = self._forward_domain_classifier(features)
                    return (features, pred, offset, theta_cls, theta_offset,
                            width_reg, source_cls)
                return features, pred, offset, theta_cls, theta_offset, width_reg
            else:
                raise ValueError(
                    'HybridPointNN requires patches input, not points')

        f = self.feature_project(features)

        # get theta, theta_offset and width
        theta_cls = self.theta_cls(f)
        theta_offset = self.theta_offset(f)
        width_reg = self.width_reg(f)
        # get anchors, offset and z_offset
        if self.use_info:
            info = get_grasp_infos(theta_cls, theta_offset, width_reg)
            info = self.info_layer(info)
            f = self.feat_layer(f, torch.cat([f, info], 1))
        pred = self.anchor_cls(f)
        offset = self.offset_reg(f).view(-1, self.k_cls, 3)
        if self.use_grl and self.training:
            source_cls = self._forward_domain_classifier(f)
            return (features, pred, offset, theta_cls, theta_offset, width_reg,
                    source_cls)

        return features, pred, offset, theta_cls, theta_offset, width_reg


class PatchMultiGraspNet(nn.Module):

    def __init__(self,
                 k_cls,
                 theta_k_cls=6,
                 feat_dim=256,
                 anchor_w=100.0,
                 anchor_upsample=False,
                 dropout_p=0.2,
                 mode='tinyvit',
                 model_type='small',
                 xyz_mode=None,
                 use_sam=False,
                 use_info=False,
                 use_grl=False,
                 grl_alpha=1.0,
                 pool='avg'):
        super().__init__()
        self.anchor_w = anchor_w
        self.theta_k_cls = theta_k_cls
        self.k_cls = k_cls  # anchor_num**2
        self.dropout_p = dropout_p
        self.mode = mode
        self.xyz_mode = mode
        self.anchor_upsample = anchor_upsample
        self.use_info = use_info
        self.use_sam = use_sam
        self.pool = pool
        self.use_grl = use_grl
        assert pool in ['avg', 'max', 'linear']

        logging.info(f'Localnet use_info is set to {use_info}')
        logging.info(f'Using {pool} feature pooling layer')

        if use_sam:
            encoder_type = 'vit_t'
            sam_checkpoint = './weights/mobile_sam.pt'
            mobile_sam = sam_model_registry[encoder_type](
                checkpoint=sam_checkpoint)
            mobile_sam.cuda()
            mobile_sam.eval()
            self.sam = SamPredictor(mobile_sam)
            for para in self.sam.model.parameters():
                para.requires_grad_(False)
            self.xyz_encode = nn.Sequential(nn.Conv2d(3, 256, 3, 1, 1),
                                            nn.BatchNorm2d(256),
                                            nn.LeakyReLU(True))
            self.patch_dim = 512
        else:
            if xyz_mode == 'pos_encode':
                self.embed_dim = 72
                self.patch_dim = 3 + self.embed_dim  # rgb + pos_encoding
                self.rgb_embed = nn.Identity()
                self.xyz_encode = PosE_Initial(in_dim=3,
                                               out_dim=self.embed_dim,
                                               alpha=100,
                                               beta=10)
                logging.info(
                    f'Patchnet with pos xyz encode == {self.embed_dim}')
            elif xyz_mode == 'repsurf':
                self.embed_dim = 8
                self.patch_dim = self.embed_dim + 6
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
        if mode in [
                'resnet', 'coordresnet', 'repsurfresnet', 'e2cnnresnet',
                'e2cnncoordresnet'
        ]:
            blocks_dict = {
                'tiny': BasicBlock,
                'tiny-bottleneck': BottleNeck,
                'small': BasicBlock,
                'small-bottleneck': BottleNeck,
                'base': BottleNeck,
                'large': BottleNeck
            }
            num_blocks_dict = {
                'tiny': [1, 1, 1, 1],
                'tiny-bottleneck': [1, 1, 1, 1],
                'small': [2, 2, 2, 2],
                'small-bottleneck': [2, 2, 2, 2],
                'base': [3, 3, 9, 3],
                'large': [3, 3, 27, 3]
            }
            block_type = blocks_dict[model_type]
            num_blocks = num_blocks_dict[model_type]
            # to keep the final feat_dim equal
            if block_type is BottleNeck:
                num_planes = [feat_dim // 2**(5 - i) for i in range(4)]
            else:
                num_planes = [feat_dim // 2**(3 - i) for i in range(4)]
            channels_str = ', '.join(list(map(str, num_planes)))
            logging.info(f'Patchnet channels: ({channels_str})')
            blocks_str = ', '.join(list(map(str, num_blocks)))
            logging.info(f'Patchnet blocks: ({blocks_str})')
            if mode == 'repsurfresnet':
                repsurf_mode = 'sample'
                logging.info(f'Using repsurf mode == {repsurf_mode}')
                self.backbone = RepSurfResNet(block_type,
                                              in_dim=self.patch_dim,
                                              num_planes=num_planes,
                                              num_blocks=num_blocks,
                                              mode=repsurf_mode)
            elif mode == 'coordresnet':
                self.backbone = CoordResNet(block_type,
                                            in_dim=self.patch_dim,
                                            num_planes=num_planes,
                                            num_blocks=num_blocks,
                                            dedifferential=True)
            elif mode == 'e2cnnresnet':
                N = 8
                self.backbone = EquiResNet(EquiResBlock,
                                           in_dim=self.patch_dim,
                                           num_planes=num_planes,
                                           num_blocks=num_blocks,
                                           N=N)
            elif mode == 'e2cnncoordresnet':
                N = 8
                channel_mul = 2
                self.backbone = EquiCoordResNet(EquiResBlock,
                                                in_dim=self.patch_dim,
                                                num_planes=num_planes,
                                                num_blocks=num_blocks,
                                                N=N,
                                                channel_mul=channel_mul)
            else:
                self.backbone = ResNet(block_type,
                                       in_dim=self.patch_dim,
                                       num_planes=num_planes,
                                       num_blocks=num_blocks)
        elif mode == 'efficientnet':
            self.backbone = EfficientNet(model_type=model_type,
                                         embed_dim=feat_dim,
                                         coord_gated=False)
        elif mode == 'mobilenet':
            width_dict = {'tiny': 0.5, 'small': 0.8, 'base': 1.0}
            self.backbone = MobileNetV2(in_dim=self.patch_dim,
                                        feat_dim=feat_dim,
                                        width_mul=width_dict[model_type])
        elif mode == 'convnext':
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
        elif mode == 'hybridpointnn':
            # Hybrid: 2D CNN + 3D Non-parametric Point-NN
            from .hybridpointnn import HybridPointNNGraspNet
            logging.info('Using HybridPointNN (2D CNN + 3D Non-parametric)')
            # Memory-efficient config: embed_dim=48, num_stages=3, points=256 -> 384 dim
            self.hybridnet = HybridPointNNGraspNet(
                k_cls=k_cls,
                in_dim=self.patch_dim,  # 6 for RGB+XYZ
                points=256,  # Fixed for memory efficiency
                theta_k_cls=theta_k_cls,
                embed_dim=feat_dim,
                anchor_w=anchor_w,
                dropout_p=dropout_p,
                use_info=use_info,
                k_neighbors=16,
                cnn_backbone='resnet18',
                freeze_cnn=False,
                cnn_feat_dim=128,  # Reduced from 256 for memory
                num_stages=4)
            # Override feature extraction - hybridnet does it all
            self.backbone = None
            self.pool_layer = None
        elif mode == 'bevfusion':
            self.spatial_center = 0.096
            self.voxel_size = 0.003
            self.image_backbone = CoordResNet(BasicBlock,
                                              in_dim=6,
                                              num_planes=[64, 128, 256],
                                              num_blocks=[2, 2, 2])
            self.point_backbone = MinkowskiFCNN(in_channel=3,
                                                out_channel=256,
                                                channels=(16, 32, 64, 128, 256),
                                                kernel_size=3,
                                                D=3,
                                                use_resblock=True,
                                                z_pool=True)
            image_params = sum(p.numel()
                               for p in self.image_backbone.parameters()
                               if p.requires_grad)
            logging.info(f'rgb paras == {image_params}')
            point_params = sum(p.numel()
                               for p in self.point_backbone.parameters()
                               if p.requires_grad)
            logging.info(f'xyz paras == {point_params}')
            self.rgb_neck = nn.Sequential(nn.Conv2d(256, 256, 1),
                                          nn.BatchNorm2d(256))
            self.xyz_neck = nn.Sequential(nn.Conv2d(256, 256, 1),
                                          nn.BatchNorm2d(256))
            self.ca = ChannelAttention(in_planes=512, ratio=16)
            self.sa = SpatialAttention(kernel_size=7)
            self.conv = nn.Sequential(
                BasicBlock(in_channels=512, out_channels=256, kernel_size=3),
                BasicBlock(in_channels=256, out_channels=256, kernel_size=3))

        else:
            raise NotImplementedError(f'Mode {mode} not implemented!')

        # feature pooling
        if pool == 'max':
            self.pool_layer = nn.AdaptiveMaxPool2d(1)
        elif pool == 'avg':
            self.pool_layer = nn.AdaptiveAvgPool2d(1)
        else:
            # feature maps size should be BxCx4x4
            # no padding to get linear
            self.pool_layer = nn.Conv2d(feat_dim, feat_dim, 4, 1, 0)

        domain_input_dim = (self.hybridnet.theta_cls.in_features
                            if mode == 'hybridpointnn' else feat_dim)
        info_dim, neck_dim = 2, 256
        # heads
        if mode == 'e2cnncoordresnet':
            r2_act = gspaces.Rot2dOnR2(N=N)
            self.theta_cls = nn.Sequential(
                equi_conv2d(feat_dim * channel_mul // N,
                            neck_dim,
                            kernel_size=3,
                            stride=1,
                            last=True),
                enn.R2Conv(enn.FieldType(r2_act,
                                         neck_dim * [r2_act.trivial_repr]),
                           enn.FieldType(r2_act,
                                         theta_k_cls * [r2_act.trivial_repr]),
                           kernel_size=4,
                           padding=0))
            self.theta_offset = nn.Sequential(
                equi_conv2d(feat_dim * channel_mul // N,
                            neck_dim,
                            kernel_size=3,
                            stride=1,
                            last=True),
                enn.R2Conv(enn.FieldType(r2_act,
                                         neck_dim * [r2_act.trivial_repr]),
                           enn.FieldType(r2_act,
                                         theta_k_cls * [r2_act.trivial_repr]),
                           kernel_size=4,
                           padding=0))
        else:
            self.theta_cls = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                           nn.Dropout(dropout_p),
                                           nn.Linear(neck_dim, theta_k_cls))
            self.theta_offset = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                              nn.Dropout(dropout_p),
                                              nn.Linear(neck_dim, theta_k_cls))

        self.width_reg = nn.Sequential(LinearLNReLU(feat_dim, neck_dim),
                                       nn.Dropout(dropout_p),
                                       nn.Linear(neck_dim, theta_k_cls))

        if self.use_grl:
            self.grl = GradientReversal(alpha=grl_alpha)
            self.domain_classifier = build_domain_classifier(domain_input_dim,
                                                             dropout_p,
                                                             neck_dim=neck_dim)

        if self.anchor_upsample:
            # grasp detection as super resolution
            cur_dim = feat_dim
            self.anchor_upsample_layers = nn.ModuleList()
            for i in range(int(np.log2(np.sqrt(k_cls)))):
                # using pixel shuffle
                out_channels = 2**2 * (cur_dim // 2)
                conv_block = blocks_dict[model_type](
                    in_channels=cur_dim,
                    out_channels=out_channels //
                    blocks_dict[model_type].expansion)
                self.anchor_upsample_layers.append(nn.Sequential(conv_block))
                cur_dim //= 2
            self.anchor_cls = nn.Conv2d(cur_dim, 1, 1)
            self.offset_reg = nn.Conv2d(cur_dim, 3, 1)
        else:
            if self.use_info:
                self.info_layer = LinearLNReLU(info_dim, 32)
                self.feat_layer = ResMLP(feat_dim + 32, feat_dim)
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

    def set_grl_alpha(self, alpha):
        if self.use_grl:
            self.grl.set_alpha(alpha)

    def _forward_domain_classifier(self, feat):
        return self.domain_classifier(self.grl(feat))

    def forward(self, patches):
        # HybridPointNN mode - direct pass to hybridnet
        if self.mode == 'hybridpointnn':
            # patches are [B, H, W, 6] already
            features, pred, offset, theta_cls, theta_offset, width_reg = self.hybridnet(
                patches)
            if self.use_grl and self.training:
                source_cls = self._forward_domain_classifier(features)
                return (features, pred, offset, theta_cls, theta_offset,
                        width_reg, source_cls)
            return features, pred, offset, theta_cls, theta_offset, width_reg

        patches = patches.permute(0, 3, 1, 2).contiguous()
        # use sam to get rgb feats
        if self.use_sam:
            up_size = 1024
            # rgb feats
            with torch.no_grad():
                upsampled_rgbs = F.interpolate(patches[:, :3],
                                               size=(up_size, up_size),
                                               mode='bilinear')
                upsampled_rgbs *= 255.0  # 0~255 for vit input
                self.sam.set_torch_image(upsampled_rgbs,
                                         original_image_size=(up_size, up_size))
                sam_rgb_feats = self.sam.features.clone()
            # depth feats
            # with torch.no_grad():
            #     upsampled_depths = F.interpolate(patches[:, -1],
            #                                       size=(up_size, up_size),
            #                                       mode='nearest')
            #     upsampled_depths = (upsampled_depths - upsampled_depths.min()
            #                         ) / (upsampled_depths - upsampled_depths)
            #     upsampled_depths = matplotlib.colormaps['plasma'](
            #         d) * 255  # 0~255 for vit input
            #     self.sam.set_torch_image(upsampled_depths,
            #                              original_image_size=(up_size, up_size))
            #     sam_depth_feats = self.sam.features.clone()
            xyz_feats = self.xyz_encode(patches[:, 3:])
            patches = torch.cat([sam_rgb_feats, xyz_feats], 1)
            # patches = torch.cat([sam_rgb_feats, sam_depth_feats, xyz_feats], 1)
        else:
            # stage0: get features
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

        if self.mode == 'bevfusion':
            # image feature extraction
            image_features = self.image_backbone(patches)
            if isinstance(image_features, list):
                image_features = image_features[-1]
            # point feature extraction
            B = patches.shape[0]
            # pre-process for sparse tensor
            points = patches[:, 3:].reshape(B, 3, -1).transpose(1, 2).clone()
            feats = points.clone()
            # move center to spatial_center then quant to voxel
            points += self.spatial_center
            points = torch.clip(points + self.spatial_center, eps,
                                self.spatial_center * 2 - eps)
            points /= self.voxel_size
            points, feats = ME.utils.sparse_collate(list(points), list(feats))
            # point pruning
            points, feats = ME.utils.sparse_quantize(points.float(),
                                                     feats.float(),
                                                     return_index=False,
                                                     return_inverse=False)
            mink_input = ME.TensorField(features=feats,
                                        coordinates=points,
                                        device='cuda')
            point_features = self.point_backbone(mink_input, return_maps=True)
            point_features, _, _ = point_features.dense()
            point_features = point_features.squeeze()
            # fusion
            image_features = self.rgb_neck(image_features)
            point_features = self.xyz_neck(point_features)
            features = torch.cat([image_features, point_features], 1)
            features = F.leaky_relu(features)
            # attention
            features = features * self.ca(features)
            features = features * self.sa(features)
            features = self.conv(features)
        else:
            features = self.backbone(patches)
            if isinstance(features, tuple):
                # e2cnncoordresnet
                equi_f, f = features
                equi_f, f = equi_f[-1], f[-1]
                # get theta, theta_offset from equivariant features
                theta_cls = self.theta_cls(equi_f).tensor.squeeze()
                theta_offset = self.theta_offset(equi_f).tensor.squeeze()
                # pooling features
                f = self.pool_layer(f).flatten(1)
                # get others from normal features
                width_reg = self.width_reg(f)
                # get anchors, offset and z_offset
                if self.use_info:
                    info = get_grasp_infos(theta_cls, theta_offset, width_reg)
                    info = self.info_layer(info)
                    f = self.feat_layer(f, torch.cat([f, info], 1))
                pred = self.anchor_cls(f)
                offset = self.offset_reg(f).view(-1, self.k_cls, 3)
                if self.use_grl and self.training:
                    source_cls = self._forward_domain_classifier(f)
                    return (features, pred, offset, theta_cls, theta_offset,
                            width_reg, source_cls)

                return features, pred, offset, theta_cls, theta_offset, width_reg

        if isinstance(features, list):
            feat_map = features[-1]
        else:
            feat_map = features
        # pooling features
        feat_map = self.pool_layer(feat_map)
        f = feat_map.flatten(1)
        # f = self.pool_layer(feat_map).flatten(1)

        # get theta, theta_offset and width
        theta_cls = self.theta_cls(f)
        theta_offset = self.theta_offset(f)
        width_reg = self.width_reg(f)

        if self.anchor_upsample:
            # super resolution
            for i, block in enumerate(self.anchor_upsample_layers):
                # feat_map = features[-(i + 2)] + block(feat_map)
                feat_map = block(feat_map)
                feat_map = F.pixel_shuffle(feat_map, 2)
            pred = self.anchor_cls(feat_map).flatten(1)
            offset = self.offset_reg(feat_map).permute(0, 2, 3, 1).reshape(
                -1, self.k_cls, 3)
        else:
            # get anchors, offset and z_offset
            if self.use_info:
                info = get_grasp_infos(theta_cls, theta_offset, width_reg)
                info = self.info_layer(info)
                f = self.feat_layer(f, torch.cat([f, info], 1))
            pred = self.anchor_cls(f)
            offset = self.offset_reg(f).view(-1, self.k_cls, 3)
        if self.use_grl and self.training:
            source_cls = self._forward_domain_classifier(f)
            return (features, pred, offset, theta_cls, theta_offset, width_reg,
                    source_cls)
        return features, pred, offset, theta_cls, theta_offset, width_reg


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = False
    net = PointMultiGraspNet(k_cls=49,
                             mode='minfcnn',
                             embed_dim=512,
                             dim_expansion=[4, 4],
                             pre_blocks=[2, 2],
                             pos_blocks=[2, 2],
                             k_neighbors=[16, 16],
                             reducers=[4, 4])
    # net = PatchMultiGraspNet(k_cls=49,
    #                          feat_dim=256,
    #                          anchor_w=60,
    #                          dropout_p=0.2,
    #                          mode='resnet',
    #                          model_type='small',
    #                          xyz_mode=None,
    #                          use_info=True)
    net = net.cuda()
    net.eval()
    input_data = torch.randn((48, 1024, 6), dtype=torch.float32, device='cuda')
    # input_data = torch.randn((48, 64, 64, 6), dtype=torch.float32, device='cuda')
    net(input_data)

    T = 100
    total_time = 0
    with torch.no_grad():
        for i in range(T):
            start = time()
            a = net(input_data)
            torch.cuda.synchronize()
            total_time += time() - start
            torch.cuda.empty_cache()
    print(total_time * 1e3 / T)
