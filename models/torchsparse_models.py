from time import time
from typing import List, Tuple, Union

import numpy as np
import torch
import torchsparse.nn.functional as F
from torch import nn
from torchsparse import SparseTensor
from torchsparse import nn as spnn

F.set_kmap_mode('hashmap')
# F.set_conv_mode(2)
# F.set_downsample_mode("spconv")


@torch.jit.script
def global_max_pool(coords: torch.Tensor, feats: torch.Tensor,
                    batch_size: int) -> torch.Tensor:
    outputs = torch.zeros((batch_size, feats.shape[1]), device='cuda')
    for i in range(batch_size):
        mask = (coords[:, 0] == i)
        if mask.any():
            outputs[i] = torch.max(feats[mask], dim=0)[0]
    return outputs


class SparseConvBlock(nn.Sequential):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]] = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            spnn.Conv3d(in_channels,
                        out_channels,
                        kernel_size,
                        stride=stride,
                        dilation=dilation),
            spnn.BatchNorm(out_channels),
            spnn.LeakyReLU(True),
        )


class SparseConvTransposeBlock(nn.Sequential):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]] = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            spnn.Conv3d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                dilation=dilation,
                transposed=True,
            ),
            spnn.BatchNorm(out_channels),
            spnn.ReLU(True),
        )


class SparseResBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]] = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            spnn.Conv3d(in_channels,
                        out_channels,
                        kernel_size,
                        dilation=dilation,
                        stride=stride),
            spnn.BatchNorm(out_channels),
            spnn.ReLU(True),
            spnn.Conv3d(out_channels,
                        out_channels,
                        kernel_size,
                        dilation=dilation),
            spnn.BatchNorm(out_channels),
        )

        if in_channels != out_channels or np.prod(stride) != 1:
            self.shortcut = nn.Sequential(
                spnn.Conv3d(in_channels, out_channels, 1, stride=stride),
                spnn.BatchNorm(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = spnn.ReLU(True)

    def forward(self, x: SparseTensor) -> SparseTensor:
        x = self.relu(self.main(x) + self.shortcut(x))
        return x


class SparseResNet(nn.ModuleList):

    def __init__(
        self,
        blocks: List[Tuple[int, int, Union[int, Tuple[int, ...]],
                           Union[int, Tuple[int, ...]]]],
        *,
        in_channels: int = 4,
        width_multiplier: float = 1.0,
    ) -> None:
        super().__init__()
        self.blocks = blocks
        self.in_channels = in_channels
        self.width_multiplier = width_multiplier

        for num_blocks, out_channels, kernel_size, stride in blocks:
            out_channels = int(out_channels * width_multiplier)
            blocks = []
            for index in range(num_blocks):
                if index == 0:
                    blocks.append(
                        SparseConvBlock(
                            in_channels,
                            out_channels,
                            kernel_size,
                            stride=stride,
                        ))
                else:
                    blocks.append(
                        SparseResBlock(
                            in_channels,
                            out_channels,
                            kernel_size,
                        ))
                in_channels = out_channels
            self.append(nn.Sequential(*blocks))

    def forward(self, x: SparseTensor) -> List[SparseTensor]:
        outputs = []
        for i, module in enumerate(self):
            x = module(x)
            outputs.append(x)
        return outputs


class TSResnet(nn.Module):

    def __init__(self, embed_dim=16) -> None:
        super().__init__()
        self.net = SparseResNet(in_channels=3,
                                blocks=[(1, embed_dim, 5, 1),
                                        (2, embed_dim * 2, 3, 2),
                                        (2, embed_dim * 4, 3, 2),
                                        (2, embed_dim * 8, 3, 2),
                                        (2, embed_dim * 16, 3, 2)])

    def forward(self, x, batch_size):
        # network forward
        features = self.net(x)
        features = global_max_pool(features[-1].C, features[-1].F, batch_size)
        # to dense
        # features[-1].spatial_range = (batch_size, 4, 4, 4)
        # features = features[-1].dense().max(1)[0].max(1)[0].max(1)[0]
        # print(features.shape)
        return features
