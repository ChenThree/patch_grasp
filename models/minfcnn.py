import MinkowskiEngine as ME
import torch
import torch.nn as nn
from MinkowskiEngine.modules.resnet_block import BasicBlock, Bottleneck


class MinkowskiFCNN(ME.MinkowskiNetwork):

    def __init__(self,
                 in_channel,
                 out_channel=256,
                 channels=(16, 16, 32, 64, 128),
                 kernel_size=3,
                 D=3,
                 cls_num=None,
                 use_resblock=False,
                 z_pool=True):
        ME.MinkowskiNetwork.__init__(self, D)

        self.D = D
        self.cls_num = cls_num
        self.use_resblock = use_resblock
        if use_resblock:
            # resblock
            build_block = self.get_res_block
        else:
            # convblock
            build_block = self.get_conv_block

        self.mlp1 = self.get_mlp_block(in_channel, channels[0])
        self.conv1 = build_block(
            channels[0],
            channels[1],
            kernel_size=kernel_size,
            stride=1,
        )
        self.conv2 = build_block(
            channels[1],
            channels[2],
            kernel_size=kernel_size,
            stride=2,
        )
        self.conv3 = build_block(
            channels[2],
            channels[3],
            kernel_size=kernel_size,
            stride=2,
        )
        self.conv4 = build_block(
            channels[3],
            channels[4],
            kernel_size=kernel_size,
            stride=2,
        )
        self.conv5 = nn.Sequential(
            self.get_conv_block(channels[1] + channels[2] + channels[3] +
                                channels[4],
                                out_channel // 4,
                                kernel_size=3,
                                stride=2,
                                pool=False),
            self.get_conv_block(out_channel // 4,
                                out_channel // 2,
                                kernel_size=3,
                                stride=2,
                                pool=False),
            self.get_conv_block(out_channel // 2,
                                out_channel,
                                kernel_size=3,
                                stride=2,
                                pool=False))

        self.global_max_pool = ME.MinkowskiGlobalMaxPooling()

        if z_pool:
            # pool along z-axis for shape (8, 8, 8)
            self.z_max_pool = ME.MinkowskiMaxPooling((1, 1, 8), (1, 1, 8),
                                                     dimension=self.D)

        if self.cls_num is not None:
            self.final = nn.Sequential(
                self.get_mlp_block(out_channel, 512),
                ME.MinkowskiDropout(),
                self.get_mlp_block(512, 512),
                ME.MinkowskiLinear(512, cls_num, bias=True),
            )

        self.weight_initialization()

    def get_mlp_block(self, in_channel, out_channel):
        return nn.Sequential(
            ME.MinkowskiLinear(in_channel, out_channel, bias=False),
            ME.MinkowskiBatchNorm(out_channel),
            ME.MinkowskiLeakyReLU(),
        )

    def get_conv_block(self,
                       in_channel,
                       out_channel,
                       kernel_size,
                       stride,
                       pool=True):
        conv_blocks = nn.Sequential(
            ME.MinkowskiConvolution(
                in_channel,
                out_channel,
                kernel_size=kernel_size,
                stride=stride,
                dimension=self.D,
            ), ME.MinkowskiBatchNorm(out_channel), ME.MinkowskiLeakyReLU())
        if pool:
            conv_blocks.append(
                ME.MinkowskiMaxPooling(kernel_size=3,
                                       stride=2,
                                       dimension=self.D))
        return conv_blocks

    def get_res_block(self,
                      in_channel,
                      out_channel,
                      kernel_size=3,
                      blocks=2,
                      block=BasicBlock,
                      stride=2,
                      dilation=1):
        downsample = None
        if stride != 1 or in_channel != out_channel * block.expansion:
            downsample = nn.Sequential(
                ME.MinkowskiConvolution(
                    in_channel,
                    out_channel * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    dimension=self.D,
                ),
                ME.MinkowskiBatchNorm(out_channel * block.expansion),
            )
        layers = []
        layers.append(
            block(
                in_channel,
                out_channel,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
                dimension=self.D,
            ))
        in_channel = out_channel * block.expansion
        for _ in range(blocks - 1):
            layers.append(
                block(in_channel,
                      out_channel,
                      stride=1,
                      dilation=dilation,
                      dimension=self.D))

        return nn.Sequential(*layers)

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, ME.MinkowskiConvolution):
                ME.utils.kaiming_normal_(m.kernel,
                                         mode='fan_out',
                                         nonlinearity='relu')

            if isinstance(m, ME.MinkowskiBatchNorm):
                nn.init.constant_(m.bn.weight, 1)
                nn.init.constant_(m.bn.bias, 0)

    def forward(self, x: ME.TensorField, return_maps=False):
        x = self.mlp1(x)
        y = x.sparse()

        y1 = self.conv1(y)
        y2 = self.conv2(y1)
        y3 = self.conv3(y2)
        y4 = self.conv4(y3)

        x1 = y1.slice(x)
        x2 = y2.slice(x)
        x3 = y3.slice(x)
        x4 = y4.slice(x)

        x = ME.cat(x1, x2, x3, x4)
        y = self.conv5(x.sparse())

        if return_maps:
            if self.z_max_pool:
                return self.z_max_pool(y)
            return y

        out = self.global_max_pool(y)
        if self.cls_num is not None:
            return self.final(out).F

        return out


class MinFCNN(nn.Module):

    def __init__(self, embed_dim=64, class_num=40) -> None:
        super().__init__()
        self.voxel_size = 0.05
        self.net = MinkowskiFCNN(in_channel=3,
                                 out_channel=embed_dim * 16,
                                 cls_num=class_num,
                                 D=3)

    def forward(self, x):
        x = x.transpose(1, 2).contiguous()
        feats = x.clone()
        x /= self.voxel_size
        x, feats = ME.utils.sparse_collate(list(x), list(feats))
        x, feats = ME.utils.sparse_quantize(x.float(),
                                            feats.float(),
                                            return_index=False,
                                            return_inverse=False)
        mink_input = ME.TensorField(features=feats,
                                    coordinates=x,
                                    device='cuda')
        return self.net(mink_input)


if __name__ == '__main__':
    m = MinkowskiFCNN(in_channel=3, embedding_channel=512, D=3).cuda()
    voxel_size = 0.005
    pcs = torch.randn(
        (128, 512, 3), device='cuda', dtype=torch.float32) / voxel_size
    feats = torch.ones_like(pcs, device='cuda', dtype=torch.float32)
    pcs, feats = ME.utils.sparse_collate([pc for pc in pcs],
                                         [feat for feat in feats])
    pcs, feats = pcs.float(), feats.float()
    print(pcs.shape, feats.shape)
    pcs, feats, _, quantize2original = ME.utils.sparse_quantize(
        pcs, feats, return_index=True, return_inverse=True)
    mink_input = ME.TensorField(features=feats, coordinates=pcs, device='cuda')
    print(mink_input.shape)
    out = m(mink_input)
    print(out.shape)
    print(out.F.shape, out.C.shape, out._D)
    print(out.C.min(0))
    print(
        out.dense(min_coordinate=torch.IntTensor([-960, -960, -960]))[0].shape)
    from time import time
    start = time()
    T = 20
    for _ in range(T):
        out = m(mink_input)
        out = out.dense(min_coordinate=torch.IntTensor([0, 0, 0]))[0]
        torch.cuda.synchronize()
    print((time() - start) / T * 1e3)
