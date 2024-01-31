import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import e2cnn.nn as enn
from e2cnn import gspaces
from .resnet import BasicBlock


class equi_conv2d(torch.nn.Module):

    def __init__(self,
                 input_channels,
                 output_channels,
                 kernel_size,
                 stride,
                 padding=None,
                 N=8,
                 activation=True,
                 last=False,
                 flip=False,
                 quotient=False,
                 initialize=True):
        super(equi_conv2d, self).__init__()
        if flip:
            r2_act = gspaces.FlipRot2dOnR2(N=N)
        else:
            r2_act = gspaces.Rot2dOnR2(N=N)

        if quotient:
            if flip:
                rep = r2_act.quotient_repr((None, 2))
            else:
                rep = r2_act.quotient_repr(2)
        else:
            rep = r2_act.regular_repr

        feat_type_in = enn.FieldType(r2_act, input_channels * [rep])
        if last:
            feat_type_hid = enn.FieldType(
                r2_act, output_channels * [r2_act.trivial_repr])
        else:
            feat_type_hid = enn.FieldType(r2_act, output_channels * [rep])

        if padding is None:
            padding = (kernel_size - 1) // 2

        if activation:
            self.layer = enn.SequentialModule(
                enn.R2Conv(feat_type_in,
                           feat_type_hid,
                           kernel_size=kernel_size,
                           stride=stride,
                           padding=padding,
                           initialize=initialize),
                enn.InnerBatchNorm(feat_type_hid), enn.ReLU(feat_type_hid))
        else:
            self.layer = enn.R2Conv(feat_type_in,
                                    feat_type_hid,
                                    kernel_size=kernel_size,
                                    stride=stride,
                                    padding=padding,
                                    initialize=initialize)

    def forward(self, x):
        return self.layer(x)


class EquiResBlock(nn.Module):
    expansion = 1

    def __init__(self,
                 in_channels,
                 out_channels,
                 stride=1,
                 N=8,
                 kernel_size=3,
                 flip=False,
                 quotient=False,
                 initialize=True):
        super(EquiResBlock, self).__init__()

        if flip:
            self.r2_act = gspaces.FlipRot2dOnR2(N=N)
        else:
            self.r2_act = gspaces.Rot2dOnR2(N=N)

        if quotient:
            if flip:
                rep = self.r2_act.quotient_repr((None, 2))
            else:
                rep = self.r2_act.quotient_repr(2)
        else:
            rep = self.r2_act.regular_repr

        self.feat_type_in = enn.FieldType(self.r2_act, in_channels * [rep])
        self.feat_type_hid = enn.FieldType(self.r2_act, out_channels * [rep])
        self.residual_function = enn.SequentialModule(
            enn.R2Conv(self.feat_type_in,
                       self.feat_type_hid,
                       stride=stride,
                       kernel_size=kernel_size,
                       padding=(kernel_size - 1) // 2,
                       initialize=initialize),
            enn.InnerBatchNorm(self.feat_type_hid),
            enn.ReLU(self.feat_type_hid),
            enn.R2Conv(self.feat_type_hid,
                       self.feat_type_hid,
                       kernel_size=kernel_size,
                       padding=(kernel_size - 1) // 2,
                       initialize=initialize),
            enn.InnerBatchNorm(self.feat_type_hid))

        self.relu = enn.ReLU(self.feat_type_hid)

        self.shortcut = enn.IdentityModule(self.feat_type_in)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = enn.SequentialModule(
                enn.R2Conv(self.feat_type_in,
                           self.feat_type_hid,
                           stride=stride,
                           kernel_size=1,
                           initialize=initialize),
                enn.InnerBatchNorm(self.feat_type_hid))

    def forward(self, x):
        return self.relu(self.residual_function(x) + self.shortcut(x))


class EquiResNet(nn.Module):

    def __init__(self,
                 block,
                 in_dim,
                 num_planes,
                 num_blocks,
                 N=8,
                 dedifferential=True,
                 fix_param=False,
                 flip=False,
                 quotient=False,
                 initialize=True):
        super().__init__()
        # mul 4 for BottleNeck to get the same dim as BasicBlock
        self.block = block
        self.fix_param = fix_param
        self.dedifferential = dedifferential
        self.ori_in_channels = num_planes[0]
        self.feat_dim = num_planes[-1]

        if flip:
            self.r2_act = gspaces.FlipRot2dOnR2(N=N)
        else:
            self.r2_act = gspaces.Rot2dOnR2(N=N)
        if quotient:
            if flip:
                self.rep = self.r2_act.quotient_repr((None, 2))
            else:
                self.rep = self.r2_act.quotient_repr(2)
        else:
            self.rep = self.r2_act.regular_repr

        # adopt multiplier to preserve para number
        print('original channels:', num_planes)
        for i in range(len(num_planes)):
            if fix_param:
                num_planes[i] = int(round(num_planes[i] / math.sqrt(N)))
            else:
                num_planes[i] //= N
        print('actual channels:', num_planes)
        self.in_channels = num_planes[0]
        self.conv_blocks = nn.ModuleList()

        if self.dedifferential:
            self.embed_rgb = nn.Sequential(
                nn.Conv2d(in_channels=3,
                          out_channels=self.ori_in_channels // 2,
                          kernel_size=1,
                          stride=1,
                          bias=False),
                nn.BatchNorm2d(self.ori_in_channels // 2))
            self.embed_feat = nn.Sequential(
                nn.Conv2d(in_channels=in_dim - 3,
                          out_channels=self.ori_in_channels // 2,
                          kernel_size=1,
                          stride=1,
                          bias=False),
                nn.BatchNorm2d(self.ori_in_channels // 2))
            in_trivial_type = enn.FieldType(
                self.r2_act, self.ori_in_channels * [self.r2_act.trivial_repr])
            in_feat_type = enn.FieldType(self.r2_act,
                                         self.in_channels * [self.rep])
            self.stem = enn.SequentialModule(
                enn.R2Conv(in_trivial_type,
                           in_feat_type,
                           kernel_size=5,
                           padding=2,
                           initialize=initialize),
                enn.InnerBatchNorm(in_feat_type),
                enn.ReLU(in_feat_type),
            )
        else:
            in_trivial_type = enn.FieldType(self.r2_act,
                                            in_dim * [self.r2_act.trivial_repr])
            in_feat_type = enn.FieldType(self.r2_act,
                                         self.in_channels * [self.rep])
            self.stem = enn.SequentialModule(
                enn.R2Conv(in_trivial_type,
                           in_feat_type,
                           kernel_size=5,
                           padding=2,
                           initialize=initialize),
                enn.InnerBatchNorm(in_feat_type),
                enn.ReLU(in_feat_type),
            )

        for i in range(len(num_blocks)):
            self.conv_blocks.append(
                self._make_layer(block, num_planes[i], num_blocks[i], 2, N))

        # preserve output channel
        if self.fix_param:
            self.out_layer = nn.Sequential(
                nn.Conv2d(in_channels=self.in_channels * N,
                          out_channels=self.feat_dim,
                          kernel_size=1,
                          stride=1,
                          bias=False), nn.BatchNorm2d(self.feat_dim),
                nn.LeakyReLU(inplace=True))

    def _make_layer(self, block, out_channels, num_block, stride, N):
        strides = [stride] + [1] * (num_block - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, N=N))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        outs = []
        if self.dedifferential:
            x = torch.cat([self.embed_rgb(x[:, :3]),
                           self.embed_feat(x[:, 3:])], 1)
            x = F.relu(x, inplace=True)
        x = enn.GeometricTensor(
            x,
            enn.FieldType(self.r2_act, x.shape[1] * [self.r2_act.trivial_repr]))
        x = self.stem(x)
        for i in range(len(self.conv_blocks)):
            x = self.conv_blocks[i](x)
            outs.append(x.tensor)
        if self.fix_param:
            outs.append(self.out_layer(outs[-1]))
        return outs


class EquiCoordResNet(nn.Module):

    def __init__(self,
                 block,
                 in_dim,
                 num_planes,
                 num_blocks,
                 channel_mul=2,
                 N=8,
                 dedifferential=True,
                 flip=False,
                 quotient=False,
                 initialize=True):
        super().__init__()
        # mul 4 for BottleNeck to get the same dim as BasicBlock
        self.block = block
        self.dedifferential = dedifferential
        self.feat_dim = num_planes[-1]

        if flip:
            self.r2_act = gspaces.FlipRot2dOnR2(N=N)
        else:
            self.r2_act = gspaces.Rot2dOnR2(N=N)
        if quotient:
            if flip:
                self.rep = self.r2_act.quotient_repr((None, 2))
            else:
                self.rep = self.r2_act.quotient_repr(2)
        else:
            self.rep = self.r2_act.regular_repr

        # adopt multiplier to preserve para number
        print('original channels:', num_planes)
        equi_num_planes = []
        for i in range(len(num_planes)):
            equi_num_planes.append(num_planes[i] * channel_mul // N)
        print('actual channels:', equi_num_planes)
        self.in_channels = num_planes[0]
        self.equi_in_channels = equi_num_planes[0]
        self.conv_blocks = nn.ModuleList()
        self.equi_conv_blocks = nn.ModuleList()
        self.project_blocks = nn.ModuleList()

        if self.dedifferential:
            # rgbz
            self.embed_rgb = nn.Sequential(
                nn.Conv2d(in_channels=3,
                          out_channels=self.in_channels // 2,
                          kernel_size=1,
                          stride=1,
                          bias=False), nn.BatchNorm2d(self.in_channels // 2))
            self.embed_feat = nn.Sequential(
                nn.Conv2d(in_channels=1,
                          out_channels=self.in_channels // 2,
                          kernel_size=1,
                          stride=1,
                          bias=False), nn.BatchNorm2d(self.in_channels // 2))
            in_trivial_type = enn.FieldType(
                self.r2_act, self.in_channels * [self.r2_act.trivial_repr])
            in_feat_type = enn.FieldType(self.r2_act,
                                         self.equi_in_channels * [self.rep])
            self.equi_stem = enn.SequentialModule(
                enn.R2Conv(in_trivial_type,
                           in_feat_type,
                           kernel_size=5,
                           stride=1,
                           padding=2,
                           initialize=initialize),
                enn.InnerBatchNorm(in_feat_type),
                enn.ReLU(in_feat_type),
            )
            # xy
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels=2,
                          out_channels=num_planes[0],
                          kernel_size=5,
                          stride=1,
                          padding=2,
                          bias=False), nn.BatchNorm2d(num_planes[0]),
                nn.LeakyReLU(inplace=True))
            self.input_project = equi_conv2d(self.equi_in_channels,
                                             self.in_channels,
                                             kernel_size=3,
                                             stride=1,
                                             N=N,
                                             last=True,
                                             flip=flip,
                                             quotient=quotient,
                                             initialize=initialize,
                                             activation=False)
        else:
            in_trivial_type = enn.FieldType(self.r2_act,
                                            4 * [self.r2_act.trivial_repr])
            in_feat_type = enn.FieldType(self.r2_act,
                                         self.equi_in_channels * [self.rep])
            self.equi_stem = enn.SequentialModule(
                enn.R2Conv(in_trivial_type,
                           in_feat_type,
                           kernel_size=5,
                           stride=1,
                           padding=2,
                           initialize=initialize),
                enn.InnerBatchNorm(in_feat_type),
                enn.ReLU(in_feat_type),
            )
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels=2,
                          out_channels=self.in_channels,
                          kernel_size=5,
                          stride=1,
                          padding=2,
                          bias=False), nn.BatchNorm2d(self.in_channels),
                nn.LeakyReLU(inplace=True))
            self.input_project = equi_conv2d(self.equi_in_channels,
                                             self.in_channels,
                                             kernel_size=3,
                                             stride=1,
                                             N=N,
                                             last=True,
                                             flip=flip,
                                             quotient=quotient,
                                             initialize=initialize)

        for i in range(len(num_blocks)):
            self.conv_blocks.append(
                self._make_layer(BasicBlock, num_planes[i], num_blocks[i], 2))
            self.equi_conv_blocks.append(
                self._make_equi_layer(block, equi_num_planes[i], num_blocks[i],
                                      2, N))
            self.project_blocks.append(
                equi_conv2d(equi_num_planes[i],
                            num_planes[i],
                            kernel_size=3,
                            stride=1,
                            N=N,
                            last=True,
                            flip=flip,
                            quotient=quotient,
                            initialize=initialize,
                            activation=False))

    def _make_equi_layer(self, block, out_channels, num_block, stride, N):
        strides = [stride] + [1] * (num_block - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.equi_in_channels, out_channels, stride, N))
            self.equi_in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def _make_layer(self, block, out_channels, num_block, stride):
        strides = [stride] + [1] * (num_block - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        equi_outs = []
        outs = []
        # equi: rgbz
        if self.dedifferential:
            equi_x = torch.cat(
                [self.embed_rgb(x[:, :3]),
                 self.embed_feat(x[:, -1:])], 1)
            equi_x = F.relu(equi_x, inplace=True)
        else:
            equi_x = torch.cat([x[:, :3], x[:, -1:]], 1)
        equi_x = enn.GeometricTensor(
            equi_x,
            enn.FieldType(self.r2_act,
                          equi_x.shape[1] * [self.r2_act.trivial_repr]))
        equi_x = self.equi_stem(equi_x)
        # trivial: xy & input fusion
        x = self.input_project(equi_x).tensor + self.stem(x[:, 3:5])
        for i in range(len(self.equi_conv_blocks)):
            equi_x = self.equi_conv_blocks[i](equi_x)
            x = self.project_blocks[i](equi_x).tensor + self.conv_blocks[i](x)
            equi_outs.append(equi_x)
            outs.append(x)
        return equi_outs, outs


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = True
    from thop import clever_format, profile
    N = 8
    net = EquiResNet(EquiResBlock,
                     in_dim=6,
                     N=N,
                     num_blocks=[2, 2, 2, 2],
                     num_planes=[32, 64, 128, 256])
    net = net.cuda()
    net.eval()

    x = torch.randn((48, 6, 64, 64), device='cuda')
    print(net(x)[-1].shape)
    macs, params = clever_format(profile(net, inputs=(x, )), '%.3f')
    print('macs ==', macs, 'params ==', params)

    from time import time
    torch.cuda.synchronize()
    start = time()
    T = 200
    with torch.no_grad():
        for _ in range(T):
            x = torch.randn((48, 6, 64, 64), device='cuda')
            feat = net(x)
            torch.cuda.synchronize()
    print((time() - start) * 1e3 / T)
