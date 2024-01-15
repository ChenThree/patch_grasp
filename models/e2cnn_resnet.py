import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import e2cnn.nn as enn
from e2cnn import gspaces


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


class BasicBlock(nn.Module):
    """Basic Block for resnet 18 and resnet 34."""

    #BasicBlock and BottleNeck block
    #have different output size
    #we use class attribute expansion
    #to distinct
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        #residual function
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels,
                      out_channels,
                      kernel_size=3,
                      stride=stride,
                      padding=1,
                      bias=False), nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels * BasicBlock.expansion,
                      kernel_size=3,
                      padding=1,
                      bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion))

        #shortcut
        self.shortcut = nn.Sequential()

        #the shortcut output dimension is not the same with residual function
        #use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels,
                          out_channels * BasicBlock.expansion,
                          kernel_size=1,
                          stride=stride,
                          bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion))

    def forward(self, x):
        return nn.LeakyReLU(inplace=True)(self.residual_function(x) +
                                          self.shortcut(x))


class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers."""
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels,
                      stride=stride,
                      kernel_size=3,
                      padding=1,
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels,
                      out_channels * BottleNeck.expansion,
                      kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(out_channels * BottleNeck.expansion),
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * BottleNeck.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels,
                          out_channels * BottleNeck.expansion,
                          stride=stride,
                          kernel_size=1,
                          bias=False),
                nn.BatchNorm2d(out_channels * BottleNeck.expansion))

    def forward(self, x):
        return nn.LeakyReLU(inplace=True)(self.residual_function(x) +
                                          self.shortcut(x))


class EquiResNet(nn.Module):

    def __init__(self,
                 block,
                 in_dim,
                 num_planes,
                 num_blocks,
                 N=8,
                 dedifferential=True,
                 fix_param=True,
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
        self.in_channels = num_planes[
            0] * 4 if block is BottleNeck else num_planes[0]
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
