"""Common routines for models in PyTorch."""

import torch
import torch.nn as nn


class _ConvBlock(nn.Sequential):

    def __init__(self,
                 in_planes,
                 out_planes,
                 h,
                 w,
                 kernel_size=3,
                 stride=1,
                 bias=False):
        padding = (kernel_size - 1) // 2

        super(_ConvBlock, self).__init__(
            nn.Conv2d(in_planes,
                      out_planes,
                      kernel_size,
                      stride,
                      padding,
                      bias=bias), nn.LayerNorm([out_planes, h, w]),
            nn.LeakyReLU(inplace=True))


class TVConv(nn.Module):

    def __init__(self,
                 channels,
                 TVConv_k=3,
                 stride=1,
                 TVConv_posi_chans=4,
                 TVConv_inter_chans=16,
                 TVConv_inter_layers=1,
                 TVConv_Bias=False,
                 h=3,
                 w=3,
                 **kwargs):
        super(TVConv, self).__init__()

        self.register_buffer('TVConv_k', torch.as_tensor(TVConv_k))
        self.register_buffer('TVConv_k_square', torch.as_tensor(TVConv_k**2))
        self.register_buffer('stride', torch.as_tensor(stride))
        self.register_buffer('channels', torch.as_tensor(channels))
        self.register_buffer('h', torch.as_tensor(h))
        self.register_buffer('w', torch.as_tensor(w))

        self.bias_layers = None

        out_chans = self.TVConv_k_square * self.channels

        self.posi_map = nn.Parameter(torch.Tensor(1, TVConv_posi_chans, h, w))
        nn.init.ones_(self.posi_map)

        self.weight_layers = self._make_layers(TVConv_posi_chans,
                                               TVConv_inter_chans, out_chans,
                                               TVConv_inter_layers, h, w)
        if TVConv_Bias:
            self.bias_layers = self._make_layers(TVConv_posi_chans,
                                                 TVConv_inter_chans, channels,
                                                 TVConv_inter_layers, h, w)

        self.unfold = nn.Unfold(TVConv_k, 1, (TVConv_k - 1) // 2, stride)

    def _make_layers(self, in_chans, inter_chans, out_chans, num_inter_layers,
                     h, w):
        layers = [_ConvBlock(in_chans, inter_chans, h, w, bias=False)]
        for i in range(num_inter_layers):
            layers.append(_ConvBlock(inter_chans, inter_chans, h, w,
                                     bias=False))
        layers.append(
            nn.Conv2d(in_channels=inter_chans,
                      out_channels=out_chans,
                      kernel_size=3,
                      padding=1,
                      bias=False))

        return nn.Sequential(*layers)

    def forward(self, x):
        weight = self.weight_layers(self.posi_map)
        weight = weight.view(1, self.channels, self.TVConv_k_square, self.h,
                             self.w)
        out = self.unfold(x).view(x.shape[0], self.channels,
                                  self.TVConv_k_square, self.h, self.w)
        out = (weight * out).sum(dim=2)

        if self.bias_layers is not None:
            bias = self.bias_layers(self.posi_map)
            out = out + bias

        return out


class TVConv_test(nn.Module):

    def __init__(self, TVConv_k_square, channels, h, w, weight_maps, unfold):
        super(TVConv_test, self).__init__()
        assert TVConv_k_square == 9
        self.register_buffer(
            'weight_maps',
            weight_maps.view(1, channels, 3, 3, h, w).contiguous())
        self.register_buffer('c', torch.as_tensor(channels))
        self.register_buffer('h', torch.as_tensor(h))
        self.register_buffer('w', torch.as_tensor(w))
        if unfold.stride == 2:
            h = 2 * h
            w = 2 * w
        h += 2
        w += 2
        self.strides = (channels * h * w, h * w, w, 1, w, unfold.stride)

    def forward(self, x):
        x = nn.functional.pad(x, (1, 1, 1, 1), 'constant', 0.0)
        print(x.shape)
        out = torch.as_strided(x, (x.shape[0], self.c, 3, 3, self.h, self.w),
                               self.strides)
        print(out.shape)
        out = (self.weight_maps * out).sum(dim=(2, 3))
        return out


def model_transform_for_test(model):
    for n, module in model.named_children():
        if len(list(module.children())) > 0:
            # compound module, go inside it
            model_transform_for_test(module)

        if isinstance(module, TVConv):
            new_TVConv = TVConv_test(
                module.TVConv_k_square.detach().item(),
                module.channels.detach().item(),
                module.h.detach().item(),
                module.w.detach().item(),
                module.weight_layers(module.posi_map).detach(), module.unfold)
            setattr(model, n, new_TVConv)

    return model


class ConvBNReLU(nn.Sequential):

    def __init__(self,
                 in_planes,
                 out_planes,
                 kernel_size=3,
                 stride=1,
                 groups=1,
                 norm_layer=None):
        padding = (kernel_size - 1) // 2
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_planes,
                      out_planes,
                      kernel_size,
                      stride,
                      padding,
                      groups=groups,
                      bias=False), norm_layer(out_planes),
            nn.LeakyReLU(inplace=True))


class TVConvBNReLU(nn.Sequential):

    def __init__(self, planes, h_w, stride=1, norm_layer=None, **kwargs):
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        super(TVConvBNReLU, self).__init__(
            TVConv(planes, h=h_w, w=h_w, stride=stride, **kwargs),
            norm_layer(planes), nn.LeakyReLU(inplace=True))


class TVConvInvertedResidual(nn.Module):

    def __init__(self,
                 inp,
                 oup,
                 stride,
                 h_w,
                 expand_ratio,
                 norm_layer=None,
                 **kwargs):
        super(TVConvInvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        self.use_res_connect = self.stride == 1 and inp == oup

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        hidden_dim = int(round(inp * expand_ratio))

        layers = []
        if expand_ratio != 1:
            # pw
            layers.append(
                ConvBNReLU(inp,
                           hidden_dim,
                           kernel_size=1,
                           norm_layer=norm_layer))
        layers.extend([
            # dw
            TVConvBNReLU(hidden_dim,
                         h_w,
                         stride=stride,
                         norm_layer=norm_layer,
                         **kwargs),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            norm_layer(oup)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class InvertedResidual(nn.Module):

    def __init__(self,
                 inp,
                 oup,
                 stride,
                 h_w,
                 expand_ratio,
                 norm_layer=None,
                 **kwargs):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        self.use_res_connect = self.stride == 1 and inp == oup

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        hidden_dim = int(round(inp * expand_ratio))

        layers = []
        if expand_ratio != 1:
            # pw
            layers.append(
                ConvBNReLU(inp,
                           hidden_dim,
                           kernel_size=1,
                           norm_layer=norm_layer))

        layers.extend([
            # dw
            ConvBNReLU(hidden_dim,
                       hidden_dim,
                       stride=stride,
                       groups=hidden_dim,
                       norm_layer=norm_layer),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            norm_layer(oup)
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):

    def __init__(self,
                 in_dim=3,
                 feat_dim=512,
                 block=None,
                 norm_layer=None,
                 **kwargs):
        """MobileNet V2 main class.

        Args:
            width_mult (float): Width multiplier - adjusts number of channels in each layer by this amount
            inverted_residual_setting: Network structure
            round_nearest (int): Round the number of channels in each layer to be a multiple of this number
            Set to 1 to turn off rounding
            block: Module specifying inverted residual building block for mobilenet
            norm_layer: Module specifying the normalization layer to use
        """
        super(MobileNetV2, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        input_channel = 32
        self.feat_dim = feat_dim

        inverted_residual_setting = [
            # t, c, n, s, h_w
            [1, 16, 1, 1, 64],
            [6, 24, 2, 2, 32],
            [6, 32, 3, 2, 16],
            [6, 64, 4, 2, 8],
            [6, 96, 3, 1, 8],
            [6, 160, 3, 2, 4],
            [6, 320, 1, 1, 4]
        ]

        # only check the first element, assuming user knows t,c,n,s are required
        if len(inverted_residual_setting) == 0 or len(
                inverted_residual_setting[0]) != 5:
            raise ValueError(
                'inverted_residual_setting should be non-empty '
                'or a 4-element list, got {}'.format(inverted_residual_setting))

        self.features = nn.Sequential()

        # stem
        self.features.append(
            ConvBNReLU(in_dim,
                       input_channel,
                       kernel_size=5,
                       stride=1,
                       norm_layer=norm_layer))

        # mobilenet layer
        for t, c, n, s, h_w in inverted_residual_setting:
            for i in range(n):
                stride = s if i == 0 else 1

                self.features.append(
                    block(input_channel,
                          c,
                          stride,
                          h_w,
                          expand_ratio=t,
                          norm_layer=norm_layer,
                          **kwargs))
                input_channel = c

        # building last several layers
        self.features.append(
            ConvBNReLU(input_channel,
                       feat_dim,
                       kernel_size=1,
                       norm_layer=norm_layer))

    def forward(self, x):
        x = self.features(x)
        return x


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = False
    from thop import clever_format, profile

    net = MobileNetV2(in_dim=6, feat_dim=256, block=TVConvInvertedResidual)
    net = model_transform_for_test(net)
    # net = MobileNetV2(in_dim=6,
    #                   feat_dim=256,
    #                   block=InvertedResidual)
    net = net.cuda()
    net.eval()

    x = torch.randn((48, 6, 64, 64), device='cuda')
    print(net(x).shape)
    macs, params = clever_format(profile(net, inputs=(x, )), '%.3f')
    print('macs ==', macs, 'params ==', params)

    # from time import time
    # torch.cuda.synchronize()
    # start = time()
    # T = 200
    # with torch.no_grad():
    #     for _ in range(T):
    #         x = torch.randn((48, 6, 64, 64), device='cuda')
    #         feat = net(x)
    #         torch.cuda.synchronize()
    # print((time() - start) * 1e3 / T)
