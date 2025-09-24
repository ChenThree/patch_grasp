import copy

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_v2_s
from torchvision.models.efficientnet import Conv2dNormActivation, MBConvConfig, FusedMBConvConfig


class EfficientNet(nn.Module):

    def __init__(self,
                 model_type='small',
                 embed_dim=256,
                 stochastic_depth_prob=0.2,
                 rgb_factor=1,
                 coord_gated=True):
        """EfficientNet V1 and V2 main class.

        Args:
            inverted_residual_setting (Sequence[Union[MBConvConfig, FusedMBConvConfig]]): Network structure
            dropout (float): The droupout probability
            stochastic_depth_prob (float): The stochastic depth probability
            num_classes (int): Number of classes
            norm_layer (Optional[Callable[..., nn.Module]]): Module specifying the normalization layer to use
            last_channel (int): The number of channels on the penultimate layer
        """
        super().__init__()

        self.coord_gated = coord_gated
        inverted_residual_settings = {
            'tiny': [
                FusedMBConvConfig(4, 3, 1, 6, 6, 2),
                FusedMBConvConfig(4, 3, 2, 6, 12, 4),
                FusedMBConvConfig(4, 3, 2, 12, 16, 4),
                MBConvConfig(4, 3, 2, 16, 32, 6),
                MBConvConfig(6, 3, 1, 32, 40, 9),
                MBConvConfig(6, 3, 2, 40, 64, 15),
            ],
            'tiny-deep': [
                FusedMBConvConfig(4, 3, 1, 4, 4, 3),
                FusedMBConvConfig(4, 3, 2, 4, 8, 5),
                FusedMBConvConfig(4, 3, 2, 8, 16, 5),
                MBConvConfig(4, 3, 2, 16, 24, 7),
                MBConvConfig(6, 3, 1, 24, 32, 14),
                MBConvConfig(6, 3, 2, 32, 48, 18),
                MBConvConfig(6, 3, 1, 48, 64, 5),
            ],
            'small': [
                FusedMBConvConfig(1, 3, 1, 6, 6, 2),
                FusedMBConvConfig(4, 3, 2, 6, 12, 4),
                FusedMBConvConfig(4, 3, 2, 12, 16, 4),
                MBConvConfig(4, 3, 2, 16, 32, 6),
                MBConvConfig(6, 3, 1, 32, 40, 9),
                MBConvConfig(6, 3, 2, 40, 64, 15),
                MBConvConfig(6, 3, 1, 64, 128, 5),
            ],
            'base': [
                FusedMBConvConfig(1, 3, 1, 24, 24, 2),
                FusedMBConvConfig(4, 3, 2, 24, 48, 4),
                FusedMBConvConfig(4, 3, 2, 48, 64, 4),
                MBConvConfig(4, 3, 2, 64, 128, 6),
                MBConvConfig(6, 3, 1, 128, 160, 9),
                MBConvConfig(6, 3, 2, 160, 256, 15),
            ],
            'large': [
                FusedMBConvConfig(1, 3, 1, 24, 24, 3),
                FusedMBConvConfig(4, 3, 2, 24, 48, 5),
                FusedMBConvConfig(4, 3, 2, 48, 80, 5),
                MBConvConfig(4, 3, 2, 80, 160, 7),
                MBConvConfig(6, 3, 1, 160, 176, 14),
                MBConvConfig(6, 3, 2, 176, 304, 18),
                MBConvConfig(6, 3, 1, 304, 512, 5),
            ]
        }
        inverted_residual_setting = inverted_residual_settings[model_type]
        self.inverted_residual_setting = inverted_residual_setting
        norm_layer = nn.BatchNorm2d

        rgb_layers = []
        xyz_layers = []

        self.rgb_gate_layers = nn.Sequential()
        self.xyz_gate_layers = nn.Sequential()
        last_gate_dim = 3

        # building first layer
        firstconv_output_channels = inverted_residual_setting[0].input_channels
        self.rgbd_stem = Conv2dNormActivation(3,
                                              firstconv_output_channels,
                                              kernel_size=3,
                                              stride=1,
                                              norm_layer=norm_layer,
                                              activation_layer=nn.SiLU)
        self.xyz_stem = Conv2dNormActivation(3,
                                             firstconv_output_channels,
                                             kernel_size=3,
                                             stride=1,
                                             norm_layer=norm_layer,
                                             activation_layer=nn.SiLU)

        # building inverted residual blocks
        total_stage_blocks = sum(cnf.num_layers
                                 for cnf in inverted_residual_setting)
        stage_block_id = 0
        for cnf in inverted_residual_setting:
            rgb_stage = []
            xyz_stage = []
            for _ in range(cnf.num_layers):
                # copy to avoid modifications. shallow copy is enough
                block_cnf = copy.copy(cnf)

                # overwrite info if not the first conv in the stage
                if rgb_stage:
                    block_cnf.input_channels = block_cnf.out_channels
                    block_cnf.stride = 1

                # adjust stochastic depth probability based on the depth of the stage block
                sd_prob = stochastic_depth_prob * float(
                    stage_block_id) / total_stage_blocks

                if rgb_factor == 1:
                    rgb_stage.append(
                        block_cnf.block(block_cnf, sd_prob, norm_layer))
                else:
                    rgb_block_cnf = copy.copy(block_cnf)
                    rgb_block_cnf.input_channels //= rgb_factor
                    rgb_block_cnf.out_channels //= rgb_factor
                    rgb_stage.extend([
                        Conv2dNormActivation(
                            block_cnf.input_channels,
                            rgb_block_cnf.input_channels,
                            kernel_size=1,
                            norm_layer=norm_layer,
                            activation_layer=nn.SiLU,
                        ),
                        block_cnf.block(rgb_block_cnf, sd_prob, norm_layer),
                        Conv2dNormActivation(
                            rgb_block_cnf.out_channels,
                            block_cnf.out_channels,
                            kernel_size=1,
                            norm_layer=norm_layer,
                            activation_layer=nn.SiLU,
                        ),
                    ])
                xyz_stage.append(block_cnf.block(block_cnf, sd_prob,
                                                 norm_layer))

            # add gate block
            if self.coord_gated:
                self.rgb_gate_layers.append(
                    nn.Sequential(
                        nn.Conv2d(last_gate_dim,
                                  block_cnf.out_channels // 2, 1),
                        nn.BatchNorm2d(block_cnf.out_channels // 2),
                        nn.SiLU(True),
                        nn.Conv2d(block_cnf.out_channels // 2,
                                  block_cnf.out_channels, 1)))
                self.xyz_gate_layers.append(
                    nn.Sequential(
                        nn.Conv2d(last_gate_dim,
                                  block_cnf.out_channels // 2, 1),
                        nn.BatchNorm2d(block_cnf.out_channels // 2),
                        nn.SiLU(True),
                        nn.Conv2d(block_cnf.out_channels // 2,
                                  block_cnf.out_channels, 1)))
                last_gate_dim = block_cnf.out_channels
            else:
                self.rgb_gate_layers.append(
                    nn.Sequential(
                        nn.Conv2d(block_cnf.out_channels // rgb_factor,
                                  block_cnf.out_channels, 3, 1, 1),
                        nn.BatchNorm2d(block_cnf.out_channels), nn.SiLU(True)))
                self.xyz_gate_layers.append(
                    nn.Sequential(
                        nn.Conv2d(block_cnf.out_channels,
                                  block_cnf.out_channels // rgb_factor, 3, 1,
                                  1),
                        nn.BatchNorm2d(block_cnf.out_channels // rgb_factor),
                        nn.SiLU(True)))

            stage_block_id += 1

            rgb_layers.append(nn.Sequential(*rgb_stage))
            xyz_layers.append(nn.Sequential(*xyz_stage))

        # building last several layers
        lastconv_input_channels = inverted_residual_setting[-1].out_channels
        lastconv_output_channels = embed_dim if embed_dim is not None else 4 * lastconv_input_channels
        rgb_layers.append(
            Conv2dNormActivation(
                lastconv_input_channels,
                lastconv_output_channels,
                kernel_size=1,
                norm_layer=norm_layer,
                activation_layer=nn.SiLU,
            ))
        xyz_layers.append(
            Conv2dNormActivation(
                lastconv_input_channels,
                lastconv_output_channels,
                kernel_size=1,
                norm_layer=norm_layer,
                activation_layer=nn.SiLU,
            ))

        self.rgb_layers = nn.Sequential(*rgb_layers)
        self.xyz_layers = nn.Sequential(*xyz_layers)

    def forward(self, x):
        # feature stem
        if self.coord_gated:
            f_p = x[:, 3:].clone()
        f_rgb = self.rgbd_stem(x[:, :3])
        f_xyz = self.xyz_stem(x[:, 3:])
        # x = torch.cat([x_rgb, x_xyz], dim=1)
        for i in range(len(self.rgb_layers) - 1):
            # downsample features if needed
            if self.coord_gated and self.inverted_residual_setting[
                    i].stride != 1:
                factor = 1 / self.inverted_residual_setting[i].stride
                if factor != 1:
                    f_p = F.max_pool2d(rgb_gate, kernel_size=factor)
            # print(f_rgb.shape, f_xyz.shape)
            # print(self.rgb_layers[i][0])
            # print(self.xyz_layers[i][0])
            f_rgb_mid = self.rgb_layers[i](f_rgb)
            f_xyz_mid = self.xyz_layers[i](f_xyz)
            # gated fusion
            if self.coord_gated:
                rgb_gate = self.rgb_gate_layers[i](rgb_gate)
                xyz_gate = self.xyz_gate_layers[i](xyz_gate)
                f_rgb = f_rgb_mid + f_xyz_mid * xyz_gate
                f_xyz = f_xyz_mid + f_rgb_mid * rgb_gate
            else:
                f_xyz = f_xyz_mid + self.rgb_gate_layers[i](f_rgb_mid)
                f_rgb = f_rgb_mid + self.xyz_gate_layers[i](f_xyz_mid)
        x = self.rgb_layers[-1](f_rgb) + self.xyz_layers[-1](f_xyz)
        return x


if __name__ == '__main__':
    net = EfficientNet(model_type='small', coord_gated=False,
                       rgb_factor=1).cuda()
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    # for m in net.modules():
    #     print(m)
    print(f'localnet paras == {params}')
    x = torch.randn((48, 6, 64, 64), device='cuda')
    o = net(x)
    print(o.shape)
    from time import time
    s = time()
    T = 100
    with torch.no_grad():
        for _ in range(T):
            x = torch.randn((48, 6, 64, 64), device='cuda')
            o = net(x)
            torch.cuda.synchronize()
    print((time() - s) * 1e3 / T)
