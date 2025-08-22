import copy

import torch
from torch import nn
from torchvision.models import efficientnet_v2_s
from torchvision.models.efficientnet import Conv2dNormActivation, MBConvConfig, FusedMBConvConfig


class EfficientNet(nn.Module):

    def __init__(
        self,
        model_type='small',
        embed_dim=256,
        stochastic_depth_prob=0.2,
    ):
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

        inverted_residual_settings = {
            'small': [
                FusedMBConvConfig(1, 3, 1, 12, 12, 1),
                FusedMBConvConfig(4, 3, 2, 12, 24, 2),
                FusedMBConvConfig(4, 3, 2, 24, 32, 2),
                MBConvConfig(4, 3, 2, 32, 64, 2),
                MBConvConfig(6, 3, 1, 64, 80, 4),
                MBConvConfig(6, 3, 2, 80, 128, 8),
            ],
            'medium': [
                FusedMBConvConfig(1, 3, 1, 12, 12, 2),
                FusedMBConvConfig(4, 3, 2, 12, 24, 4),
                FusedMBConvConfig(4, 3, 2, 24, 32, 4),
                MBConvConfig(4, 3, 2, 32, 64, 6),
                MBConvConfig(6, 3, 1, 64, 80, 9),
                MBConvConfig(6, 3, 2, 80, 128, 15),
            ],
            'base': [
                FusedMBConvConfig(1, 3, 1, 24, 24, 2),
                FusedMBConvConfig(4, 3, 2, 24, 48, 4),
                FusedMBConvConfig(4, 3, 2, 48, 64, 4),
                MBConvConfig(4, 3, 2, 64, 128, 6),
                MBConvConfig(6, 3, 1, 128, 160, 9),
                MBConvConfig(6, 3, 2, 160, 256, 15),
            ]
        }
        inverted_residual_setting = inverted_residual_settings[model_type]
        norm_layer = nn.BatchNorm2d

        rgb_layers = []
        xyz_layers = []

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
        rgb_factor = 4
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

        self.rgb_features = nn.Sequential(*rgb_layers)
        self.xyz_features = nn.Sequential(*xyz_layers)

    def forward(self, x):
        # feature stem
        # print(x.shape)
        x_rgb = self.rgbd_stem(x[:, :3])
        x_xyz = self.xyz_stem(x[:, 3:])
        # x = torch.cat([x_rgb, x_xyz], dim=1)
        x = x_rgb + x_xyz
        for rgb_layer, xyz_layer in zip(self.rgb_features, self.xyz_features):
            x_rgb = rgb_layer(x_rgb)
            x_xyz = xyz_layer(x_xyz)
            x_xyz = x_xyz + x_rgb
            # print(x.shape)
        return x_xyz


if __name__ == '__main__':
    net = EfficientNet().cuda()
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
