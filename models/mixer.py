from functools import partial

import torch
from einops.layers.torch import Rearrange, Reduce
from torch import nn

pair = lambda x: x if isinstance(x, tuple) else (x, x)


class PreNormResidual(nn.Module):

    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.fn(self.norm(x)) + x


def FeedForward(dim, expansion_factor=4, dropout=0., dense=nn.Linear):
    inner_dim = int(dim * expansion_factor)
    return nn.Sequential(dense(dim, inner_dim), nn.GELU(), nn.Dropout(dropout),
                         dense(inner_dim, dim), nn.Dropout(dropout))


def MLPMixer(*,
             image_size,
             channels,
             patch_size,
             dim,
             depth,
             num_classes,
             expansion_factor=4,
             expansion_factor_token=0.5,
             dropout=0.):
    image_h, image_w = pair(image_size)
    assert (image_h % patch_size) == 0 and (
        image_w % patch_size) == 0, 'image must be divisible by patch size'
    num_patches = (image_h // patch_size) * (image_w // patch_size)
    chan_first, chan_last = partial(nn.Conv1d, kernel_size=1), nn.Linear

    return nn.Sequential(
        Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)',
                  p1=patch_size,
                  p2=patch_size), nn.Linear((patch_size**2) * channels, dim), *[
                      nn.Sequential(
                          PreNormResidual(
                              dim,
                              FeedForward(num_patches, expansion_factor,
                                          dropout, chan_first)),
                          PreNormResidual(
                              dim,
                              FeedForward(dim, expansion_factor_token, dropout,
                                          chan_last))) for _ in range(depth)
                  ], nn.LayerNorm(dim), Reduce('b n c -> b c', 'mean'),
        nn.Linear(dim, num_classes) if num_classes > 0 else nn.Identity())


class ParallelSum(nn.Module):

    def __init__(self, *fns):
        super().__init__()
        self.fns = nn.ModuleList(fns)

    def forward(self, x):
        return sum(map(lambda fn: fn(x), self.fns))


def Permutator(*,
               image_size,
               patch_size,
               in_dim,
               dim,
               depth,
               num_classes,
               segments,
               expansion_factor=4,
               dropout=0.):
    assert (image_size %
            patch_size) == 0, 'image must be divisible by patch size'
    assert (
        dim %
        segments) == 0, 'dimension must be divisible by the number of segments'
    height = width = image_size // patch_size
    s = segments

    return nn.Sequential(
        Rearrange('b c (h p1) (w p2) -> b h w (p1 p2 c)',
                  p1=patch_size,
                  p2=patch_size), nn.Linear((patch_size**2) * in_dim, dim),
        *[
            nn.Sequential(
                PreNormResidual(
                    dim,
                    nn.Sequential(
                        ParallelSum(
                            nn.Sequential(
                                Rearrange('b h w (c s) -> b w c (h s)', s=s),
                                nn.Linear(height * s, height * s),
                                Rearrange('b w c (h s) -> b h w (c s)', s=s),
                            ),
                            nn.Sequential(
                                Rearrange('b h w (c s) -> b h c (w s)', s=s),
                                nn.Linear(width * s, width * s),
                                Rearrange('b h c (w s) -> b h w (c s)', s=s),
                            ), nn.Linear(dim, dim)), nn.Linear(dim, dim))),
                PreNormResidual(
                    dim,
                    nn.Sequential(nn.Linear(dim, int(dim * expansion_factor)),
                                  nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(int(dim * expansion_factor), dim),
                                  nn.Dropout(dropout)))) for _ in range(depth)
        ], nn.LayerNorm(dim), Reduce('b h w c -> b c', 'mean'),
        nn.Linear(dim, num_classes) if num_classes > 0 else nn.Identity())


if __name__ == '__main__':
    # net = MLPMixer(image_size=64,
    #                channels=6,
    #                dim=256,
    #                depth=8,
    #                patch_size=4,
    #                num_classes=0,
    #                expansion_factor=4,
    #                expansion_factor_token=0.5,
    #                dropout=0)
    net = Permutator(
        image_size=64,
        patch_size=4,
        in_dim=6,
        dim=256,
        depth=16,
        segments=16,  # dim // (image_size // patch_size)
        num_classes=0,
        expansion_factor=4,
        dropout=0.)
    net = net.cuda()
    net.eval()
    net_params = sum(p.numel() for p in net.parameters())
    print(f'net paras == {net_params}')

    x = torch.randn((48, 6, 64, 64), device='cuda')
    feat = net(x)
    print(feat.shape)

    from time import time
    start = time()
    torch.cuda.synchronize()
    T = 100
    with torch.no_grad():
        for _ in range(T):
            feat = net(x)
            torch.cuda.synchronize()
    print((time() - start) * 1e3 / T)
