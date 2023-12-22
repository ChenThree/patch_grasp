from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.modules.transformer import _get_activation_fn


class GroupFC(nn.Module):

    def __init__(self, num_class: int, embed_dim: int, out_dim: int):
        super().__init__()
        self.num_class = num_class
        self.out_dim = out_dim
        self.embed_dim = embed_dim
        self.weight = torch.nn.Parameter(
            torch.Tensor(num_class, embed_dim, out_dim))
        self.bias = torch.nn.Parameter(torch.Tensor(num_class))
        torch.nn.init.kaiming_normal_(self.weight)
        torch.nn.init.constant_(self.bias, 0)

    def forward(self, x: torch.Tensor):
        # x: [B, embed_dim, num_class]
        B = x.shape[0]
        out = torch.zeros((B, self.num_class, self.out_dim),
                          device='cuda',
                          dtype=torch.float32)
        for i in range(self.num_class):
            out[:, i] = torch.matmul(x[..., i], self.weight[i]) + self.bias[i]
        return out


class TransformerDecoderLayerOptimal(nn.Module):

    def __init__(self,
                 d_model,
                 nhead=8,
                 dim_feedforward=2048,
                 dropout=0.1,
                 activation='relu',
                 layer_norm_eps=1e-5) -> None:
        super(TransformerDecoderLayerOptimal, self).__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.multihead_attn = nn.MultiheadAttention(d_model,
                                                    nhead,
                                                    dropout=dropout)

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = torch.nn.functional.relu
        super(TransformerDecoderLayerOptimal, self).__setstate__(state)

    def forward(self, tgt: Tensor, memory: Tensor, **kwargs) -> Tensor:
        tgt = tgt + self.dropout1(tgt)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(tgt, memory, memory)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class MLDecoder(nn.Module):

    def __init__(self,
                 num_classes,
                 num_layers_decoder=1,
                 dim_feedforward=1024,
                 decoder_embedding=512,
                 initial_num_features=256,
                 decoder_dropout=0.1):
        super(MLDecoder, self).__init__()
        embed_len_decoder = num_classes
        self.embed = nn.Linear(initial_num_features, decoder_embedding)

        self.query_embed = nn.Embedding(embed_len_decoder, decoder_embedding)
        self.query_embed.requires_grad_(False)

        # decoder
        layer_decode = TransformerDecoderLayerOptimal(
            d_model=decoder_embedding,
            dim_feedforward=dim_feedforward,
            dropout=decoder_dropout)
        self.decoder = nn.TransformerDecoder(layer_decode,
                                             num_layers=num_layers_decoder)

    def forward(self, x):  # label embedding
        if len(x.shape) > 3:  # [bs,c,h,w,...]
            x = x.flatten(2).transpose(1, 2)
        else:  # [bs,c,h*w]
            x = x.transpose(1, 2)
        # embedding
        x = F.relu(self.embed(x), inplace=True)

        bs = x.shape[0]
        query_embed = self.query_embed.weight
        # tgt = query_embed.unsqueeze(1).repeat(1, bs, 1)
        tgt = query_embed.unsqueeze(1).expand(
            -1, bs, -1)  # no allocation of memory with expand
        h = self.decoder(tgt, x.transpose(
            0, 1))  # [embed_len_decoder, batch, embed_dim]
        h = h.transpose(0, 1)
        return h


if __name__ == '__main__':
    m = MLDecoder(num_classes=49,
                  decoder_embedding=512,
                  initial_num_features=512).cuda()
    data = torch.randn((48, 512, 1), device='cuda')
    h, cls_out, reg_out = m(data)
    print(h.shape, cls_out.shape, reg_out.shape)
    from time import time
    start = time()
    T = 100
    for _ in range(T):
        out = m(data)
        torch.cuda.synchronize()
    print((time() - start) * 1e3 / T)
