import random

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sb
import sklearn
import torch
from sklearn.manifold import TSNE
# from openTSNE import TSNE


def hsic(m_a, m_b):
    # sigma = median of dis_matrix
    n = len(m_a)
    # gram matrix
    k = torch.mm(m_a, m_a.T)
    q = torch.mm(m_b, m_b.T)
    # norm
    h = torch.eye(n, device='cuda', dtype=torch.float64) - 1 / n
    res = torch.trace(torch.mm(torch.mm(h, k), torch.mm(h, q))) / (n - 1)**2
    return res


def cka(m_a, m_b):
    h_a = hsic(m_a, m_a)
    h_b = hsic(m_b, m_b)
    h_ab = hsic(m_a, m_b)
    loss_sim = h_ab / torch.sqrt(h_a * h_b)
    return loss_sim


method = 'ours'
split_names = ['train', 'seen', 'similar', 'novel']
center_num = 2000
feats = []
idxs = None
for split_name in split_names:
    cur_feat = np.load(f'./cka_{split_name}_features_graspness512@8xtest.npy')
    print(len(cur_feat))
    idxs = random.sample(
        range(len(cur_feat)),
        center_num * 3 if split_name == 'train' else center_num)
    cur_feat = cur_feat[idxs]
    print(cur_feat.shape)
    cur_feat = torch.from_numpy(cur_feat).cuda().double()
    # cur_feat = torch.nn.functional.normalize(cur_feat, 2)
    feats.append(cur_feat)
print(len(feats))

feats = torch.cat(feats, 0).cpu().numpy()
print(feats.shape)
tsne = TSNE(perplexity=30).fit_transform(feats)
colors = np.concatenate(
    [
        np.zeros(center_num * 3),
        np.full((center_num * 3, ), 1),
        # np.full((center_num, ), 2),
        # np.full((center_num, ), 3)
    ],
    0)
palette = np.array(sb.color_palette('hls', 4))  #Choosing color palette
plt.scatter(tsne[:, 0],
            tsne[:, 1],
            lw=0,
            s=8,
            c=palette[colors.astype(np.int64)])
plt.axis('equal')
plt.tight_layout()
plt.show()

# N = len(split_names)
# im = np.zeros((N, N))
# for i in range(N):
#     for j in range(i + 1):
#         im[i, j] = cka(feats[i], feats[j]).cpu().numpy()
#         im[j, i] = im[i, j]

#         if im[j, i] < 0.7:
#             color = "white"
#         else:
#             color = "black"
#         plt.text(
#             i,
#             j,
#             '%.4f' % im[i, j],
#             horizontalalignment='center',
#             verticalalignment='center',
#             size = 13,
#             color = color
#         )
#         plt.text(
#             j,
#             i,
#             '%.4f' % im[j, i],
#             horizontalalignment='center',
#             verticalalignment='center',
#             size = 13,
#             color = color
#         )
# # plt.title(feat_type)
# # plt.xticks(feat_names)
# # plt.yticks(feat_names)
# plt.imshow(1 - im*0.9, cmap="YlGn", vmin=0.1, vmax=0.5)
# # plt.savefig(f'cka_{split_name}.png', dpi=400)
# plt.show()
