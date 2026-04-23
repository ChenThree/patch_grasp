"""DETR-style Grasp Prediction Head with Group Queries.

Supports Group DETR: each query predicts multiple candidates.
Reference: "End-to-End Object Detection with Transformers" (DETR)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class GroupDETRGraspHead(nn.Module):
    """Group DETR Grasp Prediction Head.

    Each query predicts a group of grasp candidates instead of a single one,
    enabling multiple candidates per local region.

    Args:
        feat_dim: Input feature dimension
        num_queries: Number of learnable queries
        group_size: Number of candidates per query
        query_dim: Query dimension (default: 256)
        num_decoder_layers: Number of transformer decoder layers
        num_heads: Number of attention heads
        dropout: Dropout rate
    """

    def __init__(self,
                 feat_dim=256,
                 num_queries=32,
                 group_size=4,
                 query_dim=256,
                 num_decoder_layers=3,
                 num_heads=8,
                 dropout=0.1):
        super().__init__()

        self.num_queries = num_queries
        self.group_size = group_size
        self.query_dim = query_dim
        self.total_candidates = num_queries * group_size

        self.queries = nn.Parameter(torch.randn(1, num_queries, query_dim))
        self.query_pos = nn.Parameter(torch.randn(1, num_queries, query_dim))
        self.input_proj = nn.Linear(feat_dim, query_dim)

        decoder_layer = nn.TransformerDecoderLayer(d_model=query_dim,
                                                   nhead=num_heads,
                                                   dim_feedforward=query_dim *
                                                   4,
                                                   dropout=dropout,
                                                   activation='gelu',
                                                   batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer,
                                             num_layers=num_decoder_layers)

        self.group_proj = nn.Sequential(
            nn.Linear(query_dim, query_dim * group_size), nn.GELU())

        self.angle_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                        nn.ReLU(), nn.Linear(query_dim // 2, 1),
                                        nn.Tanh())
        self.gamma_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                        nn.ReLU(), nn.Linear(query_dim // 2, 1),
                                        nn.Tanh())
        self.beta_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                       nn.ReLU(), nn.Linear(query_dim // 2, 1),
                                       nn.Tanh())

        self.width_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                        nn.ReLU(), nn.Linear(query_dim // 2, 1))
        self.offset_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                         nn.ReLU(),
                                         nn.Linear(query_dim // 2, 3))
        # Predict confidence logits and apply sigmoid only for inference-time
        # ranking / decoding. Keeping logits improves BCE stability and allows
        # matching cost to stay aligned with final ranking.
        self.confidence_pred = nn.Sequential(
            nn.Linear(query_dim, query_dim // 2), nn.ReLU(),
            nn.Linear(query_dim // 2, 1))

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.query_pos, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, features):
        """Forward pass.

        Args:
            features: (B, N, feat_dim) input features (e.g., from fusion module)

        Returns:
            dict: {
                'angles': (B, total_candidates, 1) in radians [-pi, pi]
                'gammas': (B, total_candidates, 1) in radians [-pi/2, pi/2]
                'betas': (B, total_candidates, 1) in radians [-pi/2, pi/2]
                'widths': (B, total_candidates, 1)
                'offsets': (B, total_candidates, 3)
                'confidence_logits': (B, total_candidates, 1)
                'confidences': (B, total_candidates, 1) after sigmoid
                'query_features': (B, total_candidates, query_dim)
            }
        """
        B = features.size(0)
        memory = self.input_proj(features)

        queries = self.queries.expand(B, -1, -1)
        query_pos = self.query_pos.expand(B, -1, -1)
        decoded = self.decoder(queries + query_pos, memory)

        decoded_expanded = self.group_proj(decoded).view(
            B, self.num_queries, self.group_size, -1)
        decoded_flat = decoded_expanded.view(B, self.total_candidates, -1)

        angles = self.angle_pred(decoded_flat) * math.pi
        gammas = self.gamma_pred(decoded_flat) * (math.pi / 2)
        betas = self.beta_pred(decoded_flat) * (math.pi / 2)
        widths = self.width_pred(decoded_flat)
        offsets = self.offset_pred(decoded_flat)
        confidence_logits = self.confidence_pred(decoded_flat)
        confidences = torch.sigmoid(confidence_logits)

        return {
            'angles': angles,
            'gammas': gammas,
            'betas': betas,
            'widths': widths,
            'offsets': offsets,
            'confidence_logits': confidence_logits,
            'confidences': confidences,
            'query_features': decoded_flat
        }


class DETRGraspLoss(nn.Module):
    """DETR-style loss with Hungarian matching for grasp prediction."""

    def __init__(self,
                 num_candidates=None,
                 angle_weight=1.0,
                 gamma_weight=1.0,
                 beta_weight=1.0,
                 width_weight=1.0,
                 offset_weight=1.0,
                 conf_weight=1.0,
                 match_conf_weight=0.25):
        super().__init__()
        self.num_candidates = num_candidates
        self.angle_weight = angle_weight
        self.gamma_weight = gamma_weight
        self.beta_weight = beta_weight
        self.width_weight = width_weight
        self.offset_weight = offset_weight
        self.conf_weight = conf_weight
        self.match_conf_weight = match_conf_weight
        self.register_buffer('empty', torch.tensor([], dtype=torch.long))

    @staticmethod
    def _angle_difference(a, b):
        diff = torch.abs(a - b)
        return torch.min(diff, 2 * math.pi - diff)

    @staticmethod
    def _get_confidence_logits(pred):
        """Get confidence logits with backward-compatible fallback."""
        if 'confidence_logits' in pred:
            return pred['confidence_logits'].squeeze(-1)

        confidences = pred['confidences'].squeeze(-1).clamp(1e-6, 1 - 1e-6)
        return torch.logit(confidences)

    def forward(self, predictions, targets):
        """Compute Hungarian-matched DETR loss for grasp prediction."""
        B = predictions['angles'].size(0)

        total_loss = 0
        loss_dict = {
            'angle_loss': 0.0,
            'gamma_loss': 0.0,
            'beta_loss': 0.0,
            'width_loss': 0.0,
            'offset_loss': 0.0,
            'conf_loss': 0.0
        }

        for b in range(B):
            pred = {k: v[b] for k, v in predictions.items()}
            if 'gammas' not in pred:
                pred['gammas'] = torch.zeros_like(pred['angles'])
            if 'betas' not in pred:
                pred['betas'] = torch.zeros_like(pred['angles'])

            tgt = dict(targets[b])
            if 'gammas' not in tgt:
                tgt['gammas'] = torch.zeros_like(tgt['angles'])
            if 'betas' not in tgt:
                tgt['betas'] = torch.zeros_like(tgt['angles'])

            conf_logits = self._get_confidence_logits(pred)
            num_candidates = conf_logits.shape[0]
            if tgt['angles'].numel() == 0:
                conf_loss = F.binary_cross_entropy_with_logits(
                    conf_logits,
                    torch.zeros(num_candidates, device=conf_logits.device))
                loss_dict['conf_loss'] += conf_loss
                total_loss += self.conf_weight * conf_loss
                continue

            indices = self.hungarian_match(pred, tgt)
            matched_pred_idx = indices['pred_idx']
            matched_gt_idx = indices['gt_idx']

            if len(matched_pred_idx) > 0:
                angle_loss = self._angle_difference(
                    pred['angles'][matched_pred_idx],
                    tgt['angles'][matched_gt_idx]).mean()
                gamma_loss = self._angle_difference(
                    pred['gammas'][matched_pred_idx],
                    tgt['gammas'][matched_gt_idx]).mean()
                beta_loss = self._angle_difference(
                    pred['betas'][matched_pred_idx],
                    tgt['betas'][matched_gt_idx]).mean()
                width_loss = F.l1_loss(pred['widths'][matched_pred_idx],
                                       tgt['widths'][matched_gt_idx])
                offset_loss = F.smooth_l1_loss(
                    pred['offsets'][matched_pred_idx],
                    tgt['offsets'][matched_gt_idx])

                loss_dict['angle_loss'] += angle_loss
                loss_dict['gamma_loss'] += gamma_loss
                loss_dict['beta_loss'] += beta_loss
                loss_dict['width_loss'] += width_loss
                loss_dict['offset_loss'] += offset_loss

                total_loss += (self.angle_weight * angle_loss +
                               self.gamma_weight * gamma_loss +
                               self.beta_weight * beta_loss +
                               self.width_weight * width_loss +
                               self.offset_weight * offset_loss)

            target_conf = torch.zeros(num_candidates, device=conf_logits.device)
            target_conf[matched_pred_idx] = 1.0
            conf_loss = F.binary_cross_entropy_with_logits(
                conf_logits, target_conf)

            loss_dict['conf_loss'] += conf_loss
            total_loss += self.conf_weight * conf_loss

        for k in loss_dict:
            loss_dict[k] = loss_dict[k] / B
        loss_dict['total_loss'] = total_loss / B
        return loss_dict

    @torch.no_grad()
    def hungarian_match(self, pred, tgt):
        """Perform Hungarian matching between predictions and targets."""
        K = tgt['angles'].size(0)

        if K == 0:
            return {'pred_idx': self.empty, 'gt_idx': self.empty}

        pred_angles = pred['angles'].view(-1)
        tgt_angles = tgt['angles'].view(-1)
        angle_diff = self._angle_difference(tgt_angles.unsqueeze(1),
                                            pred_angles.unsqueeze(0))

        pred_gammas = pred['gammas'].view(-1)
        tgt_gammas = tgt['gammas'].view(-1)
        gamma_diff = self._angle_difference(tgt_gammas.unsqueeze(1),
                                            pred_gammas.unsqueeze(0))

        pred_betas = pred['betas'].view(-1)
        tgt_betas = tgt['betas'].view(-1)
        beta_diff = self._angle_difference(tgt_betas.unsqueeze(1),
                                           pred_betas.unsqueeze(0))

        pred_widths = pred['widths'].view(-1)
        tgt_widths = tgt['widths'].view(-1)
        width_diff = torch.abs(
            tgt_widths.unsqueeze(1) - pred_widths.unsqueeze(0))

        pred_offsets = pred['offsets'].view(-1, 3)
        tgt_offsets = tgt['offsets'].view(-1, 3)
        offset_diff = torch.norm(tgt_offsets.unsqueeze(1) -
                                 pred_offsets.unsqueeze(0),
                                 dim=-1)

        # Align matching with inference ranking: a candidate that is a better
        # geometric fit and already has higher objectness should be preferred.
        conf_logits = self._get_confidence_logits(pred)
        conf_cost = F.softplus(-conf_logits).unsqueeze(0).expand(K, -1)

        cost_matrix = (self.angle_weight * angle_diff +
                       self.gamma_weight * gamma_diff +
                       self.beta_weight * beta_diff +
                       self.width_weight * width_diff +
                       self.offset_weight * offset_diff +
                       self.match_conf_weight * conf_cost)

        row_ind, col_ind = linear_sum_assignment(
            cost_matrix.detach().float().cpu().numpy())
        return {
            'pred_idx':
            torch.tensor(col_ind,
                         device=pred['angles'].device,
                         dtype=torch.long),
            'gt_idx':
            torch.tensor(row_ind,
                         device=pred['angles'].device,
                         dtype=torch.long)
        }


def test_group_detr():
    """Unit test for Group DETR head and loss."""
    print('Testing Group DETR...')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create head
    head = GroupDETRGraspHead(feat_dim=256,
                              num_queries=32,
                              group_size=4,
                              query_dim=256,
                              num_decoder_layers=2).to(device)

    print(f'Total candidates: {head.total_candidates}')

    # Forward pass
    B, N = 2, 64  # batch=2, seq_len=64
    features = torch.randn(B, N, 256, device=device)

    with torch.no_grad():
        outputs = head(features)

    print(f"Angles: {outputs['angles'].shape}")
    print(f"Widths: {outputs['widths'].shape}")
    print(f"Offsets: {outputs['offsets'].shape}")
    print(f"Confidences: {outputs['confidences'].shape}")

    assert outputs['angles'].shape == (B, head.total_candidates, 1)
    assert outputs['widths'].shape == (B, head.total_candidates, 1)
    assert outputs['offsets'].shape == (B, head.total_candidates, 3)

    print('✓ Forward pass successful!')

    # Test loss
    criterion = DETRGraspLoss(num_candidates=head.total_candidates)

    # Create dummy targets
    targets = [{
        'angles': torch.tensor([[0.5], [1.0], [2.0]], device=device),
        'widths': torch.tensor([[50.0], [60.0], [55.0]], device=device),
        'offsets': torch.randn(3, 3, device=device)
    }, {
        'angles': torch.tensor([[0.8]], device=device),
        'widths': torch.tensor([[45.0]], device=device),
        'offsets': torch.randn(1, 3, device=device)
    }]

    losses = criterion(outputs, targets)
    print(f'\nLosses: {losses}')
    print('✓ Loss computation successful!')

    # Test backward
    outputs_train = head(features)
    losses_train = criterion(outputs_train, targets)
    losses_train['total_loss'].backward()
    print('✓ Backward pass successful!')

    print('\n✓ All tests passed!')


if __name__ == '__main__':
    test_group_detr()
