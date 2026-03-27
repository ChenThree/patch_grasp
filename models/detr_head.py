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
        self.total_candidates = num_queries * group_size

        # Learnable queries (will learn angle prototypes)
        self.queries = nn.Parameter(torch.randn(1, num_queries, query_dim))

        # Query positional embedding
        self.query_pos = nn.Parameter(torch.randn(1, num_queries, query_dim))

        # Input projection
        self.input_proj = nn.Linear(feat_dim, query_dim)

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=query_dim,
                                                   nhead=num_heads,
                                                   dim_feedforward=query_dim *
                                                   4,
                                                   dropout=dropout,
                                                   activation='gelu',
                                                   batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer,
                                             num_layers=num_decoder_layers)

        # Group expansion: each query generates group_size predictions
        self.group_proj = nn.Sequential(
            nn.Linear(query_dim, query_dim * group_size), nn.GELU())

        # Prediction heads (operate on expanded queries)
        self.angle_pred = nn.Sequential(
            nn.Linear(query_dim, query_dim // 2), nn.ReLU(),
            nn.Linear(query_dim // 2,
                      1), nn.Tanh())  # Output: [-1, 1] -> [-pi, pi]

        self.width_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                        nn.ReLU(),
                                        nn.Linear(query_dim // 2,
                                                  1))  # Output: real value

        self.offset_pred = nn.Sequential(nn.Linear(query_dim, query_dim // 2),
                                         nn.ReLU(),
                                         nn.Linear(query_dim // 2,
                                                   3))  # Output: 3D offset

        self.confidence_pred = nn.Sequential(
            nn.Linear(query_dim, query_dim // 2), nn.ReLU(),
            nn.Linear(query_dim // 2, 1), nn.Sigmoid())  # Output: [0, 1]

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
                'widths': (B, total_candidates, 1)
                'offsets': (B, total_candidates, 3)
                'confidences': (B, total_candidates, 1)
                'query_features': (B, total_candidates, query_dim)
            }
        """
        B = features.size(0)

        # Project input features
        memory = self.input_proj(features)  # (B, N, query_dim)

        # Expand queries
        queries = self.queries.expand(B, -1, -1)  # (B, num_queries, D)
        query_pos = self.query_pos.expand(B, -1, -1)

        # Transformer Decoder
        decoded = self.decoder(queries + query_pos, memory)
        # decoded: (B, num_queries, query_dim)

        # Expand to groups
        # (B, num_queries, query_dim) -> (B, num_queries, group_size, query_dim)
        decoded_expanded = self.group_proj(decoded).view(
            B, self.num_queries, self.group_size, -1)

        # Flatten to (B, total_candidates, query_dim)
        decoded_flat = decoded_expanded.view(B, self.total_candidates, -1)

        # Predictions
        angles = self.angle_pred(decoded_flat) * math.pi  # [-pi, pi]
        widths = self.width_pred(decoded_flat)
        offsets = self.offset_pred(decoded_flat)
        confidences = self.confidence_pred(decoded_flat)

        return {
            'angles': angles,
            'widths': widths,
            'offsets': offsets,
            'confidences': confidences,
            'query_features': decoded_flat
        }


class DETRGraspLoss(nn.Module):
    """DETR-style loss with Hungarian matching for grasp prediction.

    Supports Group DETR: handles multiple candidates per query.
    """

    def __init__(self,
                 num_candidates=128,
                 angle_weight=1.0,
                 width_weight=1.0,
                 offset_weight=1.0,
                 conf_weight=1.0):
        super().__init__()
        self.num_candidates = num_candidates
        self.angle_weight = angle_weight
        self.width_weight = width_weight
        self.offset_weight = offset_weight
        self.conf_weight = conf_weight

        # Empty tensor for classification targets
        self.register_buffer('empty', torch.tensor([]))

    def forward(self, predictions, targets):
        """Compute loss.

        Args:
            predictions: {
                'angles': (B, num_candidates, 1)
                'widths': (B, num_candidates, 1)
                'offsets': (B, num_candidates, 3)
                'confidences': (B, num_candidates, 1)
            }
            targets: List[dict] with keys 'angles', 'widths', 'offsets'
                     Each tensor is (K,) or (K, 3) for this batch element

        Returns:
            dict: loss components
        """
        B = predictions['angles'].size(0)

        total_loss = 0
        loss_dict = {
            'angle_loss': 0.0,
            'width_loss': 0.0,
            'offset_loss': 0.0,
            'conf_loss': 0.0
        }

        for b in range(B):
            pred = {k: v[b] for k, v in predictions.items()}
            tgt = targets[b]

            # Skip if no targets
            if tgt['angles'].numel() == 0:
                # All predictions are background
                conf_loss = F.binary_cross_entropy(
                    pred['confidences'].squeeze(-1),
                    torch.zeros(self.num_candidates,
                                device=pred['confidences'].device))
                loss_dict['conf_loss'] += conf_loss
                total_loss += self.conf_weight * conf_loss
                continue

            # Hungarian matching
            indices = self.hungarian_match(pred, tgt)
            matched_pred_idx = indices['pred_idx']
            matched_gt_idx = indices['gt_idx']

            # Regression losses (only for matched predictions)
            if len(matched_pred_idx) > 0:
                # Angle loss (L1, handling circular nature)
                angle_diff = torch.abs(pred['angles'][matched_pred_idx] -
                                       tgt['angles'][matched_gt_idx])
                angle_diff = torch.min(angle_diff, 2 * math.pi - angle_diff)
                angle_loss = angle_diff.mean()

                # Width loss (L1)
                width_loss = F.l1_loss(pred['widths'][matched_pred_idx],
                                       tgt['widths'][matched_gt_idx])

                # Offset loss (Smooth L1)
                offset_loss = F.smooth_l1_loss(
                    pred['offsets'][matched_pred_idx],
                    tgt['offsets'][matched_gt_idx])

                loss_dict['angle_loss'] += angle_loss
                loss_dict['width_loss'] += width_loss
                loss_dict['offset_loss'] += offset_loss

                total_loss += (self.angle_weight * angle_loss +
                               self.width_weight * width_loss +
                               self.offset_weight * offset_loss)

            # Classification loss (all predictions)
            target_conf = torch.zeros(self.num_candidates,
                                      device=pred['confidences'].device)
            target_conf[matched_pred_idx] = 1.0

            conf_loss = F.binary_cross_entropy(pred['confidences'].squeeze(-1),
                                               target_conf)

            loss_dict['conf_loss'] += conf_loss
            total_loss += self.conf_weight * conf_loss

        # Average over batch
        for k in loss_dict:
            loss_dict[k] = loss_dict[k] / B

        loss_dict['total_loss'] = total_loss / B

        return loss_dict

    @torch.no_grad()
    def hungarian_match(self, pred, tgt):
        """Perform Hungarian matching between predictions and targets.

        Args:
            pred: dict with 'angles', 'widths', 'offsets' (num_candidates, C)
            tgt: dict with 'angles', 'widths', 'offsets' (K, C)

        Returns:
            dict: {'pred_idx': tensor, 'gt_idx': tensor}
        """
        K = tgt['angles'].size(0)
        N = self.num_candidates

        if K == 0:
            return {'pred_idx': self.empty.long(), 'gt_idx': self.empty.long()}

        # Vectorized cost matrix computation (K, N)
        # pred: (N, C), tgt: (K, C)
        # Ensure 1D tensors by squeezing all extra dimensions
        pred_angles = pred['angles'].view(-1)  # (N,)
        tgt_angles = tgt['angles'].view(-1)  # (K,)

        # Angle cost: |pred - tgt| with circular handling
        # (K, 1) - (1, N) -> (K, N)
        angle_diff = torch.abs(
            tgt_angles.unsqueeze(1) - pred_angles.unsqueeze(0))
        angle_diff = torch.min(angle_diff, 2 * math.pi - angle_diff)

        # Width cost
        pred_widths = pred['widths'].view(-1)  # (N,)
        tgt_widths = tgt['widths'].view(-1)  # (K,)
        width_diff = torch.abs(
            tgt_widths.unsqueeze(1) - pred_widths.unsqueeze(0))

        # Offset cost - ensure 2D tensors (N, 3) and (K, 3)
        pred_offsets = pred['offsets'].view(-1, 3)  # (N, 3)
        tgt_offsets = tgt['offsets'].view(-1, 3)  # (K, 3)
        # (K, 1, 3) - (1, N, 3) -> (K, N, 3) -> norm -> (K, N)
        offset_diff = torch.norm(tgt_offsets.unsqueeze(1) -
                                 pred_offsets.unsqueeze(0),
                                 dim=-1)

        # Combine costs
        cost_matrix = (self.angle_weight * angle_diff +
                       self.width_weight * width_diff +
                       self.offset_weight * offset_diff)

        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix.cpu().numpy())

        return {
            'pred_idx': torch.tensor(col_ind, device=pred['angles'].device),
            'gt_idx': torch.tensor(row_ind, device=pred['angles'].device)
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
