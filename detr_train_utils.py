"""Training utilities for DETR-style grasp prediction.

This module provides adapter functions to integrate DETR loss with the existing training pipeline.
"""

import numpy as np
import torch
import torch.nn.functional as F

from models.detr_head import DETRGraspLoss


def convert_grasp_labels_to_detr_targets(gg_labels, device='cuda'):
    """Convert GraspGroup labels to DETR target format.

    Original format (from existing code):
        gg_labels: List of grasp arrays, each (N, 9) with columns:
            [x, y, z, theta, gamma, beta, width, score, collision]

    DETR target format:
        List[dict] with keys:
            - 'angles': (K, 1) theta angles
            - 'widths': (K, 1) gripper widths
            - 'offsets': (K, 3) 3D offsets (x, y, z)

    Args:
        gg_labels: List of grasp label tensors/arrays
        device: Target device

    Returns:
        List[dict]: DETR format targets
    """
    targets = []

    for gg in gg_labels:
        if len(gg) == 0:
            # Empty grasp group
            targets.append({
                'angles': torch.zeros(0, 1, device=device),
                'widths': torch.zeros(0, 1, device=device),
                'offsets': torch.zeros(0, 3, device=device)
            })
            continue

        # Convert to tensor if needed
        if not isinstance(gg, torch.Tensor):
            gg = torch.from_numpy(gg).to(device)
        else:
            gg = gg.to(device)

        # Extract components
        # Columns: [x, y, z, theta, gamma, beta, width, score, collision]
        offsets = gg[:, :3]  # (K, 3)
        angles = gg[:, 3:4]  # (K, 1) - theta
        widths = gg[:, 6:7]  # (K, 1)

        targets.append({'angles': angles, 'widths': widths, 'offsets': offsets})

    return targets


def compute_detr_loss(pred_dict, gg_labels, criterion=None, args=None):
    """Compute DETR-style loss for grasp prediction.

    This function bridges the existing training pipeline with DETR loss.

    Args:
        pred_dict: Output from DETR head containing:
            - 'angles': (B, N, 1)
            - 'widths': (B, N, 1)
            - 'offsets': (B, N, 3)
            - 'confidences': (B, N, 1)
        gg_labels: Original grasp labels (list of grasp arrays)
        criterion: DETRGraspLoss instance (created if None)
        args: Training arguments

    Returns:
        dict: Loss dictionary with 'loss' and component losses
    """
    if criterion is None:
        # Default loss weights
        criterion = DETRGraspLoss(num_candidates=pred_dict['angles'].size(1),
                                  angle_weight=1.0,
                                  width_weight=1.0,
                                  offset_weight=1.0,
                                  conf_weight=1.0)

    # Convert labels to DETR format
    targets = convert_grasp_labels_to_detr_targets(
        gg_labels, device=pred_dict['angles'].device)

    # Compute loss
    loss_dict = criterion(pred_dict, targets)

    return loss_dict


def postprocess_detr_outputs(pred_dict, confidence_threshold=0.5):
    """Post-process DETR outputs to get final grasp predictions.

    Args:
        pred_dict: Output from DETR head
        confidence_threshold: Threshold for filtering predictions

    Returns:
        List[dict]: Filtered predictions per batch element
    """
    batch_size = pred_dict['angles'].size(0)
    results = []

    for b in range(batch_size):
        # Get predictions above threshold
        conf = pred_dict['confidences'][b].squeeze(-1)  # (N,)
        mask = conf > confidence_threshold

        if mask.sum() == 0:
            # No predictions above threshold
            results.append({
                'angles': torch.zeros(0, 1, device=conf.device),
                'widths': torch.zeros(0, 1, device=conf.device),
                'offsets': torch.zeros(0, 3, device=conf.device),
                'confidences': torch.zeros(0, 1, device=conf.device)
            })
            continue

        # Filter predictions
        results.append({
            'angles': pred_dict['angles'][b][mask],
            'widths': pred_dict['widths'][b][mask],
            'offsets': pred_dict['offsets'][b][mask],
            'confidences': pred_dict['confidences'][b][mask]
        })

    return results


def detr_loss_to_existing_format(loss_dict):
    """Convert DETR loss dict to existing training code format.

    This allows DETR loss to be logged alongside existing losses.

    Returns:
        tuple: (total_loss, theta_loss, width_loss, offset_loss, conf_loss)
    """
    return (loss_dict['total_loss'], loss_dict['angle_loss'],
            loss_dict['width_loss'], loss_dict['offset_loss'],
            loss_dict['conf_loss'])


class DETRTrainer:
    """Helper class to manage DETR training.

    Encapsulates the forward pass and loss computation for DETR-based models.
    """

    def __init__(self, model, criterion=None, device='cuda'):
        """Initialize DETR trainer.

        Args:
            model: UnifiedPatchMultiGraspNet with use_detr_head=True
            criterion: Optional custom loss criterion
            device: Device for computation
        """
        self.model = model
        self.device = device

        if criterion is None:
            # Infer num_candidates from model
            if hasattr(model, 'grasp_head'):
                num_candidates = model.grasp_head.total_candidates
            else:
                num_candidates = 128  # default

            self.criterion = DETRGraspLoss(num_candidates=num_candidates,
                                           angle_weight=1.0,
                                           width_weight=1.0,
                                           offset_weight=1.0,
                                           conf_weight=1.0)
        else:
            self.criterion = criterion

    def forward_loss(self, patches, points, gg_labels):
        """Forward pass and compute loss.

        Args:
            patches: (B, H, W, 6) RGB-D patches
            points: (B, N, 6) Point cloud
            gg_labels: List of grasp labels

        Returns:
            tuple: (loss_dict, predictions)
        """
        # Forward pass
        predictions = self.model(patches, points)

        # Compute loss
        loss_dict = compute_detr_loss(predictions, gg_labels, self.criterion)

        return loss_dict, predictions


def test_detr_training_utils():
    """Test DETR training utilities."""
    print('Testing DETR training utilities...')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Test 1: Label conversion
    print('\n1. Testing label conversion...')

    # Create sample grasp labels (3 batch elements)
    gg_labels = [
        np.array([
            [0.1, 0.2, 0.3, 0.5, 0.0, 0.0, 0.06, 1.0, 0],
            [0.2, 0.3, 0.4, 1.2, 0.0, 0.0, 0.05, 0.9, 0],
        ]),  # 2 grasps
        np.array([]).reshape(0, 9),  # Empty
        np.array([
            [0.5, 0.5, 0.5, 2.1, 0.0, 0.0, 0.07, 0.8, 0],
        ]),  # 1 grasp
    ]

    targets = convert_grasp_labels_to_detr_targets(gg_labels, device)

    assert len(targets) == 3
    assert targets[0]['angles'].shape == (2, 1)
    assert targets[1]['angles'].shape == (0, 1)
    assert targets[2]['angles'].shape == (1, 1)
    print('   ✓ Label conversion successful')

    # Test 2: Loss computation
    print('\n2. Testing loss computation...')

    # Create dummy predictions
    B, N = 3, 128
    pred_dict = {
        'angles': torch.randn(B, N, 1, device=device),
        'widths': torch.randn(B, N, 1, device=device).abs() * 0.1,
        'offsets': torch.randn(B, N, 3, device=device) * 0.01,
        'confidences': torch.rand(B, N, 1, device=device)
    }

    loss_dict = compute_detr_loss(pred_dict, gg_labels)

    print(f"   Total loss: {loss_dict['total_loss'].item():.4f}")
    print(f"   Angle loss: {loss_dict['angle_loss'].item():.4f}")
    print(f"   Width loss: {loss_dict['width_loss'].item():.4f}")
    print(f"   Offset loss: {loss_dict['offset_loss'].item():.4f}")
    print(f"   Conf loss: {loss_dict['conf_loss'].item():.4f}")
    print('   ✓ Loss computation successful')

    # Test 3: Post-processing
    print('\n3. Testing post-processing...')

    results = postprocess_detr_outputs(pred_dict, confidence_threshold=0.7)

    assert len(results) == B
    print(f"   Batch 0: {results[0]['angles'].shape[0]} predictions")
    print(f"   Batch 1: {results[1]['angles'].shape[0]} predictions")
    print(f"   Batch 2: {results[2]['angles'].shape[0]} predictions")
    print('   ✓ Post-processing successful')

    # Test 4: DETRTrainer
    print('\n4. Testing DETRTrainer...')

    from models.unified_graspnet import UnifiedPatchMultiGraspNet

    model = UnifiedPatchMultiGraspNet(k_cls=49,
                                      theta_k_cls=6,
                                      feat_dim=256,
                                      geometry_encoder='pointmlp',
                                      fusion_type='hyper_gmlp',
                                      use_detr_head=True).to(device).eval()

    trainer = DETRTrainer(model)

    patches = torch.randn(B, 64, 64, 6, device=device)
    points = torch.randn(B, 512, 6, device=device)

    with torch.no_grad():
        loss_dict, predictions = trainer.forward_loss(patches, points,
                                                      gg_labels)

    print(f"   Trainer loss: {loss_dict['total_loss'].item():.4f}")
    print('   ✓ DETRTrainer successful')

    print('\n✓ All tests passed!')


if __name__ == '__main__':
    test_detr_training_utils()
